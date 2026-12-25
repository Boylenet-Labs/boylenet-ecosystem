"""Hermetic tests proving standalone isolation with sibling repos absent."""

from __future__ import annotations

import ast
import importlib
import sys
from pathlib import Path
from typing import Any

import pytest

FORBIDDEN_SIBLING_ROOTS = frozenset(
    {
        "atlas",
        "grid",
        "boylenet_bench",
        "fabric",
        "triad",
        "multipath",
        "turing",
        "boylenet_multipath",
        "boylenet_turing",
        "boylenet_observatory_pub",
        "bulk_downloader",
    }
)


class _SiblingImportBlocker:
    """``sys.meta_path`` hook blocking any import of sibling Boylenet repos."""

    def __init__(self) -> None:
        self.blocked_attempts: list[str] = []

    def find_spec(self, fullname: str, path: Any = None, target: Any = None) -> Any:
        root = fullname.split(".", 1)[0]
        if root in FORBIDDEN_SIBLING_ROOTS:
            self.blocked_attempts.append(fullname)
            raise ModuleNotFoundError(
                f"blocked forbidden sibling import in standalone isolation test: {fullname}",
                name=fullname,
            )
        return None


def _purge_boylenet_ecosystem() -> None:
    for mod_name in list(sys.modules):
        if mod_name == "boylenet_ecosystem" or mod_name.startswith("boylenet_ecosystem."):
            del sys.modules[mod_name]


def test_full_import_and_cli_with_siblings_blocked(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Every module, adapter, schema loader, and CLI subcommand runs cleanly isolated."""
    empty_home = tmp_path / "empty_home"
    empty_home.mkdir()
    monkeypatch.setenv("HOME", str(empty_home))

    blocker = _SiblingImportBlocker()
    sys.meta_path.insert(0, blocker)
    try:
        _purge_boylenet_ecosystem()
        modules = (
            "boylenet_ecosystem",
            "boylenet_ecosystem.strict_json",
            "boylenet_ecosystem.opsec",
            "boylenet_ecosystem.schemas",
            "boylenet_ecosystem.contracts",
            "boylenet_ecosystem.discovery",
            "boylenet_ecosystem.adapters",
            "boylenet_ecosystem.adapters.atlas_adapter",
            "boylenet_ecosystem.adapters.grid_adapter",
            "boylenet_ecosystem.adapters.bench_adapter",
            "boylenet_ecosystem.adapters.observatory_adapter",
            "boylenet_ecosystem.adapters.bd_workload_adapter",
            "boylenet_ecosystem.pipeline",
            "boylenet_ecosystem.schema_subset",
            "boylenet_ecosystem.integration_contracts",
            "boylenet_ecosystem.integration_fixtures",
            "boylenet_ecosystem.integration_pipeline",
            "boylenet_ecosystem.cli",
        )
        for name in modules:
            importlib.import_module(name)

        from boylenet_ecosystem.adapters import (
            ATLAS_CAPABILITY,
            BD_CAPABILITY,
            BENCH_CAPABILITY,
            GRID_CAPABILITY,
            OBSERVATORY_CAPABILITY,
            adapt_atlas_manifest,
            adapt_bd_workload_receipt,
            adapt_bench_receipt,
            adapt_observatory_snapshot,
            atlas_synthetic_fixture,
            bd_synthetic_fixture,
            bench_synthetic_fixture,
            grid_synthetic_fixtures,
            observatory_synthetic_snapshot,
            simulate_dry_run_admission,
        )
        from boylenet_ecosystem.cli import main as cli_main
        from boylenet_ecosystem.contracts import validate_capability
        from boylenet_ecosystem.discovery import PeerStatus, discover_capabilities
        from boylenet_ecosystem.schemas import load_capability_schema, load_receipt_schema
        from boylenet_ecosystem.strict_json import strict_dumps, strict_loads

        assert load_capability_schema()["properties"]["schema_version"]["const"] == (
            "boylenet.ecosystem.capability.v1"
        )
        assert load_receipt_schema()["properties"]["schema_version"]["const"] == (
            "boylenet.ecosystem.receipt.v1"
        )

        for cap in (
            ATLAS_CAPABILITY,
            GRID_CAPABILITY,
            BENCH_CAPABILITY,
            OBSERVATORY_CAPABILITY,
            BD_CAPABILITY,
        ):
            validate_capability(cap)

        assert adapt_atlas_manifest(atlas_synthetic_fixture()).producer == "boylenet-atlas"
        pol, job, telem = grid_synthetic_fixtures()
        assert simulate_dry_run_admission(pol, job, telem).decision == "ADMIT_SIMULATED"
        assert adapt_bench_receipt(bench_synthetic_fixture()).producer == "boylenet-bench"
        assert adapt_bd_workload_receipt(bd_synthetic_fixture()).producer == "bulk-downloader"
        assert adapt_observatory_snapshot(observatory_synthetic_snapshot()).producer == (
            "boylenet-observatory-pub"
        )

        # Discovery with empty entry points & missing manifest dir -> COULD_NOT_LOOK
        recs = discover_capabilities(
            manifest_dir=tmp_path / "does_not_exist",
            entry_points_fn=lambda _group: (),
        )
        assert recs
        assert all(r.status == PeerStatus.COULD_NOT_LOOK for r in recs)

        # CLI discover
        assert cli_main(["discover", "--manifest-dir", str(tmp_path / "absent"), "--json"]) == 0
        disc_out = strict_loads(capsys.readouterr().out)
        assert all(item["status"] == "COULD_NOT_LOOK" for item in disc_out)

        # CLI validate
        cap_file = tmp_path / "grid_cap.json"
        cap_file.write_text(strict_dumps(GRID_CAPABILITY.to_dict()), encoding="utf-8")
        assert cli_main(["validate", str(cap_file), "--kind", "capability"]) == 0
        val_out = strict_loads(capsys.readouterr().out)
        assert val_out["project_id"] == "boylenet-grid"

        # CLI demo-pipeline --json
        assert cli_main(["demo-pipeline", "--json"]) == 0
        pipe_out = strict_loads(capsys.readouterr().out)
        assert pipe_out["pipeline_status"] == "PASS"
        assert pipe_out["client_verification"]["state"] == "ACTIVE"

        # CLI integration-bench --json (no sibling installed -> built-in synthetic reference)
        assert cli_main(["integration-bench", "--json"]) == 0
        bench_out = strict_loads(capsys.readouterr().out)
        assert bench_out["pipeline_status"] == "PASS"
        assert bench_out["mode"] == "standalone"
        assert bench_out["safety"] == {
            "simulation_only": True,
            "speculative_credit_w": 0.0,
            "live_side_effects": False,
        }

        assert blocker.blocked_attempts == []
    finally:
        sys.meta_path.remove(blocker)


def test_discovery_entry_points_manifest_dir_and_bad_peer_recovery(tmp_path: Path) -> None:
    """Discovery accepts valid entry points & manifests and never crashes on bad peers."""
    from boylenet_ecosystem.adapters import ATLAS_CAPABILITY, GRID_CAPABILITY
    from boylenet_ecosystem.discovery import PeerStatus, discover_capabilities, resolve_peer
    from boylenet_ecosystem.strict_json import strict_dumps

    class _FakeEP:
        def __init__(self, name: str, loader: Any) -> None:
            self.name = name
            self._loader = loader

        def load(self) -> Any:
            return self._loader

    def _raise_import() -> Any:
        raise ModuleNotFoundError("missing optional peer")

    mdir = tmp_path / "manifests"
    mdir.mkdir()
    (mdir / "atlas.json").write_text(strict_dumps(ATLAS_CAPABILITY.to_dict()), encoding="utf-8")
    (mdir / "corrupt.json").write_text('{"a": 1, "a": 2}', encoding="utf-8")

    records = discover_capabilities(
        expected_peers=("boylenet-atlas", "boylenet-grid", "missing-peer", "opt-import"),
        manifest_dir=mdir,
        entry_points_fn=lambda _g: [
            _FakeEP("boylenet-grid", lambda: GRID_CAPABILITY.to_dict()),
            _FakeEP("opt-import", _raise_import),
        ],
    )
    assert resolve_peer("boylenet-grid", records).status == PeerStatus.DISCOVERED
    assert resolve_peer("boylenet-atlas", records).status == PeerStatus.DISCOVERED
    assert resolve_peer("missing-peer", records).status == PeerStatus.COULD_NOT_LOOK
    assert resolve_peer("opt-import", records).status == PeerStatus.COULD_NOT_LOOK
    assert resolve_peer("corrupt", records).status == PeerStatus.REJECTED
    assert resolve_peer("never-listed", records).status == PeerStatus.COULD_NOT_LOOK


def test_strict_json_rejects_duplicate_keys_and_non_finite() -> None:
    """RFC 8259 strict parser rejects dup keys, NaN, Infinity, -Infinity, and invalid UTF-8."""
    from boylenet_ecosystem.strict_json import (
        StrictJSONError,
        canonical_dumps,
        canonical_sha256,
        strict_dumps,
        strict_loads,
    )

    for bad in (
        '{"k": 1, "k": 2}',
        '{"x": NaN}',
        '{"x": Infinity}',
        '{"x": -Infinity}',
        b"\xff\xfe",
        "",
        "   ",
    ):
        with pytest.raises(StrictJSONError):
            strict_loads(bad)

    with pytest.raises(StrictJSONError):
        strict_dumps({"x": float("nan")})
    with pytest.raises(StrictJSONError):
        canonical_dumps({"x": float("inf")})

    # Whole-valued floats canonicalize without .0 (RFC 8785)
    assert canonical_dumps({"b": 1.0, "a": -0.0}) == '{"a":0,"b":1}'
    assert canonical_sha256({"b": 1.0, "a": 0}) == canonical_sha256({"a": 0.0, "b": 1})


def test_strict_json_overflow_surrogates_and_cli_exit_2(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Reject overflowing ints, surrogates and >4300-digit ints; CLI exits 2."""
    from boylenet_ecosystem.cli import main as cli_main
    from boylenet_ecosystem.strict_json import StrictJSONError, is_finite_number, strict_loads

    assert is_finite_number(10**400) is False
    assert is_finite_number(-(10**400)) is False
    assert is_finite_number(42) is True

    huge_int_json = '{"rated_amps":' + ("9" * 5000) + "}"
    for bad in (
        huge_int_json,
        '{"s":"\ud800"}',
        '{"s":"\\ud800"}',
    ):
        with pytest.raises(StrictJSONError):
            strict_loads(bad)

    for idx, content in enumerate(
        (
            huge_int_json,
            '{"bad":',
            '{"s":"\\ud800"}',
        )
    ):
        bad_file = tmp_path / f"bad_{idx}.json"
        bad_file.write_text(content, encoding="utf-8")
        assert cli_main(["validate", str(bad_file), "--kind", "grid-policy"]) == 2
        err_out = capsys.readouterr().err
        assert err_out.startswith("error:")


def test_canonical_dumps_and_receipts_reject_lone_surrogates() -> None:
    """jcs_normalize, canonical_dumps and canonical_sha256 reject lone surrogates."""
    from boylenet_ecosystem.contracts import make_receipt
    from boylenet_ecosystem.strict_json import (
        StrictJSONError,
        canonical_dumps,
        canonical_sha256,
        jcs_normalize,
        strict_dumps,
    )

    bad_payloads: list[Any] = [
        "\ud800",
        {"s": "\ud800"},
        {"s": "\udfff"},
        {"\ud800": "v"},
        {"nested": [{"ok": ("a", "\ud800")}]},
    ]
    for payload in bad_payloads:
        with pytest.raises(StrictJSONError, match="surrogate"):
            jcs_normalize(payload)
        with pytest.raises(StrictJSONError, match="surrogate"):
            canonical_dumps(payload)
        with pytest.raises(StrictJSONError, match="surrogate"):
            canonical_sha256(payload)
        with pytest.raises(StrictJSONError, match="surrogate"):
            strict_dumps(payload)

    with pytest.raises(StrictJSONError, match="surrogate"):
        make_receipt(
            receipt_id="surrogate-notes",
            producer="boylenet-grid",
            workload_id="wl-1",
            source_schema="grid.policy.1.0.0",
            schema_generation="current",
            legacy_adapted=False,
            status="simulated",
            synthetic=True,
            execution_mode="simulation_only",
            timestamp_utc=None,
            metrics={},
            notes="bad \ud800 note",
        )


def test_package_has_no_circular_deps_or_hardcoded_host_defaults() -> None:
    """AST verifies acyclic internal import graph and zero hardcoded home/LAN defaults."""
    from boylenet_ecosystem.opsec import scan_text_for_opsec

    pkg_root = Path(__file__).resolve().parents[1] / "src" / "boylenet_ecosystem"
    assert pkg_root.is_dir()

    graph: dict[str, set[str]] = {}
    forbidden_home = "/home/"

    for py_file in sorted(pkg_root.rglob("*.py")):
        src = py_file.read_text(encoding="utf-8")
        assert forbidden_home not in src, f"hardcoded home path in {py_file}"

        rel = py_file.relative_to(pkg_root.parent).with_suffix("")
        mod_name = ".".join(rel.parts)
        if mod_name.endswith(".__init__"):
            mod_name = mod_name[: -len(".__init__")]
        tree = ast.parse(src, filename=str(py_file))

        if py_file.name != "opsec.py":
            for node in ast.walk(tree):
                if isinstance(node, ast.Constant) and isinstance(node.value, str):
                    findings = scan_text_for_opsec(node.value, allow_non_finite_token=True)
                    assert findings == [], (
                        f"OPSEC finding {findings} in string literal of {py_file}"
                    )

        deps: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                if node.module.startswith("boylenet_ecosystem"):
                    deps.add(node.module)
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.startswith("boylenet_ecosystem"):
                        deps.add(alias.name)
        graph[mod_name] = deps

    # Cycle detection via DFS (strictly ignore package parent self-edge only if exact match)
    visiting: set[str] = set()
    visited: set[str] = set()

    def _dfs(node: str) -> None:
        if node in visiting:
            raise AssertionError(f"circular dependency detected involving {node}")
        if node in visited:
            return
        visiting.add(node)
        for dep in graph.get(node, set()):
            if dep in graph and dep != node:
                _dfs(dep)
        visiting.remove(node)
        visited.add(node)

    for module in sorted(graph):
        _dfs(module)


def test_bundled_schemas_validate_draft_2020_12() -> None:
    """Bundled schemas are valid Draft 2020-12 and accept canonical dataclass payloads."""
    import jsonschema

    from boylenet_ecosystem.adapters import (
        GRID_CAPABILITY,
        adapt_bench_receipt,
        bench_synthetic_fixture,
    )
    from boylenet_ecosystem.schemas import load_capability_schema, load_receipt_schema

    cap_schema = load_capability_schema()
    rec_schema = load_receipt_schema()

    jsonschema.Draft202012Validator.check_schema(cap_schema)
    jsonschema.Draft202012Validator.check_schema(rec_schema)

    jsonschema.Draft202012Validator(cap_schema).validate(GRID_CAPABILITY.to_dict())
    jsonschema.Draft202012Validator(rec_schema).validate(
        adapt_bench_receipt(bench_synthetic_fixture()).to_dict()
    )
