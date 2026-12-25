"""OPSEC denylist regression, bench-manifest schema, and manifest tamper tests.

The denylist here is written independently of ``boylenet_ecosystem.opsec`` and is
stricter (any IPv4 address, any email address). Every "found nothing" assertion
sits beside a positive control proving the same probe flags a planted sample.
Planted samples are synthetic and assembled from fragments, so this file itself
stays clean under its own scan.
"""

from __future__ import annotations

import ast
import contextlib
import copy
import hashlib
import io
import json
import re
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

import jsonschema
import pytest

from boylenet_ecosystem.adapters import (
    GRID_CAPABILITY,
    adapt_bench_receipt,
    bench_synthetic_fixture,
)
from boylenet_ecosystem.cli import main as cli_main
from boylenet_ecosystem.integration_contracts import (
    FAMILY_PEERS,
    INTEGRATION_FAMILIES,
    schema_version_for,
)
from boylenet_ecosystem.integration_fixtures import DEFAULT_SEED, build_reference_documents
from boylenet_ecosystem.integration_pipeline import (
    INTEGRATION_ENTRY_POINT_GROUP,
    STAGE_ORDER,
    run_integration_pipeline,
    verify_bench_manifest,
)
from boylenet_ecosystem.schema_subset import (
    SUPPORTED_KEYWORDS,
    SchemaSubsetError,
    assert_schema_supported,
    schema_violations,
)
from boylenet_ecosystem.schemas import (
    BUNDLED_SCHEMA_FILENAMES,
    load_bench_manifest_schema,
    load_capability_schema,
    load_receipt_schema,
)
from boylenet_ecosystem.strict_json import strict_dumps, strict_loads

REPO_ROOT = Path(__file__).resolve().parents[1]
PKG_ROOT = REPO_ROOT / "src" / "boylenet_ecosystem"

GENERIC_HOSTS = frozenset(
    {f"node-{i:02d}" for i in range(1, 9)} | {f"hv-{i:02d}" for i in range(1, 5)}
)
REFERENCE_WORKLOADS = frozenset(f"wl-{i:02d}" for i in range(1, 7))


def _j(*parts: str) -> str:
    """Assemble a planted sample from fragments so the literal never appears in this file."""
    return "".join(parts)


# ------------------------------------------------------------------ independent denylist

_DENYLIST: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("ipv4_any", re.compile(r"(?<![\d.])(?:\d{1,3}\.){3}\d{1,3}(?![\d.])")),
    ("email", re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+")),
    ("home_path", re.compile(r"(?i)/(?:home|users|root)/[A-Za-z0-9._-]")),
    ("windows_user_path", re.compile(r"(?i)[a-z]:\\+users\\")),
    (
        "mac_address",
        re.compile(r"(?<![0-9A-Fa-f:])(?:[0-9A-Fa-f]{2}:){5}[0-9A-Fa-f]{2}(?![0-9A-Fa-f:])"),
    ),
    (
        "internal_dns",
        re.compile(
            r"(?i)(?<![a-z0-9_.-])[a-z0-9][a-z0-9-]*"
            r"\.(?:local|lan|internal|corp|intranet|home\.arpa)(?![a-z0-9_(-])"
        ),
    ),
    ("private_key", re.compile(r"BEGIN [A-Z ]*PRIVATE KEY")),
    ("token_github", re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{6,})")),
    ("token_cloud", re.compile(r"\b(?:AKIA[0-9A-Z]{16}|AIza[0-9A-Za-z_-]{12,})")),
    ("token_sk", re.compile(r"\bsk-[A-Za-z0-9_-]{20,}")),
    ("token_slack", re.compile(r"\bxox[abprs]-[A-Za-z0-9-]{10,}")),
    (
        "ipv6_private",
        re.compile(r"(?i)(?<![0-9a-z])(?:f[cd][0-9a-f]{2}|fe[89ab][0-9a-f]):[0-9a-f:]"),
    ),
)

# Synthetic samples only: documentation ranges, reserved domains, made-up identifiers.
LEAK_SAMPLES: dict[str, str] = {
    "ipv4_private_a": _j("10.", "11.", "12.", "13"),
    "ipv4_private_b": _j("192.", "168.", "200.", "201"),
    "ipv4_private_c": _j("172.", "16.", "31.", "9"),
    "ipv4_public": _j("203.", "0.", "113.", "7"),
    "email": _j("ops.person", "@", "example", ".org"),
    "home_path": _j("/ho", "me/", "someuser/", "project"),
    "users_path": _j("/Us", "ers/", "someuser"),
    "root_path": _j("/ro", "ot/", ".ssh"),
    "mac_address": _j("02:", "00:", "5e:", "10:", "00:", "01"),
    "internal_dns": _j("build-box", ".", "internal"),
    "local_dns": _j("printer-3", ".", "local"),
    "lan_dns": _j("nas", ".", "lan"),
    "private_key": _j("-----BEGIN ", "OPENSSH PRIVATE", " KEY-----"),
    "token_github": _j("gh", "p_", "A" * 36),
    "token_aws": _j("AK", "IA", "ABCDEFGHIJKLMNOP"),
    "token_sk": _j("s", "k-", "a" * 32),
    "token_slack": _j("xo", "xb-", "1234567890-abcdef"),
    "ipv6_ula": _j("fd", "12:3456:789a::1"),
    "ipv6_link_local": _j("fe", "80::1"),
}

# Key names that would carry identifying detail whatever their value looks like.
_DENIED_KEYS = frozenset(
    {
        "serial",
        "serial_number",
        "service_tag",
        "asset_tag",
        "hostname",
        "host_name",
        "fqdn",
        "ip",
        "ip_address",
        "ipv4",
        "ipv6",
        "host_ip",
        "mgmt_ip",
        "bmc_ip",
        "internal_ip",
        "mac",
        "mac_address",
        "email",
        "username",
        "user",
        "owner",
        "password",
        "passwd",
        "secret",
        "token",
        "api_key",
        "access_token",
        "private_key",
        "ssh_key",
        "ssid",
        "vlan",
    }
)

# A lower-case label ending in a two-or-more digit ordinal is host-shaped.
_HOST_SHAPED = re.compile(r"[a-z][a-z0-9]*(?:-[a-z0-9]+)*-\d{2,}")
_HOST_KEYS = frozenset({"node_id", "node_ids", "nodes"})


def _text_findings(text: str) -> list[str]:
    return [name for name, pattern in _DENYLIST if pattern.search(text)]


def _walk(value: Any) -> Iterable[tuple[str | None, Any]]:
    """Yield ``(key, value)`` for every mapping entry and ``(None, item)`` for list items."""
    if isinstance(value, dict):
        for key, item in value.items():
            yield key, item
            yield from _walk(item)
    elif isinstance(value, list):
        for item in value:
            yield None, item
            yield from _walk(item)


def _structure_findings(payload: Any, *, allowed: frozenset[str] = GENERIC_HOSTS) -> list[str]:
    """Denied key names, plus host identifiers outside the generic allowlist."""
    findings: list[str] = []
    for key, item in _walk(payload):
        if key is not None and key.lower() in _DENIED_KEYS:
            findings.append(f"denied_key:{key}")
        if key in _HOST_KEYS:
            names = item if isinstance(item, list) else [item]
            for name in names:
                host = name.get("node_id") if isinstance(name, dict) else name
                if host not in allowed:
                    findings.append(f"host_not_allowlisted:{host}")
        host_shaped = isinstance(item, str) and _HOST_SHAPED.fullmatch(item) is not None
        if host_shaped and item not in allowed | REFERENCE_WORKLOADS:
            findings.append(f"host_shaped_not_allowlisted:{item}")
    return findings


def _findings(payload: Any) -> list[str]:
    text = payload if isinstance(payload, str) else strict_dumps(payload)
    structured = [] if isinstance(payload, str) else _structure_findings(payload)
    return _text_findings(text) + structured


# ------------------------------------------------------------------------- shared helpers


def _no_entry_points(_group: str) -> Iterable[Any]:
    return ()


def _run(**kwargs: Any) -> dict[str, Any]:
    kwargs.setdefault("entry_points_fn", _no_entry_points)
    return run_integration_pipeline(**kwargs)


def _peer_docs(version: int = 2, seed: int = DEFAULT_SEED) -> dict[str, dict[str, Any]]:
    return build_reference_documents(seed, version=version, as_peers=True)


def _pins(result: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {pin["family"]: pin for pin in result["manifest"]["contract_pins"]}


def _cli(argv: list[str]) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = cli_main(argv)
    return code, out.getvalue(), err.getvalue()


def _sha256(value: Any) -> str:
    """Canonical SHA-256 using only stdlib ``json``/``hashlib`` (whole floats print as ints)."""

    def normalize(item: Any) -> Any:
        if isinstance(item, float) and item.is_integer():
            return int(item)
        if isinstance(item, dict):
            return {key: normalize(sub) for key, sub in item.items()}
        if isinstance(item, list):
            return [normalize(sub) for sub in item]
        return item

    wire = json.dumps(normalize(value), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(wire.encode("ascii")).hexdigest()


def _unsafe_grid_docs() -> dict[str, dict[str, Any]]:
    docs = _peer_docs()
    docs["grid_envelope"]["body"]["simulation_only"] = False
    return docs


@pytest.fixture(scope="module")
def emitted(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    """Everything the integration bench can emit: documents, results, manifests, CLI output."""
    work = tmp_path_factory.mktemp("emitted")
    artifacts: dict[str, Any] = {}
    for seed in (0, 7, DEFAULT_SEED, 2**63 - 1):
        for version in (1, 2):
            for as_peers in (False, True):
                name = f"fixtures.seed{seed}.v{version}.peers{int(as_peers)}"
                artifacts[name] = build_reference_documents(
                    seed, version=version, as_peers=as_peers
                )
        artifacts[f"result.standalone.seed{seed}"] = _run(seed=seed)
    artifacts["result.standalone.reader_v1"] = _run(reader_version=1)
    artifacts["result.standalone.forced"] = _run(mode="standalone", documents=_peer_docs())
    artifacts["result.integrated.v2"] = _run(documents=_peer_docs(), mode="integrated")
    artifacts["result.integrated.v1"] = _run(documents=_peer_docs(1), mode="integrated")
    artifacts["result.integrated.reader_v1"] = _run(
        documents=_peer_docs(), mode="integrated", reader_version=1
    )
    partial = {
        family: doc
        for family, doc in _peer_docs().items()
        if family in ("atlas_capability", "grid_envelope")
    }
    artifacts["result.partial"] = _run(documents=partial)
    artifacts["result.fail_closed.unsafe_grid"] = _run(documents=_unsafe_grid_docs())
    artifacts["result.fail_closed.no_peers"] = _run(mode="integrated")
    for name in [key for key in artifacts if key.startswith("result.")]:
        manifest = artifacts[name]["manifest"]
        artifacts[f"verification.{name}"] = verify_bench_manifest(
            strict_dumps(manifest), entry_points_fn=_no_entry_points
        ).to_dict()

    peers_dir = work / "peers"
    manifest_file = work / "manifest.json"
    cli_runs = {
        "cli.bench.text": ["integration-bench", "--repeat", "2"],
        "cli.bench.json": ["integration-bench", "--json"],
        "cli.bench.full": ["integration-bench", "--json", "--full"],
        "cli.bench.reader_v1": ["integration-bench", "--reader-version", "1"],
        "cli.bench.integrated_without_peers": ["integration-bench", "--mode", "integrated"],
        "cli.fixtures": ["integration-fixtures", "--out-dir", str(peers_dir)],
        "cli.bench.integrated": [
            "integration-bench",
            "--mode",
            "integrated",
            "--payload-dir",
            str(peers_dir),
            "--out",
            str(manifest_file),
        ],
        "cli.verify": ["integration-verify", str(manifest_file), "--payload-dir", str(peers_dir)],
        "cli.verify.json": [
            "integration-verify",
            str(manifest_file),
            "--payload-dir",
            str(peers_dir),
            "--json",
        ],
        "cli.verify.without_peers": ["integration-verify", str(manifest_file)],
    }
    for name, argv in cli_runs.items():
        code, out, err = _cli(argv)
        assert code in (0, 1), (name, code, err)
        artifacts[f"{name}.stdout"] = out
        artifacts[f"{name}.stderr"] = err
    for path in sorted(peers_dir.glob("*.json")):
        artifacts[f"file.peers.{path.name}"] = strict_loads(path.read_text(encoding="utf-8"))
    artifacts["file.manifest"] = strict_loads(manifest_file.read_text(encoding="utf-8"))
    artifacts["emitted.paths"] = (str(peers_dir), str(manifest_file), str(work))
    return artifacts


# ------------------------------------------------------- denylist: probe can say YES and NO


@pytest.mark.parametrize("name", sorted(LEAK_SAMPLES))
def test_positive_control_denylist_flags_every_planted_sample(name: str) -> None:
    sample = LEAK_SAMPLES[name]
    assert _text_findings(sample), name
    assert _text_findings(f'{{"note":"prefix {sample} suffix"}}'), name
    assert _findings({"body": {"nested": [{"free_text": f"see {sample}"}]}}), name


@pytest.mark.parametrize(
    "clean",
    [
        "node-01 hv-04 circuit-15a circuit-20a sm75-turing-16g arrow-lake-npu",
        "pipeline_status=PASS seed=20261225 total_joules=700.079298835 ratio=0.3/0.7",
        "53d18a0190af87793754a9c73178d8084a032580f83a020da6bc7fa2b95e8cf1",
        "boylenet.integration.bench_manifest.v1 bench_manifest.v1.schema.json",
        "version 1.2.3 and 3.14.4, then values [0.5,1.5,2.5]",
        "https://json-schema.org/draft/2020-12/schema",
    ],
)
def test_denylist_has_no_false_positive_on_ordinary_output(clean: str) -> None:
    assert _text_findings(clean) == []


@pytest.mark.parametrize("key", sorted(_DENIED_KEYS))
def test_positive_control_denied_key_names_are_flagged(key: str) -> None:
    assert _structure_findings({"device": {key: "x"}}) == [f"denied_key:{key}"]
    assert _structure_findings({"items": [{key.upper(): 1}]}) == [f"denied_key:{key.upper()}"]


@pytest.mark.parametrize("host", ["node-09", "hv-05", "node-1", "rack7-host-12", "lab-gpu-03"])
def test_positive_control_host_allowlist_flags_non_generic_names(host: str) -> None:
    assert _structure_findings({"nodes": [{"node_id": host}]})
    assert _structure_findings({"placement": {"node_id": host}})
    assert _structure_findings({"node_ids": ["node-01", host]})


def test_host_allowlist_accepts_exactly_the_generic_names() -> None:
    assert len(GENERIC_HOSTS) == 12
    for host in sorted(GENERIC_HOSTS):
        assert _structure_findings({"nodes": [{"node_id": host}], "node_ids": [host]}) == []


# ----------------------------------------------------------- denylist: emitted artifacts


def test_emitted_artifacts_contain_zero_denylisted_content(emitted: dict[str, Any]) -> None:
    scanned = 0
    for name, artifact in emitted.items():
        if name == "emitted.paths":
            continue
        assert _findings(artifact) == [], name
        scanned += 1
    assert scanned >= 60
    # The run exercised real content, not empty strings.
    assert "pipeline_status=PASS" in emitted["cli.bench.text.stdout"]
    assert emitted["file.manifest"]["mode"] == "integrated"
    assert len([name for name in emitted if name.startswith("file.peers.")]) == 5


def test_emitted_artifacts_name_only_generic_hosts(emitted: dict[str, Any]) -> None:
    seen: set[str] = set()
    for name, artifact in emitted.items():
        if isinstance(artifact, (str, tuple)):
            continue
        for key, item in _walk(artifact):
            if key == "node_id":
                assert item in GENERIC_HOSTS, (name, item)
                seen.add(item)
    assert seen == GENERIC_HOSTS
    text = "\n".join(
        artifact if isinstance(artifact, str) else strict_dumps(artifact)
        for name, artifact in emitted.items()
        if name != "emitted.paths"
    )
    assert set(re.findall(r"\b(?:node|hv)-\d+\b", text)) == GENERIC_HOSTS
    assert set(re.findall(r"\bcircuit-[a-z0-9]+\b", text)) == {"circuit-15a", "circuit-20a"}


def test_emitted_output_never_echoes_filesystem_locations(emitted: dict[str, Any]) -> None:
    """Paths are caller input: only the CLI lines that name a written file may repeat them."""
    peers_dir, manifest_file, work = emitted["emitted.paths"]
    for name, artifact in emitted.items():
        if name == "emitted.paths" or name.endswith(".stderr"):
            continue
        text = artifact if isinstance(artifact, str) else strict_dumps(artifact)
        assert work not in text, name
        assert peers_dir not in text and manifest_file not in text, name


def test_every_emitted_document_and_result_is_marked_synthetic_and_simulated(
    emitted: dict[str, Any],
) -> None:
    documents = results = 0
    for name, artifact in emitted.items():
        if name.startswith("fixtures."):
            for family in INTEGRATION_FAMILIES:
                assert artifact[family]["synthetic"] is True, (name, family)
                documents += 1
            body = artifact["grid_envelope"]["body"]
            assert body["simulation_only"] is True
            assert type(body["speculative_credit_w"]) is float
            assert body["speculative_credit_w"] == 0.0
        if name.startswith("result."):
            assert artifact["manifest"]["safety"] == {
                "simulation_only": True,
                "speculative_credit_w": 0.0,
                "live_side_effects": False,
            }, name
            grid = artifact["stages"].get("grid")
            if grid is not None:
                assert grid["simulation_only"] is True, name
                assert grid["speculative_credit_w"] == 0.0, name
            results += 1
    assert documents == 4 * 2 * 2 * 5
    assert results >= 12


# -------------------------------------------------------------- denylist: repository files


def _new_source_files() -> list[Path]:
    return [
        PKG_ROOT / "schema_subset.py",
        PKG_ROOT / "integration_contracts.py",
        PKG_ROOT / "integration_fixtures.py",
        PKG_ROOT / "integration_pipeline.py",
        PKG_ROOT / "cli.py",
        PKG_ROOT / "__init__.py",
        PKG_ROOT / "schemas" / "__init__.py",
        PKG_ROOT / "schemas" / "bench_manifest.v1.schema.json",
        PKG_ROOT / "schemas" / "capability.v1.schema.json",
        PKG_ROOT / "schemas" / "receipt.v1.schema.json",
        REPO_ROOT / "tests" / "test_integration_pipeline.py",
        REPO_ROOT / "tests" / "test_integration_contract_compat.py",
        REPO_ROOT / "tests" / "test_integration_opsec_and_schema.py",
        REPO_ROOT / "docs" / "INTEGRATION_BENCH.md",
        REPO_ROOT / "README.md",
        REPO_ROOT / "pyproject.toml",
    ]


@pytest.mark.parametrize("path", _new_source_files(), ids=lambda path: path.name)
def test_repository_files_contain_zero_denylisted_content(path: Path) -> None:
    text = path.read_text(encoding="utf-8")
    assert len(text) > 200, path
    findings: list[str] = []
    for number, line in enumerate(text.splitlines(), start=1):
        findings.extend(f"{path.name}:{number}:{name}" for name in _text_findings(line))
    assert findings == []


def test_repository_scan_positive_control(tmp_path: Path) -> None:
    """The same line scan flags a planted sample in a file on disk."""
    planted = tmp_path / "planted.py"
    for name, sample in LEAK_SAMPLES.items():
        planted.write_text(f'CLEAN = "node-01"\nLEAK = "{sample}"\n', encoding="utf-8")
        hits = [
            number
            for number, line in enumerate(planted.read_text(encoding="utf-8").splitlines(), 1)
            if _text_findings(line)
        ]
        assert hits == [2], name


def test_integration_modules_use_only_generic_host_literals() -> None:
    """Every host-shaped string literal in the new modules is a generic node or hv name."""
    literals: set[str] = set()
    for name in ("integration_fixtures.py", "integration_pipeline.py", "integration_contracts.py"):
        tree = ast.parse((PKG_ROOT / name).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                literals.update(re.findall(r"\b[a-z][a-z0-9]*-\d{2,}\b", node.value))
    assert literals, "expected host literals in the reference fixtures"
    assert literals <= GENERIC_HOSTS | REFERENCE_WORKLOADS
    assert not any(_text_findings(item) for item in literals)


def test_license_file_is_untouched_by_this_suite() -> None:
    """The licence text is pinned in SHA256SUMS.txt; this guards against accidental edits."""
    sums = (REPO_ROOT / "SHA256SUMS.txt").read_text(encoding="utf-8")
    recorded = {
        line.split()[1].removeprefix("./"): line.split()[0] for line in sums.splitlines() if line
    }
    actual = hashlib.sha256((REPO_ROOT / "LICENSE").read_bytes()).hexdigest()
    assert recorded["LICENSE"] == actual


# --------------------------------------------------------------------- hostile peer input


class _EntryPoint:
    def __init__(self, name: str, loader: Any) -> None:
        self.name = name
        self._loader = loader

    def load(self) -> Any:
        if isinstance(self._loader, Exception):
            raise self._loader
        return self._loader


def _v3(doc: dict[str, Any], family: str) -> dict[str, Any]:
    doc = copy.deepcopy(doc)
    doc["schema_version"] = schema_version_for(family, 2).removesuffix("2") + "3"
    return doc


def _hostile_documents(sample: str) -> dict[str, Callable[[], dict[str, Any]]]:
    """Ways a peer document can carry ``sample``, keyed by injection site."""

    def atlas(mutate: Callable[[dict[str, Any]], Any]) -> Callable[[], dict[str, Any]]:
        def build() -> dict[str, Any]:
            docs = _peer_docs()
            replaced = mutate(docs["atlas_capability"])
            if replaced is not None:
                docs["atlas_capability"] = replaced
            return docs

        return build

    def set_body(key: str, value: Any) -> Callable[[dict[str, Any]], None]:
        def mutate(doc: dict[str, Any]) -> None:
            doc["body"][key] = value

        return mutate

    def set_header(key: str, value: Any) -> Callable[[dict[str, Any]], None]:
        def mutate(doc: dict[str, Any]) -> None:
            doc[key] = value

        return mutate

    def node_id(doc: dict[str, Any]) -> None:
        doc["body"]["nodes"][0]["node_id"] = sample

    def future(mutate: Callable[[dict[str, Any]], None]) -> Callable[[dict[str, Any]], Any]:
        def apply(doc: dict[str, Any]) -> dict[str, Any]:
            newer = _v3(doc, "atlas_capability")
            mutate(newer)
            return newer

        return apply

    def duplicate_key_text(doc: dict[str, Any]) -> str:
        key = json.dumps(sample)
        return "{" + f"{key}:1,{key}:2," + strict_dumps(doc)[1:]

    return {
        "unknown_field_value": atlas(set_body("free_text", sample)),
        "unknown_field_name": atlas(set_body(sample, 1)),
        "unknown_header_name": atlas(set_header(sample, 1)),
        "future_unknown_field_value": atlas(future(set_body("free_text", sample))),
        "future_unknown_field_name": atlas(future(set_body(sample, 1))),
        "future_field_named_internal": atlas(future(set_body("internal", {"local": sample}))),
        "identifier_value": atlas(node_id),
        "producer": atlas(set_header("producer", sample)),
        "schema_version": atlas(set_header("schema_version", sample)),
        "critical_extension": atlas(set_header("critical_extensions", [sample])),
        "cluster_id": atlas(set_body("cluster_id", sample)),
        "duplicate_key_text": atlas(duplicate_key_text),
        "raw_text": atlas(lambda _doc: sample),
        "raw_bytes": atlas(lambda _doc: sample.encode("utf-8")),
    }


_HOSTILE_SITES = sorted(_hostile_documents("x"))


def _assert_no_echo(result: dict[str, Any], sample: str, label: str) -> None:
    text = strict_dumps(result)
    assert sample not in text, label
    assert sample.lower() not in text.lower(), label
    assert _findings(result) == [], label


@pytest.mark.parametrize("site", _HOSTILE_SITES)
@pytest.mark.parametrize("name", sorted(LEAK_SAMPLES))
def test_hostile_peer_document_is_never_echoed(name: str, site: str) -> None:
    sample = LEAK_SAMPLES[name]
    docs = _hostile_documents(sample)[site]()
    result = _run(documents=docs)
    _assert_no_echo(result, sample, f"{name}@{site}")
    pin = _pins(result)["atlas_capability"]
    # Present-but-bad: rejected, dependents blocked, never swapped for the reference.
    assert result["pipeline_status"] == "FAIL_CLOSED"
    assert pin["source"] == "explicit_document"
    assert pin["peer_status"] == "REJECTED"
    assert result["stages"]["atlas"] is None
    assert result["manifest"]["result"] is None
    blocked = {link["stage"]: link["status"] for link in result["manifest"]["stage_chain"]}
    assert blocked["atlas"] == "FAIL_CLOSED"
    assert "OK" not in {blocked[stage] for stage in ("grid", "turing", "placement", "bench")}
    verification = verify_bench_manifest(result["manifest"], documents=docs)
    assert sample not in strict_dumps(verification.to_dict())
    assert verification.integrity == "VERIFIED"


def test_benign_unknown_field_of_a_newer_document_is_ignored_and_its_value_dropped() -> None:
    """Control for the matrix above: the same injection site passes with harmless content."""
    marker = "zz harmless marker value"
    docs = _hostile_documents(marker)["future_unknown_field_value"]()
    result = _run(documents=docs)
    assert result["pipeline_status"] == "PASS"
    pin = _pins(result)["atlas_capability"]
    assert (pin["peer_status"], pin["compat"]) == ("DISCOVERED", "downgraded")
    stage = result["capability_report"]["stages"][0]
    assert stage["ignored_fields"] == ["body.free_text"]
    assert marker not in strict_dumps(result)
    named = _hostile_documents(marker)["future_unknown_field_name"]()
    report = _run(documents=named)["capability_report"]["stages"][0]
    assert report["ignored_fields"] == ["body.<non-identifier>"]


def test_integration_gate_rejects_every_sample_and_package_scanner_its_documented_subset() -> None:
    """The integration path is stricter than the package scanner (any IPv4, email, chat token)."""
    from boylenet_ecosystem.integration_contracts import (
        assert_integration_opsec_clean,
        integration_opsec_findings,
    )
    from boylenet_ecosystem.opsec import OpsecViolationError, scan_text_for_opsec

    integration_only = {"ipv4_public", "email", "token_slack"}
    for name, sample in LEAK_SAMPLES.items():
        assert integration_opsec_findings(sample), name
        assert bool(scan_text_for_opsec(sample)) == (name not in integration_only), name
        for payload in (sample, sample.encode("utf-8"), {"a": [sample]}, {sample: 1}):
            with pytest.raises(OpsecViolationError):
                assert_integration_opsec_clean(payload, label="probe")
        docs = _peer_docs()
        docs["bench_plan"] = _v3(docs["bench_plan"], "bench_plan")
        docs["bench_plan"]["body"]["free_text"] = sample
        result = _run(documents=docs)
        assert _pins(result)["bench_plan"]["reason"] == "opsec_gate_rejected", name
        assert result["pipeline_status"] == "FAIL_CLOSED"
    for clean in (
        "node-01",
        "boylenet.integration.bench_plan.v2",
        "1.2.3",
        "1.2.3.4.5",
        "0.3/0.7",
        "a@b",
    ):
        assert integration_opsec_findings(clean) == [], clean
        assert_integration_opsec_clean({"x": [clean]}, label="probe")
    trailing_ipv4 = "host " + ".".join(("192", "0", "2", "1")) + "."
    assert "ipv4_address" in integration_opsec_findings(trailing_ipv4)
    with pytest.raises(OpsecViolationError):
        assert_integration_opsec_clean({"x": trailing_ipv4}, label="probe")


@pytest.mark.parametrize("name", sorted(LEAK_SAMPLES))
def test_hostile_entry_points_and_payload_files_are_never_echoed(name: str, tmp_path: Path) -> None:
    sample = LEAK_SAMPLES[name]
    peers = _peer_docs()
    payload_dir = tmp_path / "zz-private-dir-marker"
    payload_dir.mkdir()
    hostile = copy.deepcopy(peers["grid_envelope"])
    hostile["body"]["free_text"] = sample
    (payload_dir / "grid_envelope.json").write_text(strict_dumps(hostile), encoding="utf-8")
    (payload_dir / "turing_kernels.json").write_text(f"not json {sample}", encoding="utf-8")

    def entry_points(group: str) -> Iterable[Any]:
        if group != INTEGRATION_ENTRY_POINT_GROUP:
            return ()
        return [
            _EntryPoint("atlas_capability", RuntimeError(f"adapter failed near {sample}")),
            _EntryPoint(sample, RuntimeError(sample)),
            _EntryPoint("bench_plan", lambda: {"unexpected": sample}),
        ]

    result = _run(payload_dir=payload_dir, entry_points_fn=entry_points)
    _assert_no_echo(result, sample, name)
    text = strict_dumps(result)
    assert "zz-private-dir-marker" not in text
    assert str(tmp_path) not in text
    pins = _pins(result)
    assert result["pipeline_status"] == "FAIL_CLOSED"
    assert pins["atlas_capability"]["reason"] == "entry_point_load_failed:RuntimeError"
    assert pins["turing_kernels"]["reason"] == "strict_json_rejected"
    for family in ("atlas_capability", "grid_envelope", "turing_kernels", "bench_plan"):
        assert pins[family]["peer_status"] == "REJECTED", family
        assert pins[family]["source"] != "builtin_reference", family

    code, out, err = _cli(["integration-bench", "--payload-dir", str(payload_dir), "--json"])
    assert code == 1
    assert sample not in out + err
    assert "zz-private-dir-marker" not in out
    assert _text_findings(out) == []


@pytest.mark.parametrize("name", sorted(LEAK_SAMPLES))
def test_hostile_capability_manifests_do_not_reach_the_capability_report(
    name: str, tmp_path: Path
) -> None:
    sample = LEAK_SAMPLES[name]
    manifest_dir = tmp_path / "manifests"
    manifest_dir.mkdir()
    hostile = GRID_CAPABILITY.to_dict()
    hostile["project_id"] = sample
    (manifest_dir / "hostile.json").write_text(strict_dumps(hostile), encoding="utf-8")
    (manifest_dir / "broken.json").write_text(f"{{ {sample}", encoding="utf-8")
    result = _run(manifest_dir=manifest_dir)
    _assert_no_echo(result, sample, name)
    assert str(tmp_path) not in strict_dumps(result)
    assert result["pipeline_status"] == "PASS"
    ids = [peer["project_id"] for peer in result["capability_report"]["peer_capabilities"]]
    assert ids, "expected discovery records"
    known = {peer for peers in FAMILY_PEERS.values() for peer in peers}
    known |= {"boylenet-observatory-pub", "bulk-downloader", "unrecognized_peer"}
    assert set(ids) <= known
    assert "unrecognized_peer" in ids


# ------------------------------------------------------------------ bench manifest schema


def _manifests() -> dict[str, dict[str, Any]]:
    docs = _peer_docs()
    pinned = _peer_docs()
    pinned["bench_plan"]["body"]["pinned_result_sha256"] = "0" * 64
    pinned["bench_plan"]["critical_extensions"] = ["pinned_result_sha256"]
    return {
        "standalone": _run()["manifest"],
        "standalone_reader_v1": _run(reader_version=1)["manifest"],
        "integrated": _run(documents=docs, mode="integrated")["manifest"],
        "integrated_v1": _run(documents=_peer_docs(1), mode="integrated")["manifest"],
        "fail_closed": _run(documents=_unsafe_grid_docs())["manifest"],
        "fail_closed_no_peers": _run(mode="integrated")["manifest"],
        "pin_mismatch": _run(documents=pinned, mode="integrated")["manifest"],
    }


def test_bench_manifest_schema_is_valid_draft_2020_12_and_accepts_every_run_shape() -> None:
    schema = load_bench_manifest_schema()
    jsonschema.Draft202012Validator.check_schema(schema)
    assert schema["$schema"] == "https://json-schema.org/draft/2020-12/schema"
    assert_schema_supported(schema)
    validator = jsonschema.Draft202012Validator(schema)
    manifests = _manifests()
    assert {m["pipeline_status"] for m in manifests.values()} == {
        "PASS",
        "FAIL_CLOSED",
        "PIN_MISMATCH",
    }
    for name, manifest in manifests.items():
        wire = strict_loads(strict_dumps(manifest))
        assert list(validator.iter_errors(wire)) == [], name
        assert schema_violations(wire, schema) == [], name


def test_schema_pins_are_canonical_digests_of_the_bundled_schemas() -> None:
    manifest = _run()["manifest"]
    assert sorted(manifest["schema_pins"]) == sorted(BUNDLED_SCHEMA_FILENAMES)
    for filename, digest in manifest["schema_pins"].items():
        parsed = json.loads((PKG_ROOT / "schemas" / filename).read_text(encoding="utf-8"))
        assert digest == _sha256(parsed), filename


def _mutations(instance: Any, path: tuple[Any, ...] = ()) -> Iterable[tuple[str, Any]]:
    """Single-point mutations of every node in ``instance`` (deletions, type swaps, extras)."""

    def replaced(value: Any) -> Any:
        clone = copy.deepcopy(root)
        target = clone
        for step in path[:-1]:
            target = target[step]
        target[path[-1]] = value
        return clone

    root = _mutations.root  # type: ignore[attr-defined]
    label = "/".join(str(step) for step in path)
    if path:
        swaps: list[Any] = [None, True, False, 0, -1, 1.5, "", "x", [], {}, [0], {"x": 1}]
        swaps += ["F" * 64, "g" * 64, "0" * 63, "PASS", "pass", "standalone", 2**70]
        for index, value in enumerate(swaps):
            if _sha256([value]) == _sha256([instance]):
                continue  # canonically the same JSON value (0 and 0.0), so not an edit
            yield f"{label}:swap{index}", replaced(value)
    if isinstance(instance, dict):
        for key in instance:
            clone = copy.deepcopy(root)
            target = clone
            for step in path:
                target = target[step]
            del target[key]
            yield f"{label}:del:{key}", clone
        clone = copy.deepcopy(root)
        target = clone
        for step in path:
            target = target[step]
        target["zz_extra"] = 1
        yield f"{label}:extra", clone
        for key, item in instance.items():
            yield from _mutations(item, (*path, key))
    elif isinstance(instance, list):
        for variant, edit in (
            ("pop", lambda items: items[:-1]),
            ("dup", lambda items: items + items[-1:]),
            ("empty", lambda items: []),
            ("reverse", lambda items: items[::-1]),
        ):
            clone = copy.deepcopy(root)
            target = clone
            for step in path[:-1]:
                target = target[step]
            if path:
                target[path[-1]] = edit(copy.deepcopy(instance)) if instance else [1]
                yield f"{label}:{variant}", clone
        for index, item in enumerate(instance[:2]):
            yield from _mutations(item, (*path, index))


def _mutation_corpus(instance: Any) -> list[tuple[str, Any]]:
    _mutations.root = instance  # type: ignore[attr-defined]
    return list(_mutations(instance))


def _schema_cases() -> list[tuple[str, dict[str, Any], Any]]:
    manifests = _manifests()
    return [
        ("bench_manifest.pass", load_bench_manifest_schema(), manifests["integrated"]),
        ("bench_manifest.fail_closed", load_bench_manifest_schema(), manifests["fail_closed"]),
        ("capability", load_capability_schema(), GRID_CAPABILITY.to_dict()),
        (
            "receipt",
            load_receipt_schema(),
            adapt_bench_receipt(bench_synthetic_fixture()).to_dict(),
        ),
    ]


@pytest.mark.parametrize("case", _schema_cases(), ids=lambda case: case[0])
def test_schema_subset_validator_agrees_with_jsonschema_on_a_mutation_corpus(
    case: tuple[str, dict[str, Any], Any],
) -> None:
    """Differential test: the stdlib validator and ``jsonschema`` accept the same instances."""
    _name, schema, instance = case
    instance = strict_loads(strict_dumps(instance))
    reference = jsonschema.Draft202012Validator(schema)
    assert list(reference.iter_errors(instance)) == []
    assert schema_violations(instance, schema) == []
    corpus = _mutation_corpus(instance)
    assert len(corpus) > 300
    rejected = 0
    disagreements = []
    for label, mutated in corpus:
        expected_ok = not list(reference.iter_errors(mutated))
        actual_ok = not schema_violations(mutated, schema)
        if expected_ok != actual_ok:
            disagreements.append((label, expected_ok, actual_ok))
        rejected += not actual_ok
    assert disagreements == []
    # Positive control: the corpus really contains invalid instances, and plenty of them.
    assert rejected > len(corpus) // 2


@pytest.mark.parametrize(
    "schema",
    [
        {"oneOf": [{"type": "string"}]},
        {"anyOf": [{"type": "string"}]},
        {"not": {"type": "string"}},
        {"type": "object", "patternProperties": {"^x": {}}},
        {"type": "string", "format": "email"},
        {"type": "object", "properties": {"a": {"dependentRequired": {}}}},
        {"type": "array", "prefixItems": [{}]},
        {"type": "array", "items": {"contains": {}}},
        {"$ref": "https://example.org/schema.json"},
        {"$ref": "#/definitions/x"},
        {"$ref": "#/$defs/missing"},
        {"type": "widget"},
        {"allOf": {"type": "string"}},
        {"required": "a"},
        {"minLength": -1},
        {"minLength": True},
        {"minimum": "0"},
        {"pattern": "("},
        {"properties": []},
        {"if": {"type": "string"}, "then": {"unknownKeyword": 1}},
        {"$defs": {"x": {"propertyNames": {}}}},
    ],
    ids=lambda schema: next(iter(schema)) + "." + str(len(strict_dumps(schema))),
)
def test_schema_subset_validator_fails_closed_on_anything_it_cannot_evaluate(
    schema: dict[str, Any],
) -> None:
    """An unsupported or malformed keyword is an error, never a silent pass."""
    instance: Any
    for instance in ("x", 1, {}, [], None, {"a": 1}):
        with pytest.raises(SchemaSubsetError):
            schema_violations(instance, schema)


def test_schema_subset_validator_rejects_runaway_schemas() -> None:
    nested: dict[str, Any] = {"type": "object"}
    for _ in range(200):
        nested = {"type": "object", "properties": {"a": nested}}
    with pytest.raises(SchemaSubsetError):
        schema_violations({}, nested)
    loop = {"$defs": {"a": {"$ref": "#/$defs/a"}}, "$ref": "#/$defs/a"}
    with pytest.raises(SchemaSubsetError):
        schema_violations({}, loop)


def test_bundled_schemas_use_only_supported_keywords() -> None:
    used: set[str] = set()

    def collect(node: Any, in_properties: bool = False) -> None:
        if isinstance(node, dict):
            for key, value in node.items():
                if not in_properties:
                    used.add(key)
                collect(value, key in ("properties", "$defs") and not in_properties)
        elif isinstance(node, list):
            for item in node:
                collect(item)

    for loader in (load_bench_manifest_schema, load_capability_schema, load_receipt_schema):
        schema = loader()
        assert_schema_supported(schema)
        collect(schema)
    keywords = {key for key in used if key in SUPPORTED_KEYWORDS}
    assert {"type", "required", "properties", "additionalProperties", "const"} <= keywords


# ------------------------------------------------------------------ manifest tamper matrix


def _reseal(manifest: dict[str, Any]) -> dict[str, Any]:
    body = {key: value for key, value in manifest.items() if key != "manifest_sha256"}
    manifest["manifest_sha256"] = _sha256(body)
    return manifest


def _reforge(manifest: dict[str, Any]) -> dict[str, Any]:
    """Recompute every digest a forger can: result, bench output, chain, head, and seal."""
    outputs = {link["stage"]: link["output_sha256"] for link in manifest["stage_chain"]}
    manifest["result_sha256"] = _sha256(
        {
            "result": manifest["result"],
            "stage_outputs": {stage: outputs[stage] for stage in STAGE_ORDER[:-1]},
        }
    )
    bench = manifest["stage_chain"][-1]
    bench["output_sha256"] = _sha256(
        {
            "stage": "bench",
            "plan_seed": manifest["seed"],
            "result": manifest["result"],
            "result_sha256": manifest["result_sha256"],
            "pin_status": manifest["pin_status"],
        }
    )
    previous = _sha256(
        {
            "chain": "boylenet.integration.bench_manifest.v1",
            "seed": manifest["seed"],
            "reader_version": manifest["reader_version"],
            "requested_mode": manifest["requested_mode"],
        }
    )
    for link in manifest["stage_chain"]:
        previous = _sha256(
            {
                "previous": previous,
                "stage": link["stage"],
                "status": link["status"],
                "input_sha256": link["input_sha256"],
                "output_sha256": link["output_sha256"],
            }
        )
        link["chain_sha256"] = previous
    manifest["chain_head_sha256"] = previous
    return _reseal(manifest)


def _verify(manifest: Any, **kwargs: Any) -> Any:
    kwargs.setdefault("entry_points_fn", _no_entry_points)
    return verify_bench_manifest(manifest, **kwargs)


def test_untampered_manifests_verify_and_reproduce() -> None:
    standalone = _run()["manifest"]
    outcome = _verify(strict_dumps(standalone))
    assert outcome.to_dict() == {
        "ok": True,
        "integrity": "VERIFIED",
        "reproduction": "REPRODUCED",
        "reason": "verified",
        "manifest_sha256": standalone["manifest_sha256"],
    }
    # The helpers below reproduce the package digests exactly (control for the forgeries).
    assert _reforge(copy.deepcopy(standalone)) == standalone
    docs = _peer_docs()
    integrated = _run(documents=docs, mode="integrated")["manifest"]
    assert _reforge(copy.deepcopy(integrated)) == integrated
    assert _verify(integrated, documents=docs).ok is True
    integrity_only = _verify(integrated, reproduce=False)
    assert (integrity_only.ok, integrity_only.reproduction) == (True, "SKIPPED")
    absent = verify_bench_manifest(integrated)
    assert (absent.ok, absent.integrity, absent.reproduction, absent.reason) == (
        False,
        "VERIFIED",
        "COULD_NOT_LOOK",
        "peer_documents_not_supplied",
    )


def test_every_single_field_edit_without_resealing_is_rejected() -> None:
    manifest = strict_loads(strict_dumps(_run()["manifest"]))
    corpus = _mutation_corpus(manifest)
    assert len(corpus) > 500
    for label, mutated in corpus:
        outcome = _verify(mutated)
        assert outcome.ok is False, label
        assert outcome.integrity == "REJECTED", label
        assert outcome.reproduction == "NOT_ATTEMPTED", label
        assert outcome.manifest_sha256 is None, label


def _resealed_tampers() -> list[tuple[str, Callable[[dict[str, Any]], Any], str]]:
    def edit(path: tuple[Any, ...], value: Any) -> Callable[[dict[str, Any]], None]:
        def apply(manifest: dict[str, Any]) -> None:
            target: Any = manifest
            for step in path[:-1]:
                target = target[step]
            target[path[-1]] = value

        return apply

    def swap_chain(manifest: dict[str, Any]) -> None:
        chain = manifest["stage_chain"]
        chain[0], chain[1] = chain[1], chain[0]

    def swap_pins(manifest: dict[str, Any]) -> None:
        pins = manifest["contract_pins"]
        pins[0], pins[1] = pins[1], pins[0]

    def drop_result(manifest: dict[str, Any]) -> None:
        manifest["result"] = None
        manifest["result_sha256"] = None
        manifest["pin_status"] = "NOT_EVALUATED"

    return [
        ("safety.simulation_only", edit(("safety", "simulation_only"), False), "schema_violation"),
        ("safety.credit", edit(("safety", "speculative_credit_w"), 250.0), "schema_violation"),
        ("safety.credit_bool", edit(("safety", "speculative_credit_w"), False), "schema_violation"),
        ("safety.live", edit(("safety", "live_side_effects"), True), "schema_violation"),
        ("result.joules", edit(("result", "total_joules"), 1.0), "result_digest_mismatch"),
        ("result.placed", edit(("result", "placed_count"), 5), "result_digest_mismatch"),
        ("result_sha256", edit(("result_sha256",), "0" * 64), "result_digest_mismatch"),
        ("chain.output", edit(("stage_chain", 1, "output_sha256"), "0" * 64), "stage_chain_broken"),
        ("chain.input", edit(("stage_chain", 2, "input_sha256"), "0" * 64), "stage_chain_broken"),
        ("chain.link", edit(("stage_chain", 3, "chain_sha256"), "0" * 64), "stage_chain_broken"),
        ("chain.head", edit(("chain_head_sha256",), "0" * 64), "stage_chain_head_mismatch"),
        ("chain.order", swap_chain, "stage_chain_out_of_order"),
        ("pins.order", swap_pins, "contract_pins_out_of_order"),
        ("schema_pins.empty", edit(("schema_pins",), {}), "schema_pins_mismatch"),
        (
            "schema_pins.digest",
            edit(("schema_pins", "bench_manifest.v1.schema.json"), "0" * 64),
            "schema_pins_mismatch",
        ),
        ("mode.inconsistent", edit(("mode",), "integrated"), "mode_inconsistent"),
        (
            "pin.peer_status_mismatch",
            edit(("contract_pins", 0, "peer_status"), "DISCOVERED"),
            "contract_pin_status_inconsistent",
        ),
        (
            "pin.rejected_stage_ok",
            edit(("contract_pins", 0, "peer_status"), "REJECTED"),
            "contract_pin_status_inconsistent",
        ),
        (
            "pin.missing_digest",
            edit(("contract_pins", 0, "body_sha256"), None),
            "contract_pin_fields_inconsistent",
        ),
        ("seed", edit(("seed",), 1), "stage_chain_broken"),
        ("reader_version", edit(("reader_version",), 1), "stage_chain_broken"),
        ("requested_mode", edit(("requested_mode",), "standalone"), "stage_chain_broken"),
        ("status.fail_closed", edit(("pipeline_status",), "FAIL_CLOSED"), "pipeline_status"),
        ("status.pin", edit(("pipeline_status",), "PIN_MISMATCH"), "pin_status_inconsistent"),
        ("pin_status", edit(("pin_status",), "MISMATCH"), "bench_output_mismatch"),
        ("result.dropped", drop_result, "result_presence_inconsistent"),
    ]


@pytest.mark.parametrize("case", _resealed_tampers(), ids=lambda case: case[0])
def test_resealed_tampering_is_caught_by_the_integrity_checks(
    case: tuple[str, Callable[[dict[str, Any]], Any], str],
) -> None:
    """Fixing up ``manifest_sha256`` after an edit is not enough to pass integrity."""
    _label, tamper, reason = case
    manifest = strict_loads(strict_dumps(_run()["manifest"]))
    tamper(manifest)
    outcome = _verify(_reseal(manifest))
    assert outcome.ok is False
    assert outcome.integrity == "REJECTED"
    assert outcome.reason.startswith(reason), outcome.reason


def _consistent_forgeries() -> list[tuple[str, Callable[[dict[str, Any]], None]]]:
    def set_joules(manifest: dict[str, Any]) -> None:
        manifest["result"]["total_joules"] = 1.0

    def set_latency(manifest: dict[str, Any]) -> None:
        manifest["result"]["total_latency_s"] = 0.001

    def set_partial_placement(manifest: dict[str, Any]) -> None:
        manifest["result"]["placed_count"] = 5
        manifest["result"]["unplaced_count"] = 1
        manifest["result"]["selected_regime_counts"]["WMMA"] -= 1
        manifest["pipeline_status"] = "PARTIAL"

    def set_aggregate_failed(manifest: dict[str, Any]) -> None:
        manifest["result"]["aggregate_envelope_ok"] = False
        manifest["pipeline_status"] = "PARTIAL"

    def set_zero_placed(manifest: dict[str, Any]) -> None:
        manifest["result"]["placed_count"] = 0
        manifest["result"]["unplaced_count"] = manifest["result"]["workload_count"]
        manifest["result"]["admissible_candidates"] = 0
        manifest["result"]["selected_regime_counts"] = dict.fromkeys(
            manifest["result"]["selected_regime_counts"], 0
        )
        manifest["result"]["total_latency_s"] = 0.0
        manifest["result"]["total_joules"] = 0.0
        manifest["pipeline_status"] = "NO_ADMISSIBLE_PLACEMENT"

    return [
        ("total_joules", set_joules),
        ("total_latency_s", set_latency),
        ("partial_placement", set_partial_placement),
        ("aggregate_envelope_ok", set_aggregate_failed),
        ("no_admissible_placement", set_zero_placed),
    ]


@pytest.mark.parametrize("case", _consistent_forgeries(), ids=lambda case: case[0])
def test_fully_reforged_manifest_passes_integrity_but_fails_reproduction(
    case: tuple[str, Callable[[dict[str, Any]], None]],
) -> None:
    """Manifests are unsigned: a consistent forgery is only caught by re-running the pipeline."""
    _label, mutate = case
    manifest = strict_loads(strict_dumps(_run()["manifest"]))
    before = manifest["manifest_sha256"]
    mutate(manifest)
    forged = _reforge(manifest)
    assert forged["manifest_sha256"] != before
    integrity = _verify(forged, reproduce=False)
    assert (integrity.ok, integrity.integrity) == (True, "VERIFIED")
    outcome = _verify(forged)
    assert outcome.ok is False
    assert outcome.integrity == "VERIFIED"
    assert outcome.reproduction == "DIVERGED"
    assert outcome.reason == "rerun_manifest_digest_differs"

    code, out, _err = _cli_verify(forged)
    assert code == 1
    assert "DIVERGED" in out


def _inconsistent_reforgeries() -> list[tuple[str, Callable[[dict[str, Any]], None], str]]:
    def placed_count_only(manifest: dict[str, Any]) -> None:
        manifest["result"]["placed_count"] = 5

    def aggregate_false_but_pass(manifest: dict[str, Any]) -> None:
        manifest["result"]["aggregate_envelope_ok"] = False

    def zero_placed_but_pass(manifest: dict[str, Any]) -> None:
        manifest["result"]["placed_count"] = 0
        manifest["result"]["unplaced_count"] = manifest["result"]["workload_count"]
        manifest["result"]["admissible_candidates"] = 0
        manifest["result"]["selected_regime_counts"] = dict.fromkeys(
            manifest["result"]["selected_regime_counts"], 0
        )
        manifest["result"]["total_latency_s"] = 0.0
        manifest["result"]["total_joules"] = 0.0
        manifest["pipeline_status"] = "PASS"

    def pin_not_evaluated_with_result(manifest: dict[str, Any]) -> None:
        manifest["pin_status"] = "NOT_EVALUATED"

    def regime_sum_mismatch(manifest: dict[str, Any]) -> None:
        manifest["result"]["selected_regime_counts"]["WMMA"] -= 1

    def zero_admissible_with_placed(manifest: dict[str, Any]) -> None:
        manifest["result"]["admissible_candidates"] = 0

    return [
        ("placed_count_only", placed_count_only, "result_counts_inconsistent"),
        ("aggregate_false_but_pass", aggregate_false_but_pass, "pipeline_status_inconsistent"),
        ("zero_placed_but_pass", zero_placed_but_pass, "pipeline_status_inconsistent"),
        ("pin_not_evaluated_with_result", pin_not_evaluated_with_result, "pin_status_inconsistent"),
        ("regime_sum_mismatch", regime_sum_mismatch, "result_counts_inconsistent"),
        ("zero_admissible_with_placed", zero_admissible_with_placed, "result_counts_inconsistent"),
    ]


@pytest.mark.parametrize("case", _inconsistent_reforgeries(), ids=lambda case: case[0])
def test_inconsistent_reforged_manifest_is_rejected_by_integrity(
    case: tuple[str, Callable[[dict[str, Any]], None], str],
) -> None:
    """Recomputing every digest cannot hide contradictory counts or pipeline status."""
    _label, mutate, expected_reason = case
    manifest = strict_loads(strict_dumps(_run()["manifest"]))
    mutate(manifest)
    forged = _reforge(manifest)
    integrity = _verify(forged, reproduce=False)
    assert integrity.ok is False
    assert integrity.integrity == "REJECTED"
    assert integrity.reproduction == "NOT_ATTEMPTED"
    assert integrity.reason == expected_reason
    assert integrity.manifest_sha256 is None


def _cli_verify(manifest: dict[str, Any]) -> tuple[int, str, str]:
    import tempfile

    with tempfile.TemporaryDirectory() as work:
        path = Path(work) / "manifest.json"
        path.write_text(strict_dumps(manifest), encoding="utf-8")
        return _cli(["integration-verify", str(path)])


def test_reproduction_diverges_when_the_supplied_peer_documents_differ() -> None:
    docs = _peer_docs()
    manifest = _run(documents=docs, mode="integrated")["manifest"]
    assert _verify(manifest, documents=docs).reproduction == "REPRODUCED"
    other_seed = _peer_docs(seed=DEFAULT_SEED + 1)
    other_seed["bench_plan"] = docs["bench_plan"]
    changed = _verify(manifest, documents=other_seed)
    assert (changed.ok, changed.integrity, changed.reproduction) == (False, "VERIFIED", "DIVERGED")
    edited = _peer_docs()
    edited["grid_envelope"]["body"]["circuit_baseline_w"]["circuit-20a"] += 1.0
    assert _verify(manifest, documents=edited).reproduction == "DIVERGED"
    missing = {family: doc for family, doc in docs.items() if family != "turing_kernels"}
    assert _verify(manifest, documents=missing).reproduction == "DIVERGED"
    unsafe = _verify(manifest, documents=_unsafe_grid_docs())
    assert (unsafe.ok, unsafe.reproduction) == (False, "DIVERGED")


@pytest.mark.parametrize(
    "raw",
    [
        None,
        0,
        1.5,
        True,
        "",
        " ",
        "{",
        "[]",
        "null",
        '"text"',
        "{}",
        '{"a":1,"a":2}',
        '{"seed":NaN}',
        '{"seed":1e999}',
        "[" * 5000 + "]" * 5000,
        b"",
        b"\xff\xfe\x00",
        b'{"schema_version":"boylenet.integration.bench_manifest.v1"}',
        "\ud800",
        [],
        [1, 2],
        {},
        {"schema_version": "boylenet.integration.bench_manifest.v1"},
        {"manifest_sha256": "0" * 64},
        {1: 2},
        object(),
        float("nan"),
    ],
    ids=lambda raw: f"{type(raw).__name__}.{len(repr(raw))}",
)
def test_verifier_never_raises_on_garbage(raw: Any) -> None:
    outcome = _verify(raw)
    assert outcome.ok is False
    assert outcome.integrity == "REJECTED"
    assert outcome.reproduction == "NOT_ATTEMPTED"
    assert outcome.manifest_sha256 is None
    assert _text_findings(outcome.reason) == []


@pytest.mark.parametrize("name", sorted(LEAK_SAMPLES))
def test_verifier_does_not_echo_hostile_manifest_content(name: str) -> None:
    sample = LEAK_SAMPLES[name]
    base = strict_loads(strict_dumps(_run()["manifest"]))
    key = json.dumps(sample)
    candidates: list[Any] = [
        sample,
        "{" + f"{key}:1,{key}:2" + "}",
        "{" + f"{key}:1,{key}:2," + strict_dumps(base)[1:],
        {**base, sample: 1},
        _reseal({**copy.deepcopy(base), "mode": sample}),
        _reseal({**copy.deepcopy(base), "zz_note": sample}),
        _reseal({**copy.deepcopy(base), "schema_pins": {sample: "0" * 64}}),
    ]
    reason = copy.deepcopy(base)
    reason["contract_pins"][0]["reason"] = sample
    candidates.append(_reseal(reason))
    for index, candidate in enumerate(candidates):
        outcome = _verify(candidate)
        rendered = strict_dumps(outcome.to_dict())
        assert outcome.ok is False, (name, index)
        assert sample not in rendered, (name, index)
        assert _text_findings(rendered) == [], (name, index)
