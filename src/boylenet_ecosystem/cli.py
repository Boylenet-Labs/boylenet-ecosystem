"""Command-line interface for ``boylenet-ecosystem``."""

from __future__ import annotations

import argparse
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from boylenet_ecosystem.adapters import (
    adapt_atlas_manifest,
    adapt_bd_workload_receipt,
    adapt_bench_receipt,
    adapt_fabric_magkv02_frame,
    adapt_fabric_receipt,
    adapt_grid_policy,
    adapt_multipath_receipt,
    adapt_observatory_snapshot,
    adapt_triad_receipt,
    adapt_turing_kv_summary,
    adapt_turing_receipt,
    adapt_ups_thermal_safety_bundle,
)
from boylenet_ecosystem.contracts import (
    ContractValidationError,
    validate_capability,
    validate_receipt,
)
from boylenet_ecosystem.discovery import DEFAULT_EXPECTED_PEERS, discover_capabilities
from boylenet_ecosystem.integration_contracts import (
    INTEGRATION_FAMILIES,
    LATEST_CONTRACT_VERSION,
    SUPPORTED_READER_VERSIONS,
)
from boylenet_ecosystem.integration_fixtures import DEFAULT_SEED, build_reference_documents
from boylenet_ecosystem.integration_pipeline import (
    PIPELINE_MODES,
    run_integration_pipeline,
    verify_bench_manifest,
)
from boylenet_ecosystem.opsec import OpsecViolationError
from boylenet_ecosystem.pipeline import run_demo_pipeline
from boylenet_ecosystem.strict_json import MAX_JSON_BYTES, StrictJSONError, strict_dumps
from boylenet_ecosystem.v26_pipeline import (
    V26_MODES,
    adapt_bench_byte_iso_gate,
    run_v26_composition_pipeline,
)


def _validate_file(
    path: Path, kind: str, *, now_epoch_s: float | None = None
) -> dict[str, Any]:
    if now_epoch_s is not None and kind != "ups-thermal-safety":
        raise ContractValidationError(
            "--now-epoch-s is only supported with --kind ups-thermal-safety"
        )
    raw = path.read_bytes()
    if kind == "capability":
        return validate_capability(raw).to_dict()
    if kind == "receipt":
        return validate_receipt(raw).to_dict()
    if kind == "atlas":
        return adapt_atlas_manifest(raw).to_dict()
    if kind == "grid-policy":
        return adapt_grid_policy(raw).to_dict()
    if kind == "bench":
        return adapt_bench_receipt(raw).to_dict()
    if kind == "fabric":
        return adapt_fabric_receipt(raw).to_dict()
    if kind == "triad":
        return adapt_triad_receipt(raw).to_dict()
    if kind == "multipath":
        return adapt_multipath_receipt(raw).to_dict()
    if kind == "turing":
        return adapt_turing_receipt(raw).to_dict()
    if kind == "turing-kv":
        return adapt_turing_kv_summary(raw).to_dict()
    if kind == "fabric-magkv02":
        return adapt_fabric_magkv02_frame(raw).to_dict()
    if kind == "ups-thermal-safety":
        return adapt_ups_thermal_safety_bundle(raw, now_epoch_s=now_epoch_s).to_dict()
    if kind == "bench-byte-iso":
        return adapt_bench_byte_iso_gate(raw).to_dict()
    if kind == "bd":
        return adapt_bd_workload_receipt(raw).to_dict()
    if kind == "observatory":
        return adapt_observatory_snapshot(raw).to_dict()
    raise ContractValidationError(f"unsupported validation kind: {kind!r}")


def _v26_compose(args: argparse.Namespace) -> int:
    """Run the v2.6 multi-adapter composition pipeline (standalone or integrated)."""
    payload_kwargs: dict[str, Any] = {}
    if args.payload_dir is not None:
        root = Path(args.payload_dir)
        if not root.exists() or not root.is_dir():
            raise ContractValidationError("--payload-dir does not exist or is not a directory")
        for key in (
            "turing_kv",
            "fabric_magkv",
            "bench_byte_iso",
            "flight_recorder_evidence",
            "grid_rebalance_plan",
            "thermal_admission_plan",
        ):
            candidate = root / f"{key}.json"
            if candidate.exists() or candidate.is_symlink():
                if not candidate.is_file():
                    raise ContractValidationError(f"{candidate.name} is not a regular file")
                if candidate.stat().st_size > MAX_JSON_BYTES:
                    raise ContractValidationError(f"{candidate.name} exceeds max JSON size")
                payload_kwargs[key] = candidate.read_bytes()
        if args.mode == "auto" and not payload_kwargs:
            raise ContractValidationError("--payload-dir contains no v2.6 peer payloads")

    output = run_v26_composition_pipeline(
        mode=args.mode,
        seed=args.seed,
        now_epoch_s=args.now_epoch_s,
        **payload_kwargs,
    )
    if args.json:
        sys.stdout.write(strict_dumps(output, indent=2) + "\n")
    else:
        sys.stdout.write(
            f"pipeline_status={output['pipeline_status']} mode={output['mode']} "
            f"requested={output['requested_mode']} seed={output['seed']} "
            f"simulation_only={str(output['safety']['simulation_only']).lower()} "
            f"live_actuator_writes={output['safety']['live_actuator_writes']} "
            f"live_clearance_granted={str(output['safety']['live_clearance_granted']).lower()} "
            f"composition_sha256={output['composition_sha256']}\n"
        )
        for link in output["stage_chain"]:
            sys.stdout.write(
                f"  {link['stage']}: {link['status']} peer={link['peer_status']} "
                f"source={link['source']} - {link['reason']}\n"
            )
    return 0 if output["pipeline_status"] == "PASS" else 1


def _integration_bench(args: argparse.Namespace) -> int:
    """Run the integration benchmark ``--repeat`` times and require identical manifests."""
    if args.repeat < 1:
        raise ContractValidationError("--repeat must be >= 1")
    started = time.perf_counter()
    output: dict[str, Any] = {}
    digests: set[str] = set()
    for _ in range(args.repeat):
        output = run_integration_pipeline(
            seed=args.seed,
            mode=args.mode,
            reader_version=args.reader_version,
            payload_dir=args.payload_dir,
            manifest_dir=args.manifest_dir,
        )
        digests.add(output["manifest"]["manifest_sha256"])
    elapsed_ms = (time.perf_counter() - started) * 1000.0 / args.repeat
    manifest = output["manifest"]
    deterministic = len(digests) == 1

    if args.out is not None:
        Path(args.out).write_text(strict_dumps(manifest, indent=2) + "\n", encoding="utf-8")
    if args.json:
        payload = output if args.full else manifest
        sys.stdout.write(strict_dumps(payload, indent=2) + "\n")
    else:
        result = manifest["result"]
        placed = f"{result['placed_count']}/{result['workload_count']}" if result else "n/a"
        regimes = (
            ",".join(f"{name}:{count}" for name, count in result["sm75_regime_counts"].items())
            if result
            else "n/a"
        )
        sys.stdout.write(
            f"pipeline_status={manifest['pipeline_status']} mode={manifest['mode']} "
            f"requested={manifest['requested_mode']} "
            f"seed={manifest['seed']} reader=v{manifest['reader_version']} placed={placed} "
            f"sm75_regimes={regimes} pin={manifest['pin_status']} "
            f"manifest_sha256={manifest['manifest_sha256']}\n"
        )
        for stage in output["capability_report"]["stages"]:
            link = next(x for x in manifest["stage_chain"] if x["stage"] == stage["stage"])
            sys.stdout.write(
                f"  {stage['stage']}: {link['status']} peer={stage['peer_status']} "
                f"source={stage['source']} compat={stage['compat']} - {link['reason']}\n"
            )
    sys.stderr.write(
        f"runs={args.repeat} deterministic={str(deterministic).lower()} mean_ms={elapsed_ms:.1f}\n"
    )
    if not deterministic:
        sys.stderr.write("error: repeated runs produced different manifests\n")
        return 1
    return 0 if manifest["pipeline_status"] == "PASS" else 1


def _integration_fixtures(args: argparse.Namespace) -> int:
    """Write the synthetic reference documents as example peer payload files."""
    out_dir = Path(args.out_dir)
    documents = build_reference_documents(args.seed, version=args.contract_version, as_peers=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    for family in INTEGRATION_FAMILIES:
        target = out_dir / f"{family}.json"
        target.write_text(strict_dumps(documents[family], indent=2) + "\n", encoding="utf-8")
        sys.stdout.write(f"wrote {target.name} ({documents[family]['schema_version']})\n")
    return 0


def _integration_verify(args: argparse.Namespace) -> int:
    """Verify a bench manifest file and, unless disabled, reproduce it."""
    verification = verify_bench_manifest(
        Path(args.manifest).read_bytes(),
        reproduce=not args.no_reproduce,
        payload_dir=args.payload_dir,
    )
    if args.json:
        sys.stdout.write(strict_dumps(verification.to_dict(), indent=2) + "\n")
    else:
        sys.stdout.write(
            f"verification={'OK' if verification.ok else 'FAILED'} "
            f"integrity={verification.integrity} reproduction={verification.reproduction} "
            f"reason={verification.reason}\n"
        )
    return 0 if verification.ok else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="boylenet-ecosystem",
        description="Standalone contract discovery, validation, and demo pipeline CLI.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_disc = sub.add_parser("discover", help="Discover optional peer capabilities.")
    p_disc.add_argument(
        "--manifest-dir", default=None, help="Optional directory of capability JSON files."
    )
    p_disc.add_argument(
        "--peer", action="append", default=None, help="Expected peer ID (repeatable)."
    )
    p_disc.add_argument("--json", action="store_true", help="Emit JSON output.")

    p_val = sub.add_parser("validate", help="Validate a capability, receipt, or peer payload.")
    p_val.add_argument("file", help="Path to JSON file.")
    p_val.add_argument(
        "--kind",
        default="receipt",
        choices=(
            "capability",
            "receipt",
            "atlas",
            "grid-policy",
            "bench",
            "fabric",
            "triad",
            "multipath",
            "turing",
            "turing-kv",
            "fabric-magkv02",
            "ups-thermal-safety",
            "bench-byte-iso",
            "bd",
            "observatory",
        ),
        help="Payload contract kind.",
    )
    p_val.add_argument(
        "--now-epoch-s",
        type=float,
        default=None,
        help=(
            "Optional reference UTC epoch in seconds; when provided with "
            "--kind ups-thermal-safety, overrides the bundle's now_epoch_s."
        ),
    )

    p_demo = sub.add_parser("demo-pipeline", help="Run the full standalone demo pipeline.")
    p_demo.add_argument(
        "--manifest-dir", default=None, help="Optional directory of capability JSON files."
    )
    p_demo.add_argument("--json", action="store_true", help="Emit JSON output.")

    p_bench = sub.add_parser(
        "integration-bench",
        help="Run the five-project integration benchmark and emit a reproducibility manifest.",
    )
    p_bench.add_argument(
        "--seed", type=int, default=None, help=f"Deterministic seed (default {DEFAULT_SEED})."
    )
    p_bench.add_argument(
        "--mode",
        default="auto",
        choices=PIPELINE_MODES,
        help="auto: use present peers; standalone: ignore peers; integrated: require all peers.",
    )
    p_bench.add_argument(
        "--payload-dir", default=None, help="Directory of peer <family>.json contract documents."
    )
    p_bench.add_argument(
        "--manifest-dir", default=None, help="Optional directory of capability JSON files."
    )
    p_bench.add_argument(
        "--reader-version",
        type=int,
        default=LATEST_CONTRACT_VERSION,
        choices=SUPPORTED_READER_VERSIONS,
        help="Contract version the readers implement.",
    )
    p_bench.add_argument(
        "--repeat", type=int, default=1, help="Run N times and require identical manifests."
    )
    p_bench.add_argument("--out", default=None, help="Write the manifest JSON to this file.")
    p_bench.add_argument("--json", action="store_true", help="Emit the manifest as JSON.")
    p_bench.add_argument(
        "--full", action="store_true", help="With --json, emit stage reports and capabilities too."
    )

    p_fix = sub.add_parser(
        "integration-fixtures",
        help="Write synthetic example peer documents for the integration benchmark.",
    )
    p_fix.add_argument("--out-dir", required=True, help="Directory to write <family>.json into.")
    p_fix.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Deterministic seed.")
    p_fix.add_argument(
        "--contract-version",
        type=int,
        default=LATEST_CONTRACT_VERSION,
        choices=SUPPORTED_READER_VERSIONS,
        help="Contract version to emit.",
    )

    p_ver = sub.add_parser(
        "integration-verify", help="Verify a bench manifest and reproduce it from its seed."
    )
    p_ver.add_argument("manifest", help="Path to a bench manifest JSON file.")
    p_ver.add_argument(
        "--payload-dir", default=None, help="Peer documents the manifest was built from."
    )
    p_ver.add_argument(
        "--no-reproduce", action="store_true", help="Check integrity only; do not re-run."
    )
    p_ver.add_argument("--json", action="store_true", help="Emit JSON output.")

    p_v26 = sub.add_parser(
        "v26-compose",
        help="Run the v2.6 multi-adapter composition pipeline (standalone or integrated).",
    )
    p_v26.add_argument("--mode", default="auto", choices=V26_MODES, help="Execution mode.")
    p_v26.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Deterministic seed.")
    p_v26.add_argument(
        "--now-epoch-s",
        type=float,
        default=None,
        help=(
            "Reference UTC epoch in seconds for freshness checks (defaults to deterministic "
            "synthetic epoch in standalone mode, or live UTC time in integrated/peer mode)."
        ),
    )
    p_v26.add_argument(
        "--payload-dir",
        default=None,
        help="Optional directory of v2.6 peer JSON payloads.",
    )
    p_v26.add_argument("--json", action="store_true", help="Emit JSON output.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        if args.command == "discover":
            peers = tuple(args.peer) if args.peer else DEFAULT_EXPECTED_PEERS
            records = discover_capabilities(expected_peers=peers, manifest_dir=args.manifest_dir)
            if args.json:
                sys.stdout.write(strict_dumps([r.to_dict() for r in records], indent=2) + "\n")
            else:
                for rec in records:
                    sys.stdout.write(
                        f"{rec.project_id}: {rec.status} ({rec.source}) - {rec.reason}\n"
                    )
            return 0

        if args.command == "validate":
            normalized = _validate_file(Path(args.file), args.kind, now_epoch_s=args.now_epoch_s)
            sys.stdout.write(strict_dumps(normalized, indent=2) + "\n")
            return 0

        if args.command == "demo-pipeline":
            output = run_demo_pipeline(manifest_dir=args.manifest_dir)
            if args.json:
                sys.stdout.write(strict_dumps(output, indent=2) + "\n")
            else:
                sys.stdout.write(
                    f"pipeline_status={output['pipeline_status']} "
                    f"grid_decision={output['grid_admission']['decision']} "
                    f"receipts={output['bench_bundle_validation']['receipt_count']} "
                    f"client_state={output['client_verification']['state']}\n"
                )
            return 0 if output["pipeline_status"] == "PASS" else 1

        if args.command == "integration-bench":
            return _integration_bench(args)
        if args.command == "integration-fixtures":
            return _integration_fixtures(args)
        if args.command == "integration-verify":
            return _integration_verify(args)
        if args.command == "v26-compose":
            return _v26_compose(args)

    except (
        OSError,
        ContractValidationError,
        OpsecViolationError,
        StrictJSONError,
        ValueError,
        OverflowError,
        UnicodeError,
    ) as exc:
        sys.stderr.write(f"error: {exc}\n")
        return 2

    return 2


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
