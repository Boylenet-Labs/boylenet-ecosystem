"""Command-line interface for ``boylenet-ecosystem``."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from boylenet_ecosystem.adapters import (
    adapt_atlas_manifest,
    adapt_bd_workload_receipt,
    adapt_bench_receipt,
    adapt_fabric_receipt,
    adapt_grid_policy,
    adapt_multipath_receipt,
    adapt_observatory_snapshot,
    adapt_triad_receipt,
    adapt_turing_receipt,
)
from boylenet_ecosystem.contracts import (
    ContractValidationError,
    validate_capability,
    validate_receipt,
)
from boylenet_ecosystem.discovery import DEFAULT_EXPECTED_PEERS, discover_capabilities
from boylenet_ecosystem.opsec import OpsecViolationError
from boylenet_ecosystem.pipeline import run_demo_pipeline
from boylenet_ecosystem.strict_json import StrictJSONError, strict_dumps


def _validate_file(path: Path, kind: str) -> dict[str, Any]:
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
    if kind == "bd":
        return adapt_bd_workload_receipt(raw).to_dict()
    if kind == "observatory":
        return adapt_observatory_snapshot(raw).to_dict()
    raise ContractValidationError(f"unsupported validation kind: {kind!r}")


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
            "bd",
            "observatory",
        ),
        help="Payload contract kind.",
    )

    p_demo = sub.add_parser("demo-pipeline", help="Run the full standalone demo pipeline.")
    p_demo.add_argument(
        "--manifest-dir", default=None, help="Optional directory of capability JSON files."
    )
    p_demo.add_argument("--json", action="store_true", help="Emit JSON output.")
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
            normalized = _validate_file(Path(args.file), args.kind)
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
