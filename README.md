# boylenet-ecosystem

Pure-stdlib, zero-circular-dependency contract package proving the **One Ecosystem — Independent Projects** architecture across the Boylenet Labs suite.

## Guarantees

- **Zero runtime dependencies**: Pure Python 3.11+ standard library only.
- **Wheel-safe schemas**: Bundled Draft 2020-12 JSON Schemas loaded via `importlib.resources`:
  - `boylenet.ecosystem.capability.v1`
  - `boylenet.ecosystem.receipt.v1`
  - `boylenet.integration.bench_manifest.v1`
- **Strict RFC 8259 JSON**: `strict_json.py` rejects duplicate keys, `NaN`, `Infinity`, `-Infinity`, invalid UTF-8, and excessive nesting, and computes canonical SHA-256 digests compatible with RFC 8785 float normalization.
- **Fail-closed simulation safety**: `execution_mode == "simulation_only"` (mandatory for `boylenet-grid`) rejects any `True` side-effect flag (`network_egress`, `live_hardware_mutation`, `subprocess_execution`), live `systemd_broker` enablement, or `relay_hook.mode == "enforced"`.
- **Canonical power provenance**: Maps silicon counters (`rapl_pkg`, `rapl_psys`, `nvml_board`) to `includes_wall_overhead = False` and wall counters (`wall_ups`, `pdu_outlet`, `redfish_psu`, `external_wall_meter`) to `includes_wall_overhead = True`. Fails closed on mismatches.
- **Current (`v1`) and previous (`v0`/legacy) compatibility**: Adapters accept both current `v1` schemas and previous `v0`/unversioned legacy receipts while explicitly tagging legacy inputs with `legacy_adapted = True`.
- **Optional discovery**: Uses `importlib.metadata.entry_points(group="boylenet.ecosystem.v1")` and optional JSON manifest directories. Missing peers resolve cleanly to `COULD_NOT_LOOK` without crashing or fabricating data.
- **OPSEC hygiene**: Zero hardcoded user paths or RFC 1918 host defaults; fail-closed OPSEC scanning across inputs and emitted outputs.
- **Cross-repo integration benchmark**: a seed-deterministic five-stage pipeline (Atlas capability, Grid simulation-only envelope, Turing SM75 roofline and kernel regime, Triad/Fabric placement and multipath transport, Bench manifest) over versioned `v1`/`v2` contracts. It runs standalone on a built-in synthetic reference and on peer documents when siblings supply them. See [docs/INTEGRATION_BENCH.md](docs/INTEGRATION_BENCH.md).

## CLI

```bash
boylenet-ecosystem discover [--manifest-dir DIR] [--peer ID ...] [--json]
boylenet-ecosystem validate <file> [--kind capability|receipt|atlas|grid-policy|bench|fabric|triad|multipath|turing|bd|observatory]
boylenet-ecosystem demo-pipeline [--manifest-dir DIR] [--json]
boylenet-ecosystem integration-bench [--seed N] [--mode auto|standalone|integrated] [--payload-dir DIR] [--manifest-dir DIR] [--reader-version 1|2] [--repeat N] [--out FILE] [--json] [--full]
boylenet-ecosystem integration-fixtures --out-dir DIR [--seed N] [--contract-version 1|2]
boylenet-ecosystem integration-verify MANIFEST [--payload-dir DIR] [--no-reproduce] [--json]
```

## Testing

Run from a fresh checkout; `pytest` imports the package from `src/`, so no install step is
needed once the dev tools (`pytest`, `ruff`, `jsonschema`) are available.

```bash
pytest -q
ruff check .
```

To install the dev tools and the `boylenet-ecosystem` command into a virtual environment:

```bash
pip install -e ".[dev]"
```

See [docs/STANDALONE_AUDIT.md](docs/STANDALONE_AUDIT.md) for what the suite does and does not prove,
and [docs/INTEGRATION_BENCH.md](docs/INTEGRATION_BENCH.md) for the integration benchmark.
