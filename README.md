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
- **Optional v2.6 capability adapters**: pure-stdlib, zero-sibling-import adapters for `boylenet.turing.kv_codec.v1` (SM75 sub-3-bit `k3v2`/`k2v3`/`k2v2`, `15,095.1 MiB` usable vs `15,360.0 MiB` NVML total VRAM & `2,004.0 MiB` untied FP16 embeddings, bounded 1-bit `uip_eb50`/`uip_cn` scales), `boylenet.fabric.magkv02.v1` (`MAGKV02\0` encodings `4/5/6`, wire FP16 `mu_k` mean-centering, Castagnoli CRC32C receipts), and `boylenet.safety.ups_thermal.v1` (fail-closed read-only safety envelope joining multi-UPS evidence, Grid simulation-only Peukert rebalance plans, and predictive thermal admission with `simulation_only=True`, `live_actuator_writes=0`, `live_clearance_granted=False`), plus the additive `v26-compose` pipeline.

## CLI

```bash
boylenet-ecosystem discover [--manifest-dir DIR] [--peer ID ...] [--json]
boylenet-ecosystem validate <file> [--kind capability|receipt|atlas|grid-policy|bench|fabric|triad|multipath|turing|turing-kv|fabric-magkv02|ups-thermal-safety|bench-byte-iso|bd|observatory]
boylenet-ecosystem demo-pipeline [--manifest-dir DIR] [--json]
boylenet-ecosystem integration-bench [--seed N] [--mode auto|standalone|integrated] [--payload-dir DIR] [--manifest-dir DIR] [--reader-version 1|2] [--repeat N] [--out FILE] [--json] [--full]
boylenet-ecosystem integration-fixtures --out-dir DIR [--seed N] [--contract-version 1|2]
boylenet-ecosystem integration-verify MANIFEST [--payload-dir DIR] [--no-reproduce] [--json]
boylenet-ecosystem v26-compose [--mode auto|standalone|integrated] [--seed N] [--now-epoch-s EPOCH] [--payload-dir DIR] [--json]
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
