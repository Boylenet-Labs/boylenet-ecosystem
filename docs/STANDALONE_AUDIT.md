# Standalone Audit

What the test suite in this repository proves on its own, how to reproduce it, and what it does
not prove. No other repository, service, or environment variable is needed.

## Reproduce

From a fresh checkout, with Python 3.11 or newer and the `dev` dependencies from
`pyproject.toml` (`pytest`, `ruff`, `jsonschema`) available:

```bash
PYTHONDONTWRITEBYTECODE=1 pytest -p no:cacheprovider -q
ruff check --no-cache .
sha256sum -c SHA256SUMS.txt
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src python3 -m boylenet_ecosystem demo-pipeline
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src python3 -m boylenet_ecosystem integration-bench --repeat 3
```

## Expected test result

**1055 passed, 0 failed, 0 skipped.**

| Test file | Tests | Scope |
| --- | --- | --- |
| `tests/test_grid_simulation_safety.py` | 79 | Simulation-only policy enforcement, dry-run admission, AST import audit |
| `tests/test_integrated_pipeline_e2e.py` | 9 | Demo pipeline, client verifier, snapshot wire format |
| `tests/test_integration_contract_compat.py` | 336 | Integration contracts: v1 to v2 upgrade, newer to older graceful read, critical extensions, Grid safety fields |
| `tests/test_integration_opsec_and_schema.py` | 499 | Independent OPSEC denylist with positive controls, hostile peer input, bench-manifest schema, manifest tamper matrix |
| `tests/test_integration_pipeline.py` | 87 | Standalone, partial, and integrated runs; hand-computed stage arithmetic; fail-closed peers; determinism |
| `tests/test_schema_compat_current_and_previous.py` | 38 | `v1` and `v0`/legacy adapters, fail-closed rejection, OPSEC scanner |
| `tests/test_standalone_isolation.py` | 7 | Import/CLI with sibling imports blocked, strict JSON, bundled schemas |

The demo pipeline reports `pipeline_status=PASS`, `grid_decision=ADMIT_SIMULATED`, `receipts=6`,
and `client_state=ACTIVE`.

The integration benchmark reports `pipeline_status=PASS mode=standalone seed=20261225`,
`placed=6/6`, `sm75_regimes=SIMT:2,WMMA:2,HYBRID:1`, and `deterministic=true`. See
[INTEGRATION_BENCH.md](INTEGRATION_BENCH.md).

## How the cross-project contracts are checked

All inputs are synthetic and live in this repository.

- **AST import audit**: no module under `src/boylenet_ecosystem/` statically imports `subprocess`,
  `socket`, `http`, `urllib`, `requests`, `os`, `ctypes`, `signal`, `shutil`, or `paramiko`, or
  calls `__import__()` / `import_module()`. Planted violations in a temporary synthetic package
  confirm the audit detects each of them.
- **Snapshot verification**: `public_snapshot.v1` output is checked by the package verifier and by
  a separate verifier in the test that uses only stdlib `json` and `hashlib`. One golden vector
  pins the exact wire bytes.
- **Receipt adapters**: hand-written receipts, in shapes the adapters accept, are passed through
  them and checked to be left unmodified.
- **Integration benchmark**: stage arithmetic is checked against hand-computed values on a small
  synthetic cluster, and the manifest hash chain is recomputed with stdlib `json` and `hashlib`.
  The bundled stdlib JSON Schema validator is compared with `jsonschema` on a mutation corpus.
- **OPSEC denylist**: a denylist written independently of the package scanner (any IPv4 address,
  email, home path, MAC address, internal DNS suffix, key header, token prefix, denied key names,
  generic-host allowlist) is run over every emitted document, result, manifest, and CLI output,
  and over the new source, schema, test, and documentation files. Each rule has a planted
  positive control.

## Not proven here

- **Interoperability with other repositories.** No test imports, reads, or runs code or receipts
  from any other project. A producer or consumer elsewhere can drift from these contracts without
  this suite noticing.
- **Sandboxing.** The AST audit is a static check of this package's source. Capability discovery
  loads installed `boylenet.ecosystem.v1` entry points, which runs that installed peer's code.
- **Hardware behavior.** Power figures in fixtures are synthetic, not measurements.
