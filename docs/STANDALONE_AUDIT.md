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
```

## Expected test result

**133 passed, 0 failed, 0 skipped.**

| Test file | Tests | Scope |
| --- | --- | --- |
| `tests/test_grid_simulation_safety.py` | 79 | Simulation-only policy enforcement, dry-run admission, AST import audit |
| `tests/test_integrated_pipeline_e2e.py` | 9 | Demo pipeline, client verifier, snapshot wire format |
| `tests/test_schema_compat_current_and_previous.py` | 38 | `v1` and `v0`/legacy adapters, fail-closed rejection, OPSEC scanner |
| `tests/test_standalone_isolation.py` | 7 | Import/CLI with sibling imports blocked, strict JSON, bundled schemas |

The demo pipeline reports `pipeline_status=PASS`, `grid_decision=ADMIT_SIMULATED`, `receipts=6`,
and `client_state=ACTIVE`.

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

## Not proven here

- **Interoperability with other repositories.** No test imports, reads, or runs code or receipts
  from any other project. A producer or consumer elsewhere can drift from these contracts without
  this suite noticing.
- **Sandboxing.** The AST audit is a static check of this package's source. Capability discovery
  loads installed `boylenet.ecosystem.v1` entry points, which runs that installed peer's code.
- **Hardware behavior.** Power figures in fixtures are synthetic, not measurements.
