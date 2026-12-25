# Standalone Sibling-Absent Audit (Staging Repos)

Date: 2026-12-25 (UTC)  
Method: Read-only pytest execution against existing staging repos with:
- `env -i PATH="$PATH" HOME="<empty temp dir>" TMPDIR="<empty temp dir>" BD_PERSIST=/nonexistent PYTHONDONTWRITEBYTECODE=1`
- `PYTHONPATH="<single target repo src/or root>:<user site-packages>"` (user site-packages needed only because `pytest`/`jsonschema` live under user-base in this environment; zero sibling Boylenet repos on `PYTHONPATH`!)
- `-p no:cacheprovider` (zero writes to staging repos!)

## Observed Results

| Staging Repo | Result | Duration | Exit Code | Notes |
| --- | --- | --- | --- | --- |
| `boylenet-atlas` | **47 passed** | 1.24s | 0 | Fully standalone with empty `HOME` and `BD_PERSIST=/nonexistent`. |
| `boylenet-grid` | **84 passed** | 9.99s | 0 | Fully standalone; AST audit confirms zero imports of `subprocess`, `socket`, `http`, `urllib`, `requests`, `os`, `ctypes`, `signal`, `shutil`, `paramiko`. |
| `boylenet-bench` | **75 passed** | 1.35s | 0 | Fully standalone with empty `HOME` and `BD_PERSIST=/nonexistent`. |
| `maturity-drafts/triad` | **21 passed** | 0.21s | 0 | Fully standalone with empty `HOME` and `BD_PERSIST=/nonexistent`. |
| `boylenet-observatory-pub` | **168 passed** | 22.38s | 0 | Fully standalone; `boylenet-ecosystem` `public_snapshot.v1` outputs cross-verify bit-for-bit against its real `verify_snapshot`. |

**Total across 5 staging repos: 395 passed, 0 failed.**

## Environment Caveat (Honest Note)

When `env -i` overrides `HOME` to an empty temp directory *without* keeping user site-packages on `PYTHONPATH`, the `~/.local/bin/pytest` shim fails with `ModuleNotFoundError: No module named '_pytest'` because `pytest` is installed in user site-packages rather than `/usr/lib/python3/dist-packages`. Using a dedicated venv (or preserving `PYTHONUSERBASE` / user site-packages for test runner deps only) resolves the runner lookup while keeping every repo completely isolated from user config, Hub state, and sibling repos.
