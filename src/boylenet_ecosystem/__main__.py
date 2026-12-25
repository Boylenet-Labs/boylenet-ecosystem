"""Module entry point for ``python -m boylenet_ecosystem``."""

from __future__ import annotations

import sys

from boylenet_ecosystem.cli import main

if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
