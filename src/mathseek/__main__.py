"""Allow running as `python -m mathseek`."""

from __future__ import annotations

from mathseek.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
