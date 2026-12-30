"""Allows `python3 -m swm_bench ...` execution without editable install."""

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
