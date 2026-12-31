"""Run the execution engine: ``python -m execution_engine`` and ``submit``, ``settle``, ``status``,
``halt``, ``reduce`` or ``liquidate``."""

from execution_engine.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
