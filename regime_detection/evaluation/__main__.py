"""Run the Stage 3 evaluation report with ``python -m regime_detection.evaluation``."""

# Import inside the guard: with ``--workers`` each worker process re-imports this module, and
# the report's database stack is not needed there.
if __name__ == "__main__":
    from regime_detection.evaluation.report import main

    raise SystemExit(main())
