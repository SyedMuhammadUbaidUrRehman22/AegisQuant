"""Portfolio reads that must be refused before connecting to a database."""

from datetime import datetime

import pytest
from sqlalchemy import create_engine

from portfolio_optimization.persistence import PortfolioRepository


def test_latest_run_rejects_a_cutoff_without_a_time_zone() -> None:
    # Nothing listens on port 1, so connecting first would raise a different error.
    engine = create_engine("postgresql+psycopg://offline:offline@127.0.0.1:1/unused")
    with pytest.raises(ValueError, match="timezone-aware"):
        PortfolioRepository(engine).latest_run("a" * 64, datetime(2026, 12, 4))
