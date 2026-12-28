"""Kill switch reads that must be refused before connecting to a database."""

from datetime import datetime

import pytest
from sqlalchemy import create_engine

from risk_engine.persistence import RiskRepository


def test_kill_switch_reads_reject_a_close_without_a_time_zone() -> None:
    # Nothing listens on port 1, so connecting first would raise a different error.
    engine = create_engine("postgresql+psycopg://offline:offline@127.0.0.1:1/unused")
    with pytest.raises(ValueError, match="timezone-aware"):
        RiskRepository(engine).latest_event("a" * 64, datetime(2026, 12, 4))
    with pytest.raises(ValueError, match="timezone-aware"):
        RiskRepository(engine).open_trips(datetime(2026, 12, 4))
