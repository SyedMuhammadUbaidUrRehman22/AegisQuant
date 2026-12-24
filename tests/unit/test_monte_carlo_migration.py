"""Render the Stage 5 migration offline without claiming online PostgreSQL execution."""

from io import StringIO

import pytest
from alembic import command
from alembic.config import Config


def test_offline_scenario_migration_upgrade_and_downgrade(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(
        "AEGISQUANT_DATABASE_URL", "postgresql+psycopg://offline:offline@localhost/unused"
    )
    output = StringIO()
    configuration = Config("alembic.ini", output_buffer=output)
    command.upgrade(configuration, "20261224_06:20261224_07", sql=True)
    ddl = output.getvalue()
    assert "CREATE TABLE scenario_runs" in ddl
    assert "CREATE TABLE scenario_summaries" in ddl
    assert "CONSTRAINT ck_scenario_runs_fallback_regime_free CHECK" in ddl
    assert "CONSTRAINT ck_scenario_summaries_quantile_values_range CHECK" in ddl
    assert "CONSTRAINT fk_scenario_summaries_scenario_key_scenario_runs FOREIGN KEY" in ddl
    assert (
        "CONSTRAINT pk_scenario_summaries PRIMARY KEY "
        "(scenario_key, instrument_id, horizon_sessions)"
    ) in ddl
    output.seek(0)
    output.truncate()
    command.downgrade(configuration, "20261224_07:20261224_06", sql=True)
    downgrade = output.getvalue()
    assert downgrade.index("DROP TABLE scenario_summaries") < downgrade.index(
        "DROP TABLE scenario_runs"
    )
