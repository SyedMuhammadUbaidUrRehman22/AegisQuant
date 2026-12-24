"""Render the Stage 4 migration offline without claiming online PostgreSQL execution."""

from io import StringIO

import pytest
from alembic import command
from alembic.config import Config


def test_offline_forecast_migration_upgrade_and_downgrade(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(
        "AEGISQUANT_DATABASE_URL", "postgresql+psycopg://offline:offline@localhost/unused"
    )
    output = StringIO()
    configuration = Config("alembic.ini", output_buffer=output)
    command.upgrade(configuration, "20261126_05:20261224_06", sql=True)
    ddl = output.getvalue()
    assert "CREATE TABLE forecast_models" in ddl
    assert "CREATE TABLE forecasts" in ddl
    assert "CONSTRAINT ck_forecast_models_training_window CHECK" in ddl
    assert "CONSTRAINT ck_forecast_models_promotion_requires_metrics CHECK" in ddl
    assert "CONSTRAINT ck_forecasts_forecast_finite CHECK" in ddl
    assert "CONSTRAINT fk_forecasts_model_key_forecast_models FOREIGN KEY" in ddl
    assert "CONSTRAINT pk_forecasts PRIMARY KEY (model_key, instrument_id, bar_end_at)" in ddl
    output.seek(0)
    output.truncate()
    command.downgrade(configuration, "20261224_06:20261126_05", sql=True)
    downgrade = output.getvalue()
    assert downgrade.index("DROP TABLE forecasts") < downgrade.index("DROP TABLE forecast_models")
