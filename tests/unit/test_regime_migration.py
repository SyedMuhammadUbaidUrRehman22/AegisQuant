"""Render the Stage 3 migration offline without claiming online PostgreSQL execution."""

from io import StringIO

import pytest
from alembic import command
from alembic.config import Config


def test_offline_regime_history_migration_upgrade_and_downgrade(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(
        "AEGISQUANT_DATABASE_URL", "postgresql+psycopg://offline:offline@localhost/unused"
    )
    output = StringIO()
    configuration = Config("alembic.ini", output_buffer=output)
    command.upgrade(configuration, "20260905_04:20261126_05", sql=True)
    ddl = output.getvalue()
    assert "CREATE TABLE regime_models" in ddl
    assert "CREATE TABLE regime_history" in ddl
    assert "CONSTRAINT ck_regime_history_probability_unit_interval CHECK" in ddl
    assert "CONSTRAINT ck_regime_models_training_window CHECK" in ddl
    assert "CONSTRAINT fk_regime_history_model_key_regime_models FOREIGN KEY" in ddl
    assert "CONSTRAINT pk_regime_history PRIMARY KEY (model_key, probability_kind" in ddl
    output.seek(0)
    output.truncate()
    command.downgrade(configuration, "20261126_05:20260905_04", sql=True)
    downgrade = output.getvalue()
    assert downgrade.index("DROP TABLE regime_history") < downgrade.index(
        "DROP TABLE regime_models"
    )
