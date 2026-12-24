from __future__ import annotations

import subprocess
import sys
from dataclasses import fields, replace

import pytest

from representation_learning.training.config import LSTMConfig


def test_config_hash_is_stable_and_covers_every_field() -> None:
    base = LSTMConfig()
    # Pinned: a change here silently orphans every stored checkpoint and run.
    assert base.config_hash == "7fbdd6e4ef19666c8c97362c0f4a33d7ffb3939f89038179e633e9c1f33a1041"
    assert LSTMConfig(gradient_clip_norm=1).config_hash == base.config_hash
    changed = {
        replace(base, **{field.name: getattr(base, field.name) + step}).config_hash
        for field in fields(LSTMConfig)
        for step in (1 if isinstance(getattr(base, field.name), int) else 0.25,)
    }
    assert len(changed | {base.config_hash}) == len(fields(LSTMConfig)) + 1


@pytest.mark.parametrize(
    "override",
    [
        {"hidden_size": 0},
        {"num_layers": True},
        {"batch_size": 2.0},
        {"max_epochs": 0},
        {"patience": 0},
        {"dropout": 1.0},
        {"dropout": -0.1},
        {"learning_rate": 0.0},
        {"learning_rate": float("nan")},
        {"weight_decay": -1.0},
        {"gradient_clip_norm": float("inf")},
        {"seed": -1},
    ],
)
def test_config_rejects_invalid_values(override: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        LSTMConfig(**override)  # type: ignore[arg-type]


def test_package_and_config_import_without_torch() -> None:
    code = (
        "import sys; sys.modules['torch'] = None\n"
        "import representation_learning.contracts, representation_learning.models\n"
        "import representation_learning.training\n"
        "from representation_learning.training.config import LSTMConfig\n"
        "print(LSTMConfig().config_hash)"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == LSTMConfig().config_hash


@pytest.mark.parametrize("num_layers", [1, 2])
def test_embedding_is_the_last_layer_final_hidden_state(num_layers: int) -> None:
    torch = pytest.importorskip("torch")
    from representation_learning.models.lstm import LSTMRegressor

    model = LSTMRegressor(n_features=3, hidden_size=4, num_layers=num_layers, dropout=0.5).eval()
    windows = torch.randn(5, 6, 3)
    outputs, _ = model.lstm(windows)

    assert torch.allclose(model.embed(windows), outputs[:, -1])
    assert model(windows, torch.zeros(5)).shape == (5,)


def test_zero_head_forecasts_zero_residual() -> None:
    torch = pytest.importorskip("torch")
    from representation_learning.models.lstm import LSTMRegressor

    model = LSTMRegressor(n_features=2, hidden_size=3, num_layers=1, dropout=0.0)
    torch.nn.init.zeros_(model.head.weight)
    torch.nn.init.zeros_(model.head.bias)

    assert torch.equal(model(torch.randn(4, 5, 2), torch.randn(4)), torch.zeros(4))
