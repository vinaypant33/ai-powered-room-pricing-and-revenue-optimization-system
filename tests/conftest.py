import pytest

from ratewise.engine import Engine
from ratewise.simulate import simulate


@pytest.fixture(scope="session")
def history():
    return simulate(start="2024-01-01", end="2024-12-31", seed=9)


@pytest.fixture(scope="session")
def engine(history):
    return Engine(history=history, holdout_start="2024-10-01", seed=9)
