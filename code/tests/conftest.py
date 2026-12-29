"""Shared by all tests."""
import importlib.util
import sys
from pathlib import Path

import pytest

from src.dataloader.normalize import normalize
from src.dataloader.seed4 import load_seed4

CSMM_DATA = Path(__file__).resolve().parents[1] / "baselines" / "CSMM" / "seed4_data.py"


@pytest.fixture(scope="session")
def data():
    return load_seed4()


@pytest.fixture(scope="session")
def normalized(data):
    return normalize(data)


@pytest.fixture(scope="session")
def csmm():
    """The data module of the CSMM baseline, to check that both sides read the same data."""
    spec = importlib.util.spec_from_file_location("csmm_data", CSMM_DATA)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses look the module up by name
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="session")
def csmm_data(csmm):
    return csmm.Seed4()
