import pandas as pd
import pytest

from starter.config import DATA_PATH


@pytest.fixture(scope="session")
def data():
    return pd.read_csv(DATA_PATH)


@pytest.fixture(scope="session")
def small_data(data):
    # Stratified sample so both classes are present.
    parts = [
        data[data["salary"] == label].sample(150, random_state=0)
        for label in sorted(data["salary"].unique())
    ]
    return pd.concat(parts, ignore_index=True)
