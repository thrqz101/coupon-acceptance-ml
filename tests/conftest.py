import pytest

from coupon_acceptance.dataset import load_clean


@pytest.fixture(scope="session")
def data():
    return load_clean()
