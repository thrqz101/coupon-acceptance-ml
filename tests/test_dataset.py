"""The cleaning steps and respondent recovery behave as documented in the README."""
import numpy as np

from coupon_acceptance.config import FREQ, READABLE
from coupon_acceptance.dataset import load_raw, profile_sizes
from coupon_acceptance.features import design_matrix


def test_raw_shape():
    assert load_raw().shape == (12684, 26)


def test_cleaned_rows_and_acceptance(data):
    _, d = data
    assert len(d) == 12079
    assert not d.drop(columns=["visit_band", "habit3"]).isna().any().any()
    assert round(d.Y.mean(), 3) == 0.569


def test_respondents_recovered(data):
    raw, d = data
    sizes = profile_sizes(load_raw())
    assert len(sizes) == 567                       # profiles in the raw data
    assert (sizes == 22).sum() == 489              # most answered exactly one set of 22 scenarios
    assert d.person_id.nunique() == 534            # respondents left after cleaning
    assert np.median(d.groupby("person_id").size()) == 22


def test_profile_is_constant_within_person(data):
    _, d = data
    assert (d.groupby("person_id")[["age", "income", "CoffeeHouse"]].nunique() == 1).all().all()


def test_readable_features(data):
    _, d = data
    binary = [c for c in READABLE if c != "visits_this_venue_per_month"]
    assert d[binary].isin([0, 1]).all().all()
    assert set(d.visits_this_venue_per_month.unique()) <= set(FREQ.values())


def test_design_matrix(data):
    raw, d = data
    X = design_matrix(d, raw.columns)
    assert X.shape == (12079, 108)
    assert not X.isna().any().any()
