"""No respondent may appear on both sides of any split."""
from coupon_acceptance.modeling import CV, grouped_holdout


def test_holdout_keeps_people_apart(data):
    _, d = data
    g = d.person_id.values
    tr, te = grouped_holdout(d, d.Y.values, g)
    assert set(g[tr]).isdisjoint(g[te])
    assert len(set(g[te])) == 107 and len(set(g[tr])) == 427


def test_cv_folds_keep_people_apart(data):
    _, d = data
    g = d.person_id.values
    for tr, va in CV.split(d, d.Y.values, g):
        assert set(g[tr]).isdisjoint(g[va])
