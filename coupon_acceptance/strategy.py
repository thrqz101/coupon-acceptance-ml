"""Is machine learning worth it? Common-sense push rules vs random-forest scores at equal volume."""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_predict

from .config import SEED
from .modeling import CV

RULES = {
    "Cheap food coupons only": lambda d: d.coupon_cheap_food.values.astype(bool),
    "Regular customers only": lambda d: d.visits_this_venue_per_month.values >= 2,
    "Cheap coupon OR regular": lambda d: d.coupon_cheap_food.values.astype(bool) | (d.visits_this_venue_per_month.values >= 2),
}


def out_of_fold_scores(X, y, groups) -> np.ndarray:
    """Random-forest acceptance probability for every row, predicted by a model that never saw that person."""
    rf = RandomForestClassifier(300, min_samples_leaf=5, random_state=SEED, n_jobs=-1)
    return cross_val_predict(rf, X, y, cv=CV, groups=groups, method="predict_proba")[:, 1]


def strategy_table(d, X) -> pd.DataFrame:
    """For each rule: share pushed, acceptance and wasted coupons, vs the random forest pushing the same number."""
    y, groups = d.Y.values, d.person_id.values
    score = out_of_fold_scores(X, y, groups)
    rows = []
    for name, rule in RULES.items():
        mask = rule(d)
        top = np.zeros(len(y), bool)
        top[np.argsort(-score)[:mask.sum()]] = True
        rows.append(dict(rule=name, share=mask.mean() * 100, rule_rate=y[mask].mean() * 100, rf_rate=y[top].mean() * 100,
                         rule_waste=int((1 - y[mask]).sum()), rf_waste=int((1 - y[top]).sum())))
    return pd.DataFrame(rows)
