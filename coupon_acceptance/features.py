"""Readable factors for the explanation models and the one-hot design matrix for prediction."""
import numpy as np
import pandas as pd

from .config import DROP_COLS, FREQ, VENUE_COL


def add_readable_features(d: pd.DataFrame) -> pd.DataFrame:
    """Add the eight readable factors (see config.READABLE) plus helper columns."""
    d = d.copy()
    d["visit_band"] = [r[VENUE_COL[r.coupon]] for _, r in d.iterrows()]   # visits to *this* coupon's venue type
    d["visits_this_venue_per_month"] = d.visit_band.map(FREQ)
    d["habit3"] = np.select([d.visits_this_venue_per_month == 0, d.visits_this_venue_per_month < 1.25],
                            ["Never", "Less than monthly"], "At least monthly")
    d["coupon_cheap_food"] = d.coupon.isin(["Carry out & Take away", "Restaurant(<20)"]).astype(int)
    d["expiry_1day"] = (d.expiration == "1d").astype(int)
    d["with_friends_or_partner"] = d.passanger.isin(["Friend(s)", "Partner"]).astype(int)
    d["no_urgent_place"] = (d.destination == "No Urgent Place").astype(int)
    d["sunny"] = (d.weather == "Sunny").astype(int)
    d["midday_10am_2pm"] = d.time.isin(["10AM", "2PM"]).astype(int)
    d["far_25min"] = d.toCoupon_GEQ25min
    return d


def design_matrix(d: pd.DataFrame, raw_columns) -> pd.DataFrame:
    """One-hot encode every original field (108 columns) for the predictive models."""
    cols = [c for c in raw_columns if c not in (*DROP_COLS, "Y", "person_id")]
    return pd.get_dummies(d[cols]).astype(float)
