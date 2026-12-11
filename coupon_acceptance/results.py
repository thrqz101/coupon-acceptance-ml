"""Compute every number used in the figures once and cache it, so report and slide figures always agree.

Run:  python -m coupon_acceptance.results     (rebuilds data/processed/results.pkl, a few minutes)
"""
import pickle
import warnings

from .config import RESULTS_CACHE
from .dataset import load_clean
from .features import design_matrix
from . import modeling, strategy

warnings.filterwarnings("ignore")


def compute() -> dict:
    raw, d = load_clean()
    y, groups = d.Y.values, d.person_id.values
    X = design_matrix(d, raw.columns)
    R = {"n_rows": len(d), "n_people": d.person_id.nunique(), "overall": y.mean() * 100,
         "per_person": d.groupby("person_id").size().values,
         "coupon": d.groupby("coupon").Y.mean().mul(100),
         "context": {c: d.groupby(c).Y.mean().mul(100) for c in
                     ["expiration", "passanger", "destination", "weather", "time", "toCoupon_GEQ25min"]},
         "habit": d.groupby("visit_band").Y.mean().mul(100).reindex(["never", "less1", "1~3", "4~8", "gt8"]),
         "habit_n": d.groupby("visit_band").size().reindex(["never", "less1", "1~3", "4~8", "gt8"])}
    R["coef"] = modeling.logistic_effects(d)["std_coef"]
    R["tree"] = modeling.situation_tree(d)
    R["situations"] = modeling.situations(R["tree"], d)
    R["tree_simple"] = modeling.tree_simple(d)
    R["stability"] = modeling.stability(d)
    R["models"] = modeling.compare_models(d, X, y, groups)
    R["strategy"] = strategy.strategy_table(d, X)
    R["blanket_waste"] = int((1 - y).sum())
    return R


def load(rebuild=False) -> dict:
    if RESULTS_CACHE.exists() and not rebuild:
        with open(RESULTS_CACHE, "rb") as f:
            return pickle.load(f)
    R = compute()
    RESULTS_CACHE.parent.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_CACHE, "wb") as f:
        pickle.dump(R, f)
    return R


if __name__ == "__main__":
    R = load(rebuild=True)
    print(R["models"].round(1).to_string(index=False))
    print(R["strategy"].round(1).to_string(index=False))
