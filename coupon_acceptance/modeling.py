"""Models and person-grouped validation.

Every split keeps each respondent entirely in training or entirely in testing
(GroupShuffleSplit / GroupKFold). A random split of rows would let models recognise
returning respondents and overstate accuracy (see ``grouping_check``).
"""
import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import GridSearchCV, GroupKFold, GroupShuffleSplit, KFold, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from .config import N_FOLDS, READABLE, SEED, TEST_SIZE

CV = GroupKFold(n_splits=N_FOLDS)


def grouped_holdout(X, y, groups):
    """Indices ``(train, test)`` with TEST_SIZE of respondents held out."""
    return next(GroupShuffleSplit(n_splits=1, test_size=TEST_SIZE, random_state=SEED).split(X, y, groups))


def model_grids():
    """The five course models and the hyper-parameter grids searched by grouped CV."""
    return {
        "Logistic regression": (make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000)), {}),
        "Decision tree": (DecisionTreeClassifier(random_state=SEED), {"max_depth": [4, 6, 8, 10], "min_samples_leaf": [5, 20, 50]}),
        "K-NN": (make_pipeline(StandardScaler(), KNeighborsClassifier()), {"kneighborsclassifier__n_neighbors": [5, 15, 25, 51]}),
        "SVM (RBF)": (make_pipeline(StandardScaler(), SVC()), {"svc__C": [1, 3]}),
        "Random forest": (RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=-1), {"min_samples_leaf": [1, 2, 5]}),
    }


def _params(p):
    return ", ".join(f"{k.split('__')[-1]}={v}" for k, v in p.items()) or "-"


def compare_models(d, X, y, groups) -> pd.DataFrame:
    """Baselines and five models: grouped-CV accuracy (mean, SD) on training respondents and held-out test accuracy."""
    tr, te = grouped_holdout(X, y, groups)
    coupon = pd.get_dummies(d[["coupon"]]).astype(float)
    base_tree = DecisionTreeClassifier(max_depth=4, random_state=SEED)
    rows = [
        dict(model="Always 'accept'", cv=max(y.mean(), 1 - y.mean()) * 100, cv_sd=np.nan,
             test=(y[te] == 1).mean() * 100, params="-", kind="baseline"),
        dict(model="Coupon type only", cv=cross_val_score(base_tree, coupon, y, cv=CV, groups=groups).mean() * 100, cv_sd=np.nan,
             test=accuracy_score(y[te], base_tree.fit(coupon.iloc[tr], y[tr]).predict(coupon.iloc[te])) * 100,
             params="max_depth=4", kind="baseline"),
    ]
    for name, (model, grid) in model_grids().items():
        gs = GridSearchCV(model, grid, cv=CV, n_jobs=-1).fit(X.iloc[tr], y[tr], groups=groups[tr])
        rows.append(dict(model=name, cv=gs.best_score_ * 100, cv_sd=gs.cv_results_["std_test_score"][gs.best_index_] * 100,
                         test=accuracy_score(y[te], gs.predict(X.iloc[te])) * 100, params=_params(gs.best_params_), kind="model"))
    return pd.DataFrame(rows)


def grouping_check(X, y, groups, models=("Logistic regression", "Decision tree", "K-NN", "Random forest")) -> pd.DataFrame:
    """Same models scored with a random 5-fold split vs a person-grouped 5-fold split (all rows)."""
    grids = model_grids()
    grids["Decision tree"] = (grids["Decision tree"][0], {"max_depth": [4, 6, 8, 10, None], "min_samples_leaf": [1, 5, 20, 50]})
    grids["K-NN"] = (grids["K-NN"][0], {"kneighborsclassifier__n_neighbors": [1, 5, 15, 25, 51]})
    schemes = {"random": (KFold(N_FOLDS, shuffle=True, random_state=SEED), None), "grouped": (CV, groups)}
    rows = []
    for name in models:
        model, grid = grids[name]
        r = {"model": name}
        for s, (cv, g) in schemes.items():
            gs = GridSearchCV(model, grid, cv=cv, n_jobs=-1).fit(X, y, groups=g)
            r[f"{s}_cv"], r[f"{s}_best"] = gs.best_score_ * 100, _params(gs.best_params_)
        r["inflation"] = r["random_cv"] - r["grouped_cv"]
        rows.append(r)
    return pd.DataFrame(rows)


def logistic_effects(d) -> pd.DataFrame:
    """Standardised coefficients, plus odds ratios and p-values clustered by respondent."""
    y, groups = d.Y.values, d.person_id.values
    std = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(d[READABLE], y)
    fit = sm.Logit(y, sm.add_constant(d[READABLE].astype(float))).fit(disp=0, cov_type="cluster", cov_kwds={"groups": groups})
    return pd.DataFrame({"std_coef": std[-1].coef_[0], "odds_ratio": np.exp(fit.params[READABLE]).values,
                         "p_value": fit.pvalues[READABLE].values}, index=READABLE)


def tree_grid(d) -> pd.DataFrame:
    """Pre-pruning: grouped CV accuracy for each (max_depth, min_samples_leaf) of the readable tree."""
    gs = GridSearchCV(DecisionTreeClassifier(random_state=SEED), {"max_depth": [3, 4, 5, 6], "min_samples_leaf": [200, 300, 500]},
                      cv=CV).fit(d[READABLE], d.Y.values, groups=d.person_id.values)
    return pd.DataFrame(gs.cv_results_["params"]).assign(cv=gs.cv_results_["mean_test_score"] * 100).sort_values("cv", ascending=False)


def situation_tree(d, min_samples_leaf=300):
    """The readable depth-4 tree whose leaves are the 'situations'."""
    return DecisionTreeClassifier(max_depth=4, min_samples_leaf=min_samples_leaf, random_state=SEED).fit(d[READABLE], d.Y.values)


_WORDS = {"coupon_cheap_food": ("cheap food coupon", "other coupon"), "expiry_1day": ("1-day expiry", "2-hour expiry"),
          "with_friends_or_partner": ("with company", "alone / with kids"), "no_urgent_place": ("no rush", "heading somewhere"),
          "sunny": ("sunny", "not sunny"), "midday_10am_2pm": ("10AM/2PM", "other time"), "far_25min": ("25+ min away", "nearby")}


def leaf_phrase(tree, leaf):
    """Translate the path to a leaf into ``(habit, [conditions])``. Visit codes 0/0.5/2/6/10 split at 0.25 and 1.25."""
    t = tree.tree_

    def walk(node, conds):
        if node == leaf:
            return conds
        if t.children_left[node] == -1:
            return None
        f, th = READABLE[t.feature[node]], t.threshold[node]
        return walk(t.children_left[node], conds + [(f, "<=", th)]) or walk(t.children_right[node], conds + [(f, ">", th)])

    lo, hi, parts = -1, 99, []
    for f, op, th in walk(0, []):
        if f == "visits_this_venue_per_month":
            lo, hi = (lo, min(hi, th)) if op == "<=" else (max(lo, th), hi)
        else:
            parts.append(_WORDS[f][0 if op == ">" else 1])
    habit = "Never visits" if hi <= 0.25 else ("Visits ≥ monthly" if lo >= 1.25 else "Visits < monthly")
    return habit, parts


def situations(tree, d) -> list:
    """One dict per leaf: acceptance rate, size and a plain-language description."""
    leaves = pd.DataFrame({"leaf": tree.apply(d[READABLE]), "y": d.Y.values}).groupby("leaf").y.agg(["mean", "size"])
    out = []
    for leaf, r in leaves.iterrows():
        habit, parts = leaf_phrase(tree, leaf)
        out.append(dict(leaf=int(leaf), rate=r["mean"] * 100, n=int(r["size"]), habit=habit, parts=parts))
    return out


def stability(d) -> dict:
    """Build the tree on 80% of respondents; compare leaf acceptance on the unseen 20%."""
    y, groups = d.Y.values, d.person_id.values
    tr, te = grouped_holdout(d, y, groups)
    t2 = DecisionTreeClassifier(max_depth=4, min_samples_leaf=240, random_state=SEED).fit(d[READABLE].iloc[tr], y[tr])
    a = pd.DataFrame({"leaf": t2.apply(d[READABLE].iloc[tr]), "y": y[tr]}).groupby("leaf").y.agg(["mean", "size"])
    b = pd.DataFrame({"leaf": t2.apply(d[READABLE].iloc[te]), "y": y[te]}).groupby("leaf").y.agg(["mean", "size"]).reindex(a.index)
    return dict(train=a["mean"].values * 100, test=b["mean"].values * 100, n_test=b["size"].values,
                r=np.corrcoef(a["mean"], b["mean"])[0, 1])


def tree_simple(d) -> dict:
    """First two levels of the tree, recomputed from the data, for the simplified slide diagram."""
    spec = {"Never": ("with_friends_or_partner", ("With company", "Alone / with kids")),
            "Less than monthly": ("coupon_cheap_food", ("Cheap food coupon", "Other coupon")),
            "At least monthly": ("expiry_1day", ("Valid 1 day", "Valid 2 hours"))}
    out = {}
    for k, (col, (yes, no)) in spec.items():
        g = d[d.habit3 == k]
        out[k] = dict(rate=g.Y.mean() * 100, n=len(g),
                      yes=(yes, g[g[col] == 1].Y.mean() * 100, int((g[col] == 1).sum())),
                      no=(no, g[g[col] == 0].Y.mean() * 100, int((g[col] == 0).sum())))
    return out
