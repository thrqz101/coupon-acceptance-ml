"""
Shared numbers for both figure sets (report_figures.py and slide_figures.py).
Everything is computed once with the same cleaning and person-grouped validation as analysis.py,
then cached in figures/figure_data.pkl so both renderers draw exactly the same numbers.
Run directly to (re)build the cache:  python figure_data.py
"""
import os
import pickle
import warnings
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, GridSearchCV, cross_val_score, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(HERE, "figures", "figure_data.pkl")
SEED, CV = 0, GroupKFold(n_splits=5)

READABLE = ["coupon_cheap_food", "visits_this_venue_per_month", "expiry_1day", "with_friends_or_partner",
            "no_urgent_place", "sunny", "midday_10am_2pm", "far_25min"]
NICE = {"coupon_cheap_food": "Cheap food coupon (takeaway / <$20)", "visits_this_venue_per_month": "Visits this type of venue (per month)",
        "expiry_1day": "Coupon valid 1 day (vs 2 hours)", "with_friends_or_partner": "With friends or partner",
        "no_urgent_place": "No urgent destination", "sunny": "Sunny weather", "midday_10am_2pm": "Pushed at 10AM or 2PM",
        "far_25min": "Venue 25+ min away"}
FREQ = {"never": 0, "less1": 0.5, "1~3": 2, "4~8": 6, "gt8": 10}
VENUE_COL = {"Bar": "Bar", "Coffee House": "CoffeeHouse", "Carry out & Take away": "CarryAway",
             "Restaurant(<20)": "RestaurantLessThan20", "Restaurant(20-50)": "Restaurant20To50"}


def _prepare():
    raw = pd.read_csv(os.path.join(HERE, "data", "in-vehicle-coupon-recommendation.csv"))
    person = ["gender", "age", "maritalStatus", "has_children", "education", "occupation", "income",
              "Bar", "CoffeeHouse", "CarryAway", "RestaurantLessThan20", "Restaurant20To50", "car"]
    raw["person_id"] = raw.fillna("NA").groupby(person).ngroup()
    d = raw.drop(columns=["car", "toCoupon_GEQ5min"]).dropna().copy()
    d["visit_band"] = [r[VENUE_COL[r.coupon]] for _, r in d.iterrows()]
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
    return raw, d


def _leaf_phrase(tree, leaf):
    t = tree.tree_
    def walk(node, conds):
        if node == leaf:
            return conds
        if t.children_left[node] == -1:
            return None
        f, th = READABLE[t.feature[node]], t.threshold[node]
        return walk(t.children_left[node], conds + [(f, "<=", th)]) or walk(t.children_right[node], conds + [(f, ">", th)])
    lo, hi, parts = -1, 99, []
    words = {"coupon_cheap_food": ("cheap food coupon", "other coupon"), "expiry_1day": ("1-day expiry", "2-hour expiry"),
             "with_friends_or_partner": ("with company", "alone / with kids"), "no_urgent_place": ("no rush", "heading somewhere"),
             "sunny": ("sunny", "not sunny"), "midday_10am_2pm": ("10AM/2PM", "other time"), "far_25min": ("25+ min away", "nearby")}
    for f, op, th in walk(0, []):
        if f == "visits_this_venue_per_month":      # codes 0 / 0.5 / 2 / 6 / 10 → cut-points 0.25 and 1.25
            lo, hi = (lo, min(hi, th)) if op == "<=" else (max(lo, th), hi)
        else:
            parts.append(words[f][0 if op == ">" else 1])
    habit = "Never visits" if hi <= 0.25 else ("Visits ≥ monthly" if lo >= 1.25 else "Visits < monthly")
    return habit, parts


def compute():
    raw, d = _prepare()
    y, groups = d.Y.values, d.person_id.values
    R = {"n_rows": len(d), "n_people": d.person_id.nunique(), "overall": y.mean() * 100}
    R["per_person"] = d.groupby("person_id").size().values
    R["coupon"] = d.groupby("coupon").Y.mean().mul(100)
    R["context"] = {c: d.groupby(c).Y.mean().mul(100) for c in
                    ["expiration", "passanger", "destination", "weather", "time", "toCoupon_GEQ25min"]}
    R["habit"] = d.groupby("visit_band").Y.mean().mul(100).reindex(["never", "less1", "1~3", "4~8", "gt8"])
    R["habit_n"] = d.groupby("visit_band").size().reindex(["never", "less1", "1~3", "4~8", "gt8"])

    logreg = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(d[READABLE], y)
    R["coef"] = pd.Series(logreg[-1].coef_[0], index=READABLE)

    tree = DecisionTreeClassifier(max_depth=4, min_samples_leaf=300, random_state=SEED).fit(d[READABLE], y)
    R["tree"] = tree
    leaves = pd.DataFrame({"leaf": tree.apply(d[READABLE]), "y": y}).groupby("leaf").y.agg(["mean", "size"])
    R["situations"] = [dict(leaf=int(l), rate=r["mean"] * 100, n=int(r["size"]),
                            habit=_leaf_phrase(tree, l)[0], parts=_leaf_phrase(tree, l)[1]) for l, r in leaves.iterrows()]
    # first two levels of the tree, recomputed directly from the data (for the simplified slide diagram)
    R["tree_simple"] = {
        "Never": (d[d.habit3 == "Never"], "with_friends_or_partner", ("With company", "Alone / with kids")),
        "Less than monthly": (d[d.habit3 == "Less than monthly"], "coupon_cheap_food", ("Cheap food coupon", "Other coupon")),
        "At least monthly": (d[d.habit3 == "At least monthly"], "expiry_1day", ("Valid 1 day", "Valid 2 hours")),
    }
    R["tree_simple"] = {k: dict(rate=v[0].Y.mean() * 100, n=len(v[0]),
                                yes=(v[2][0], v[0][v[0][v[1]] == 1].Y.mean() * 100, int((v[0][v[1]] == 1).sum())),
                                no=(v[2][1], v[0][v[0][v[1]] == 0].Y.mean() * 100, int((v[0][v[1]] == 0).sum())))
                        for k, v in R["tree_simple"].items()}

    tr, te = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED).split(d, y, groups))
    t2 = DecisionTreeClassifier(max_depth=4, min_samples_leaf=240, random_state=SEED).fit(d[READABLE].iloc[tr], y[tr])
    a = pd.DataFrame({"leaf": t2.apply(d[READABLE].iloc[tr]), "y": y[tr]}).groupby("leaf").y.agg(["mean", "size"])
    b = pd.DataFrame({"leaf": t2.apply(d[READABLE].iloc[te]), "y": y[te]}).groupby("leaf").y.agg(["mean", "size"]).reindex(a.index)
    R["stability"] = dict(train=a["mean"].values * 100, test=b["mean"].values * 100, n_test=b["size"].values,
                          r=np.corrcoef(a["mean"], b["mean"])[0, 1])

    X = pd.get_dummies(d[[c for c in raw.columns if c not in ("car", "toCoupon_GEQ5min", "Y", "person_id")]]).astype(float)
    tr, te = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED).split(X, y, groups))
    models = {
        "Logistic regression": (make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000)), {}),
        "Decision tree": (DecisionTreeClassifier(random_state=SEED), {"max_depth": [4, 6, 8, 10], "min_samples_leaf": [5, 20, 50]}),
        "K-NN": (make_pipeline(StandardScaler(), KNeighborsClassifier()), {"kneighborsclassifier__n_neighbors": [5, 15, 25, 51]}),
        "SVM (RBF)": (make_pipeline(StandardScaler(), SVC()), {"svc__C": [1, 3]}),
        "Random forest": (RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=-1), {"min_samples_leaf": [1, 2, 5]}),
    }
    rows = [("Always 'accept'", max(y.mean(), 1 - y.mean()) * 100, np.nan, "baseline"),
            ("Coupon type only", cross_val_score(DecisionTreeClassifier(max_depth=4, random_state=SEED),
                                                 pd.get_dummies(d[["coupon"]]).astype(float), y, cv=CV, groups=groups).mean() * 100, np.nan, "baseline")]
    for name, (m, grid) in models.items():
        gs = GridSearchCV(m, grid, cv=CV, n_jobs=-1).fit(X.iloc[tr], y[tr], groups=groups[tr])
        rows.append((name, gs.best_score_ * 100, accuracy_score(y[te], gs.predict(X.iloc[te])) * 100, "model"))
    R["models"] = pd.DataFrame(rows, columns=["model", "cv", "test", "kind"])

    Xs = pd.get_dummies(d.drop(columns=["Y", "person_id", "visit_band", "habit3"] + READABLE)).astype(float)
    score = cross_val_predict(RandomForestClassifier(300, min_samples_leaf=5, random_state=0, n_jobs=-1), Xs, y,
                              cv=CV, groups=groups, method="predict_proba")[:, 1]
    visits, cheap = d.visits_this_venue_per_month.values, d.coupon_cheap_food.values.astype(bool)
    out = []
    for name, mask in {"Cheap food coupons only": cheap, "Regular customers only": visits >= 2,
                       "Cheap coupon OR regular": cheap | (visits >= 2)}.items():
        top = np.zeros(len(y), bool); top[np.argsort(-score)[:mask.sum()]] = True
        out.append(dict(rule=name, share=mask.mean() * 100, rule_rate=y[mask].mean() * 100, rf_rate=y[top].mean() * 100,
                        rule_waste=int((1 - y[mask]).sum()), rf_waste=int((1 - y[top]).sum())))
    R["strategy"] = pd.DataFrame(out)
    R["blanket_waste"] = int((1 - y).sum())
    return R


def load():
    if os.path.exists(CACHE):
        with open(CACHE, "rb") as f:
            return pickle.load(f)
    R = compute()
    os.makedirs(os.path.dirname(CACHE), exist_ok=True)
    with open(CACHE, "wb") as f:
        pickle.dump(R, f)
    return R


if __name__ == "__main__":
    if os.path.exists(CACHE):
        os.remove(CACHE)
    R = load()
    print(R["models"].round(1).to_string(index=False))
    print(R["strategy"].round(1).to_string(index=False))
