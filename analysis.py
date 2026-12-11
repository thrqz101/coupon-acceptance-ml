"""
When do people accept a pushed food & drink coupon?
Data: UCI In-Vehicle Coupon Recommendation (https://archive.ics.uci.edu/dataset/603)
Run:  python analysis.py
Needs: pandas, scikit-learn, scipy, statsmodels

IMPORTANT: the 12,079 cleaned rows come from 534 survey respondents who each answered ~22 driving
scenarios. Rows from the same person are not independent, so every train/test split below keeps
each person entirely in training OR in testing (GroupKFold / GroupShuffleSplit). A random split
lets models memorise individual people and overstates accuracy by about 5 points.
"""
import warnings
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import chi2_contingency
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, GridSearchCV, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, recall_score

warnings.filterwarnings("ignore")
SEED = 0
CV = GroupKFold(n_splits=5)          # K-fold cross-validation (Ch5), grouped by respondent

# ---------------------------------------------------------------- 1. Load & clean
raw = pd.read_csv("data/in-vehicle-coupon-recommendation.csv")
PERSON = ["gender", "age", "maritalStatus", "has_children", "education", "occupation", "income",
          "Bar", "CoffeeHouse", "CarryAway", "RestaurantLessThan20", "Restaurant20To50", "car"]
raw["person_id"] = raw.fillna("NA").groupby(PERSON).ngroup()   # no ID column: same profile = same respondent
print(f"Raw rows: {len(raw)} from {raw.person_id.nunique()} respondents")
d = raw.drop(columns=["car",               # 99% missing
                      "toCoupon_GEQ5min"])  # always 1, no information
d = d.dropna()                               # ~5% rows miss a visit-frequency answer
groups = d.person_id.values
print(f"Rows after cleaning: {len(d)} from {len(set(groups))} respondents, overall acceptance {d.Y.mean():.1%}")

# Readable factors used for the explanation models
FREQ = {"never": 0, "less1": 0.5, "1~3": 2, "4~8": 6, "gt8": 10}
VENUE_COL = {"Bar": "Bar", "Coffee House": "CoffeeHouse", "Carry out & Take away": "CarryAway",
             "Restaurant(<20)": "RestaurantLessThan20", "Restaurant(20-50)": "Restaurant20To50"}
d["visits_this_venue_per_month"] = [FREQ[r[VENUE_COL[r.coupon]]] for _, r in d.iterrows()]
d["coupon_cheap_food"] = d.coupon.isin(["Carry out & Take away", "Restaurant(<20)"]).astype(int)
d["expiry_1day"] = (d.expiration == "1d").astype(int)
d["with_friends_or_partner"] = d.passanger.isin(["Friend(s)", "Partner"]).astype(int)
d["no_urgent_place"] = (d.destination == "No Urgent Place").astype(int)
d["sunny"] = (d.weather == "Sunny").astype(int)
d["midday_10am_2pm"] = d.time.isin(["10AM", "2PM"]).astype(int)
d["far_25min"] = d.toCoupon_GEQ25min
READABLE = ["coupon_cheap_food", "visits_this_venue_per_month", "expiry_1day", "with_friends_or_partner",
            "no_urgent_place", "sunny", "midday_10am_2pm", "far_25min"]
y = d.Y.values

# ---------------------------------------------------------------- 2. EDA: one factor at a time
print("\n=== EDA: acceptance rate by single factor (chi-square p-value)")
for col in ["coupon", "expiration", "passanger", "destination", "weather", "time", "toCoupon_GEQ25min"]:
    rates = (d.groupby(col).Y.mean() * 100).round(0).astype(int).to_dict()
    print(f"{col:18s} p={chi2_contingency(pd.crosstab(d[col], d.Y))[1]:.0e}  {rates}")

# ---------------------------------------------------------------- 3. Logistic regression: direction & size
print("\n=== Logistic regression on readable factors")
logreg = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(d[READABLE], y)
sm_fit = sm.Logit(y, sm.add_constant(d[READABLE].astype(float))).fit(
    disp=0, cov_type="cluster", cov_kwds={"groups": groups})       # p-values allow for repeated respondents
table = pd.DataFrame({"std_coef": logreg[-1].coef_[0], "odds_ratio": np.exp(sm_fit.params[READABLE]).values,
                      "p_value": sm_fit.pvalues[READABLE].values}, index=READABLE)
print(table.sort_values("std_coef", key=abs, ascending=False).round(4).to_string())

# ---------------------------------------------------------------- 4. Decision tree: situations
print("\n=== Decision tree: choose depth / min segment size by grouped CV (pre-pruning, Ch3)")
tree_search = GridSearchCV(DecisionTreeClassifier(random_state=SEED),
                           {"max_depth": [3, 4, 5, 6], "min_samples_leaf": [200, 300, 500]},
                           cv=CV).fit(d[READABLE], y, groups=groups)
print("  best:", tree_search.best_params_, f"CV accuracy {tree_search.best_score_:.3f}")
# For a readable report we show the depth-4, >=300-per-segment tree (CV accuracy within ~2 points of the best).
tree = DecisionTreeClassifier(max_depth=4, min_samples_leaf=300, random_state=SEED).fit(d[READABLE], y)
t = tree.tree_
def describe(leaf):
    """Return the chain of conditions that leads to a leaf."""
    def walk(node, conds):
        if node == leaf:
            return conds
        if t.children_left[node] == -1:
            return None
        f, th = READABLE[t.feature[node]], t.threshold[node]
        left = f"{f} <= {th:.1f}" if f == "visits_this_venue_per_month" else f"{f} = 0"
        right = f"{f} > {th:.1f}" if f == "visits_this_venue_per_month" else f"{f} = 1"
        return walk(t.children_left[node], conds + [left]) or walk(t.children_right[node], conds + [right])
    return " AND ".join(walk(0, []))
seg = pd.DataFrame({"leaf": tree.apply(d[READABLE]), "y": y}).groupby("leaf").y.agg(["mean", "size"])
print("  Situations (visits <= 0.2 = never; 0.2–1.2 = less than monthly; > 1.2 = at least monthly):")
for leaf, r in seg.sort_values("mean", ascending=False).iterrows():
    print(f"  {r['mean']:5.0%}  n={int(r['size']):5d}  {describe(leaf)}")

# Do the situations hold for people the tree has never seen?
tr, te = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED).split(d, y, groups))
t2 = DecisionTreeClassifier(max_depth=4, min_samples_leaf=240, random_state=SEED).fit(d[READABLE].iloc[tr], y[tr])
a = pd.DataFrame({"leaf": t2.apply(d[READABLE].iloc[tr]), "y": y[tr]}).groupby("leaf").y.mean()
b = pd.DataFrame({"leaf": t2.apply(d[READABLE].iloc[te]), "y": y[te]}).groupby("leaf").y.mean()
print(f"  Stability: tree built on 80% of respondents; segment acceptance on the other 20% "
      f"correlates {np.corrcoef(a, b.reindex(a.index))[0, 1]:.2f} with the training rates")

# ---------------------------------------------------------------- 5. Do the factors really predict? (all features)
print("\n=== Prediction check with all features (grouped 5-fold CV + held-out 20% of respondents, Ch5)")
X = pd.get_dummies(d.drop(columns=["Y", "person_id"] + READABLE)).astype(float)
tr, te = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED).split(X, y, groups))
X_tr, X_te, y_tr, y_te, g_tr = X.iloc[tr], X.iloc[te], y[tr], y[te], groups[tr]
print(f"  Baseline — always predict 'accept': {max(y.mean(), 1 - y.mean()):.3f}")
coupon_only = pd.get_dummies(d[["coupon"]]).astype(float)
print(f"  Baseline — coupon type only:        "
      f"{cross_val_score(DecisionTreeClassifier(max_depth=4, random_state=SEED), coupon_only, y, cv=CV, groups=groups).mean():.3f}")
models = {
    "Logistic regression": (make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000)), {}),
    "Decision tree": (DecisionTreeClassifier(random_state=SEED), {"max_depth": [4, 6, 8, 10], "min_samples_leaf": [5, 20, 50]}),
    "K-NN": (make_pipeline(StandardScaler(), KNeighborsClassifier()), {"kneighborsclassifier__n_neighbors": [5, 15, 25, 51]}),
    "SVM (RBF kernel)": (make_pipeline(StandardScaler(), SVC()), {"svc__C": [1, 3]}),
    "Random forest": (RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=-1), {"min_samples_leaf": [1, 2, 5]}),
}
for name, (model, grid) in models.items():
    gs = GridSearchCV(model, grid, cv=CV, n_jobs=-1).fit(X_tr, y_tr, groups=g_tr)
    pred = gs.predict(X_te)
    print(f"  {name:20s} CV {gs.best_score_:.3f}  test {accuracy_score(y_te, pred):.3f}  "
          f"recall {recall_score(y_te, pred):.3f}  {gs.best_params_}")
