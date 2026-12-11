"""
Why we must split by person: the same models evaluated two ways.
  random 5-fold : rows shuffled, the same respondent can sit in training AND testing (leakage)
  grouped 5-fold: GroupKFold by respondent, every person is entirely in training or entirely in testing
For each model the hyper-parameters are chosen by the same CV scheme they are scored with,
so the table also shows which settings each scheme would pick.
Run:  python grouping_check.py   (a few minutes)
"""
import warnings
import pandas as pd
from sklearn.model_selection import GroupKFold, KFold, GridSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from figure_data import _prepare

warnings.filterwarnings("ignore")
raw, d = _prepare()
y, groups = d.Y.values, d.person_id.values
X = pd.get_dummies(d[[c for c in raw.columns if c not in ("car", "toCoupon_GEQ5min", "Y", "person_id")]]).astype(float)

models = {
    "Logistic regression": (make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000)), {}),
    "Decision tree": (DecisionTreeClassifier(random_state=0), {"max_depth": [4, 6, 8, 10, None], "min_samples_leaf": [1, 5, 20, 50]}),
    "K-NN": (make_pipeline(StandardScaler(), KNeighborsClassifier()), {"kneighborsclassifier__n_neighbors": [1, 5, 15, 25, 51]}),
    "Random forest": (RandomForestClassifier(n_estimators=300, random_state=0, n_jobs=-1), {"min_samples_leaf": [1, 2, 5]}),
}
schemes = {"random": (KFold(5, shuffle=True, random_state=0), None), "grouped": (GroupKFold(5), groups)}
rows = []
for name, (m, grid) in models.items():
    r = {"model": name}
    for s, (cv, g) in schemes.items():
        gs = GridSearchCV(m, grid, cv=cv, n_jobs=-1).fit(X, y, groups=g)
        r[f"{s}_cv"] = round(gs.best_score_ * 100, 1)
        r[f"{s}_best"] = ", ".join(f"{k.split('__')[-1]}={v}" for k, v in gs.best_params_.items()) or "-"
    r["inflation"] = round(r["random_cv"] - r["grouped_cv"], 1)
    rows.append(r)
    print(r)
out = pd.DataFrame(rows)
print(out.to_string(index=False))
