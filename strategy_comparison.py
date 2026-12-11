import sys, numpy as np, pandas as pd, warnings; warnings.filterwarnings("ignore")
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
raw = pd.read_csv(sys.argv[1])
P = ["gender","age","maritalStatus","has_children","education","occupation","income","Bar","CoffeeHouse","CarryAway","RestaurantLessThan20","Restaurant20To50","car"]
raw["pid"] = raw.fillna("NA").groupby(P).ngroup()
d = raw.drop(columns=["car","toCoupon_GEQ5min"]).dropna().copy()
FREQ = {"never":0,"less1":0.5,"1~3":2,"4~8":6,"gt8":10}
VEN = {"Bar":"Bar","Coffee House":"CoffeeHouse","Carry out & Take away":"CarryAway","Restaurant(<20)":"RestaurantLessThan20","Restaurant(20-50)":"Restaurant20To50"}
visits = np.array([FREQ[r[VEN[r.coupon]]] for _, r in d.iterrows()])
y = d.Y.values; g = d.pid.values; N = len(y); TOT = y.sum()
X = pd.get_dummies(d.drop(columns=["Y","pid"])).astype(float)
cv = GroupKFold(5)
scores = {"Random forest": cross_val_predict(RandomForestClassifier(300, min_samples_leaf=5, random_state=0, n_jobs=-1), X, y, cv=cv, groups=g, method="predict_proba")[:,1],
          "Decision tree": cross_val_predict(DecisionTreeClassifier(max_depth=6, min_samples_leaf=300, random_state=0), X, y, cv=cv, groups=g, method="predict_proba")[:,1],
          "Logistic regression": cross_val_predict(make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000)), X, y, cv=cv, groups=g, method="predict_proba")[:,1]}
rules = {"A. Push to everyone": np.ones(N, bool),
         "B. Only cheap-food coupons (takeaway / <$20 restaurant)": d.coupon.isin(["Carry out & Take away","Restaurant(<20)"]).values,
         "C. Only to people who visit that venue at least monthly": visits >= 2,
         "D. B or C (cheap coupon OR regular customer)": d.coupon.isin(["Carry out & Take away","Restaurant(<20)"]).values | (visits >= 2)}
def show(name, mask):
    print(f"  {name:62s} push {mask.mean()*100:5.1f}% of cases | accepted {y[mask].mean()*100:5.1f}% | captures {y[mask].sum()/TOT*100:5.1f}% of all acceptances | wasted pushes {(~y[mask].astype(bool)).sum()}")
print(f"cases {N}, people {len(set(g))}, acceptances {TOT}")
for name, m in rules.items():
    print(f"\n{name}"); show("rule", m)
    if name.startswith("A"): continue
    k = m.sum()
    for mn, s in scores.items():
        top = np.zeros(N, bool); top[np.argsort(-s)[:k]] = True
        show(f"{mn}, same number of pushes", top)
print("\nSame acceptances as rule D, how many pushes does RF need?")
m = rules["D. B or C (cheap coupon OR regular customer)"]; need = y[m].sum()
o = np.argsort(-scores["Random forest"]); cum = np.cumsum(y[o]); k = int(np.searchsorted(cum, need) + 1)
print(f"  rule D pushes {m.sum()}, RF needs {k} pushes ({(1-k/m.sum())*100:.0f}% fewer) for the same {need} acceptances")
