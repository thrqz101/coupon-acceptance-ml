"""
REPORT figure set — academic style for the written report.
Run:  python -m coupon_acceptance.plots.report   → reports/figures/report/*.png + captions.md
Style: serif type, sizes for an A4 text column, greys plus one dark blue, light grid,
no titles inside the images (the caption goes under the figure in the report).
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.tree import plot_tree
from coupon_acceptance.config import NICE, READABLE, REPORT_FIGURES
from coupon_acceptance.results import load

R = load()
OUT = str(REPORT_FIGURES)
os.makedirs(OUT, exist_ok=True)

BLUE, MID, LIGHT, INK = "#1f4e79", "#7f7f7f", "#c8c8c8", "#000000"
W = 6.3                                                    # inches: A4 text width
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"], "font.size": 9.5,
    "axes.labelsize": 9.5, "xtick.labelsize": 9, "ytick.labelsize": 9, "legend.fontsize": 8.5,
    "axes.edgecolor": INK, "axes.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.5, "axes.axisbelow": True,
    "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.facecolor": "white", "legend.frameon": False,
})
CAPTIONS = []
def save(fig, name, caption):
    fig.savefig(os.path.join(OUT, name)); plt.close(fig)
    CAPTIONS.append(f"**{name}** — {caption}"); print("saved", name)
def hbar_labels(ax, bars, vals, fmt="{:.1f}"):
    for b, v in zip(bars, vals):
        ax.text(b.get_width() + 0.8, b.get_y() + b.get_height() / 2, fmt.format(v), va="center", fontsize=8.5, bbox=dict(fc="white", ec="none", pad=0.4))

# R1 respondents
per = np.clip(R["per_person"], None, 50)
fig, ax = plt.subplots(figsize=(W, 2.4))
ax.hist(per, bins=range(0, 54, 2), color=BLUE, edgecolor="white", linewidth=0.5)
ax.set_xlim(0, 52); ax.set_xlabel("Scenarios answered per respondent (values above 50 shown at 50)"); ax.set_ylabel("Number of respondents")
ax.grid(axis="x", visible=False)
save(fig, "fig1_respondents.png",
     f"Figure 1. Distribution of scenarios answered per respondent. The {R['n_rows']:,} cleaned observations come from "
     f"{R['n_people']} respondents (median {np.median(R['per_person']):.0f} scenarios each), so observations are not independent "
     "and all validation is grouped by respondent.")

# R2 coupon type
names = {"Bar": "Bar", "Restaurant(20-50)": "Restaurant ($20–50)", "Coffee House": "Coffee house",
         "Restaurant(<20)": "Restaurant (<$20)", "Carry out & Take away": "Carry-out & takeaway"}
c = R["coupon"].sort_values()
fig, ax = plt.subplots(figsize=(W, 2.2))
bars = ax.barh([names[i] for i in c.index], c.values, color=[BLUE if v > R["overall"] else LIGHT for v in c.values], height=0.6)
hbar_labels(ax, bars, c.values)
ax.axvline(R["overall"], color=MID, lw=0.8, ls="--"); ax.set_ylim(-0.5, 5.1); ax.text(R["overall"] + 0.6, 4.55, f"Overall {R['overall']:.1f}%", fontsize=8, color=MID)
ax.set_xlim(0, 90); ax.set_xlabel("Acceptance rate (%)"); ax.grid(axis="y", visible=False)
save(fig, "fig2_coupon_type.png",
     "Figure 2. Acceptance rate by coupon type. The dashed line marks the overall acceptance rate.")

# R3 context factors
panels = [("expiration", "(a) Coupon expiry", {"2h": "2 hours", "1d": "1 day"}),
          ("passanger", "(b) Companion", {"Alone": "Alone", "Kid(s)": "Kids", "Partner": "Partner", "Friend(s)": "Friends"}),
          ("destination", "(c) Destination", {"Work": "Work", "Home": "Home", "No Urgent Place": "No urgent place"}),
          ("weather", "(d) Weather", {"Rainy": "Rainy", "Snowy": "Snowy", "Sunny": "Sunny"}),
          ("time", "(e) Time of push", {"7AM": "7AM", "10AM": "10AM", "2PM": "2PM", "6PM": "6PM", "10PM": "10PM"}),
          ("toCoupon_GEQ25min", "(f) Distance to venue", {1: "25+ min", 0: "< 25 min"})]
fig, axes = plt.subplots(2, 3, figsize=(W, 3.8))
for ax, (col, title, lab) in zip(axes.flat, panels):
    r = R["context"][col].reindex(list(lab))
    bars = ax.barh([lab[k] for k in r.index], r.values, color=BLUE, height=0.6)
    hbar_labels(ax, bars, r.values, "{:.0f}")
    ax.axvline(R["overall"], color=MID, lw=0.7, ls="--")
    ax.set_xlim(0, 85); ax.set_xticks([0, 40, 80]); ax.set_title(title, fontsize=9, loc="left")
    ax.grid(axis="y", visible=False)
fig.supxlabel("Acceptance rate (%)", fontsize=9.5); fig.tight_layout(h_pad=1.0)
save(fig, "fig3_context.png",
     "Figure 3. Acceptance rate by situational factor: (a) coupon expiry, (b) companion, (c) destination, (d) weather, "
     "(e) time of push and (f) distance to the venue. Dashed lines mark the overall acceptance rate. The raw "
     "difference by time of push disappears once the other factors are held constant (Figure 5).")

# R4 habit
labels = ["Never", "Less than once", "1–3 times", "4–8 times", "More than 8 times"]
h, n = R["habit"].values, R["habit_n"].values
fig, ax = plt.subplots(figsize=(W, 2.2))
bars = ax.barh(labels[::-1], h[::-1], color=[LIGHT if l == "Never" else BLUE for l in labels[::-1]], height=0.6)
for b, v, k in zip(bars, h[::-1], n[::-1]):
    ax.text(b.get_width() + 0.8, b.get_y() + b.get_height() / 2, f"{v:.1f}  (n = {k:,})", va="center", fontsize=8.5, bbox=dict(fc="white", ec="none", pad=0.4))
ax.axvline(R["overall"], color=MID, lw=0.8, ls="--"); ax.set_xlim(0, 95)
ax.set_xlabel("Acceptance rate (%)"); ax.set_ylabel("Monthly visits to the\ncoupon's venue type"); ax.grid(axis="y", visible=False)
save(fig, "fig4_habit.png",
     "Figure 4. Acceptance rate by how often the respondent visits the type of venue the coupon is for.")

# R5 logistic coefficients (coefficient plot)
coef = R["coef"].sort_values()
fig, ax = plt.subplots(figsize=(W, 2.6))
yy = np.arange(len(coef))
ax.hlines(yy, 0, coef.values, color=LIGHT, lw=2)
ax.plot(coef.values, yy, "o", color=BLUE, ms=6)
for i, v in enumerate(coef.values):
    ax.text(v + (0.015 if v >= 0 else -0.015), i, f"{v:+.2f}", va="center", ha="left" if v >= 0 else "right", fontsize=8.5)
ax.axvline(0, color=INK, lw=0.6); ax.set_yticks(yy); ax.set_yticklabels([NICE[i] for i in coef.index])
ax.set_xlim(-0.2, 0.55); ax.set_xlabel("Standardised coefficient"); ax.grid(axis="y", visible=False)
save(fig, "fig5_logistic_coefficients.png",
     "Figure 5. Standardised logistic regression coefficients for the eight interpretable factors. "
     "Positive values increase the probability of accepting the coupon, holding the other factors constant.")

# R6 decision tree diagram
fig, ax = plt.subplots(figsize=(13, 6))
plot_tree(R["tree"], feature_names=[NICE[f] for f in READABLE], class_names=["Reject", "Accept"], filled=True,
          impurity=False, proportion=True, rounded=True, fontsize=7, precision=2, ax=ax)
save(fig, "fig6_decision_tree.png",
     "Figure 6. Decision tree (maximum depth 4, at least 300 observations per leaf). Each node shows the share of all "
     "observations and the [reject, accept] proportions. Visit frequency is coded never = 0, less than monthly = 0.5, "
     "1–3 = 2, 4–8 = 6, more than 8 = 10.")

# R7 the 12 situations
S = sorted(R["situations"], key=lambda s: s["rate"])
fig, ax = plt.subplots(figsize=(W, 3.9))
lab = [f"{s['habit']}; " + "; ".join(s["parts"]) for s in S]
bars = ax.barh(lab, [s["rate"] for s in S], color=[BLUE if s["rate"] > R["overall"] else LIGHT for s in S], height=0.65)
for b, s in zip(bars, S):
    ax.text(b.get_width() + 0.8, b.get_y() + b.get_height() / 2, f"{s['rate']:.1f}  (n = {s['n']:,})", va="center", fontsize=8, bbox=dict(fc="white", ec="none", pad=0.4))
ax.axvline(R["overall"], color=MID, lw=0.8, ls="--"); ax.set_xlim(0, 100)
ax.set_xlabel("Acceptance rate (%)"); ax.tick_params(axis="y", labelsize=8); ax.grid(axis="y", visible=False)
save(fig, "fig7_situations.png",
     "Figure 7. Acceptance rate in each of the 12 leaves (situations) of the decision tree in Figure 6, with the number of "
     "observations. Dark bars are above the overall acceptance rate.")

# R8 stability
st = R["stability"]
fig, ax = plt.subplots(figsize=(3.4, 3.2))
ax.plot([0, 100], [0, 100], color=MID, lw=0.7, ls="--")
ax.scatter(st["train"], st["test"], s=np.array(st["n_test"]) / 2.5, facecolor="none", edgecolor=BLUE, lw=1)
ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.set_aspect("equal")
ax.set_xlabel("Leaf acceptance, training respondents (%)"); ax.set_ylabel("Same leaf, held-out respondents (%)")
ax.text(5, 92, f"r = {st['r']:.2f}", fontsize=9)
save(fig, "fig8_stability.png",
     "Figure 8. Stability of the tree's situations. A tree grown on 80% of respondents is applied to the remaining 20%; "
     "each circle is a leaf (area proportional to held-out observations). Points near the diagonal mean the situation "
     "has a similar acceptance rate for unseen respondents.")

# R9 model comparison
M = R["models"]
fig, ax = plt.subplots(figsize=(W, 2.8))
yy = np.arange(len(M))[::-1]
ax.barh(yy + 0.19, M.cv, height=0.36, color=[LIGHT if k == "baseline" else BLUE for k in M.kind], label="Grouped 5-fold CV")
ax.barh(yy - 0.19, M.test.fillna(0), height=0.36, color="#9db7cf", label="Held-out 20% of respondents")
for i, (cv, te) in enumerate(zip(M.cv, M.test)):
    ax.text(cv + 0.3, yy[i] + 0.19, f"{cv:.1f}", va="center", fontsize=8)
    if not np.isnan(te): ax.text(te + 0.3, yy[i] - 0.19, f"{te:.1f}", va="center", fontsize=8)
ax.set_yticks(yy); ax.set_yticklabels(M.model); ax.set_xlim(50, 76); ax.set_xlabel("Accuracy (%)")
ax.legend(loc="upper right"); ax.grid(axis="y", visible=False)
save(fig, "fig9_model_comparison.png",
     "Figure 9. Classification accuracy of the baselines and the five models. Dark bars: mean accuracy of grouped "
     "5-fold cross-validation on the training respondents (hyperparameters chosen by the same procedure); light bars: "
     "accuracy on the 20% of respondents held out for testing.")

# R10 strategy comparison
T = R["strategy"]
fig, ax = plt.subplots(figsize=(W, 2.9))
xx = np.arange(len(T))
ax.bar(xx - 0.19, T.rule_rate, width=0.36, color=LIGHT, label="Common-sense rule")
ax.bar(xx + 0.19, T.rf_rate, width=0.36, color=BLUE, label="Random forest, same number of pushes")
for i, r in T.iterrows():
    ax.text(i - 0.19, r.rule_rate + 0.8, f"{r.rule_rate:.1f}", ha="center", fontsize=8)
    ax.text(i + 0.19, r.rf_rate + 0.8, f"{r.rf_rate:.1f}", ha="center", fontsize=8)
ax.axhline(R["overall"], color=MID, lw=0.8, ls="--", label=f"Push to everyone ({R['overall']:.1f}%)")
ax.set_xticks(xx); ax.set_xticklabels([f"{r.rule}\n({r.share:.0f}% of cases)\nwasted {r.rule_waste:,} vs {r.rf_waste:,}" for _, r in T.iterrows()], fontsize=8)
ax.set_ylim(0, 95); ax.set_ylabel("Acceptance among pushed (%)"); ax.legend(loc="upper center", ncol=3, fontsize=8)
ax.grid(axis="x", visible=False)
save(fig, "fig10_strategy_comparison.png",
     "Figure 10. Acceptance among pushed coupons for three common-sense targeting rules and for the random forest pushing "
     "the same number of coupons (highest predicted probability first), evaluated on held-out respondents via grouped "
     "cross-validation. 'Wasted' counts coupons pushed but not accepted.")


# R11 method: why and how we split by respondent (goes in Section 4, Method)
from matplotlib.patches import Rectangle
N_TR, N_TE, ROWS_TR, ROWS_TE = 427, 107, 9692, 2387          # GroupShuffleSplit(test_size=0.2, random_state=0)
rng = np.random.default_rng(3)
fig = plt.figure(figsize=(W, 4.9))
gs = fig.add_gridspec(2, 2, height_ratios=[1.05, 1], hspace=0.6, wspace=0.06)
def people(ax, test_mask, title, labels=True):
    for p in range(6):
        for q in range(22):
            ax.add_patch(Rectangle((q, 5 - p), 0.86, 0.72, color=BLUE if test_mask[p, q] else LIGHT, lw=0))
        if labels: ax.text(-0.6, 5 - p + 0.36, f"Respondent {p + 1}", ha="right", va="center", fontsize=8)
    ax.set_xlim(-0.2, 22); ax.set_ylim(-0.2, 6); ax.axis("off")
    ax.set_title(title, fontsize=9.5, loc="left", pad=4)
rand = rng.random((6, 22)) < 0.2
grp = np.zeros((6, 22), bool); grp[[1, 4]] = True
ax = fig.add_subplot(gs[0, 0]); people(ax, rand, "(a) Random split of rows")
ax.text(0, -0.9, "Every respondent appears in both sets", fontsize=8, color=MID)
ax = fig.add_subplot(gs[0, 1]); people(ax, grp, "(b) Split by respondent (used in this study)", labels=False)
ax.text(0, -0.9, "Each respondent is entirely in one set", fontsize=8, color=MID)
ax.add_patch(Rectangle((0, -2.15), 0.86, 0.6, color=LIGHT, lw=0, clip_on=False)); ax.text(1.1, -1.85, "training rows", va="center", fontsize=8)
ax.add_patch(Rectangle((7, -2.15), 0.86, 0.6, color=BLUE, lw=0, clip_on=False)); ax.text(8.1, -1.85, "test rows", va="center", fontsize=8)
# (c) the full design
ax = fig.add_subplot(gs[1, :]); ax.axis("off"); ax.set_xlim(0, 100); ax.set_ylim(0, 8.2)
ax.set_title("(c) Validation design: 20% of respondents held out; grouped 5-fold CV on the rest", fontsize=9.5, loc="left", pad=4)
x80 = 80
ax.add_patch(Rectangle((0, 6.6), x80 - 0.5, 1.1, fc="white", ec=INK, lw=0.6))
ax.text(x80 / 2, 7.15, f"Training respondents: {N_TR} people, {ROWS_TR:,} rows", ha="center", va="center", fontsize=8.5)
ax.add_patch(Rectangle((x80 + 0.5, 6.6), 100 - x80 - 0.5, 1.1, fc=BLUE, ec=BLUE))
ax.text((x80 + 100) / 2 + 0.25, 7.15, f"Test: {N_TE} people\n{ROWS_TE:,} rows", ha="center", va="center", fontsize=7.5, color="white")
for k in range(5):
    y = 5.2 - k * 1.15
    for j in range(5):
        x0 = j * x80 / 5
        ax.add_patch(Rectangle((x0 + 0.25, y), x80 / 5 - 0.5, 0.8, color=MID if j == k else LIGHT, lw=0))
    ax.text(-0.8, y + 0.4, f"Fold {k + 1}", ha="right", va="center", fontsize=8)
ax.text(x80 + 2, 3.6, "Folds: 4 groups of respondents\ntrain, 1 group validates (grey).\nAverage of 5 folds picks the\nhyperparameters; the final\nmodel is scored once on the\nheld-out test respondents.", fontsize=7.8, va="center")
save(fig, "fig11_grouped_cv.png",
     "Figure 11 (place in Section 4, Method; renumber in order of appearance). Each respondent answered about 22 scenarios. "
     "(a) A random split of rows puts the same respondent in both training and test sets, so the model can recognise returning "
     "respondents. (b) We split by respondent instead (GroupShuffleSplit / GroupKFold). (c) 20% of respondents are held out for "
     "the final test; hyperparameters are chosen by grouped 5-fold cross-validation on the remaining 80%. Under a random split, "
     "random-forest accuracy would be overstated by 4.8 percentage points (76.6% vs 71.8%).")

with open(os.path.join(OUT, "captions.md"), "w", encoding="utf-8") as f:
    f.write("# Report figure captions (paste under each figure)\n\n" + "\n\n".join(CAPTIONS) + "\n")
print("captions written")
