"""
SLIDE figure set — visual style for the PPT.
Run:  python -m coupon_acceptance.plots.slides   → reports/figures/slides/*.png
Style: 16:9 canvas, large type, one highlighted message per chart, muted greys for everything else,
direct labels instead of axes, no titles inside the images (the slide title carries the message —
suggested titles are written to figures/slides/slide_titles.md).
Colours: blue-and-white, matching the report figures (dark blue = message, light blue = low, grey = rest).
To match the PPT template later, change only the PALETTE block below and re-run.
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from coupon_acceptance.config import NICE, SLIDE_FIGURES
from coupon_acceptance.results import load

R = load()
OUT = str(SLIDE_FIGURES)
os.makedirs(OUT, exist_ok=True)

# ---------------- PALETTE: change these to match the PPT template ----------------
ACCENT = "#1f4e79"      # dark blue (same as the report figures): the one colour that carries the message
WARN = "#6f9cc6"        # light-mid blue for low / bad outcomes (no red-green, so it stays calm and colour-blind safe)
MUTED = "#d6dde5"       # pale grey for everything else
INK = "#1b2733"         # text
SOFT = "#6b7785"        # secondary text
BG = "white"            # template assumed plain white; use "none" for a transparent background
FONT = ["Arial", "Helvetica", "DejaVu Sans"]
# ----------------------------------------------------------------------------------
SIZE = (10, 5.625)       # 16:9
plt.rcParams.update({"font.family": FONT, "font.size": 15, "text.color": INK, "axes.labelcolor": SOFT,
                     "xtick.color": SOFT, "ytick.color": INK, "axes.edgecolor": MUTED,
                     "savefig.dpi": 200, "savefig.facecolor": BG, "savefig.transparent": BG == "none"})
TITLES = []
def clean(ax, keep_y=True):
    for s in ("top", "right", "bottom") + (() if keep_y else ("left",)):
        ax.spines[s].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.tick_params(length=0); ax.set_xticks([])
def save(fig, name, title):
    fig.savefig(os.path.join(OUT, name), bbox_inches="tight"); plt.close(fig)
    TITLES.append(f"**{name}** — {title}"); print("saved", name)

# S1 the data in one line
fig, ax = plt.subplots(figsize=SIZE); ax.axis("off")
med = int(np.median(R["per_person"]))
for x, big, small, col in [(0.1, f"{R['n_people']}", "respondents", INK), (0.255, "×", "", SOFT),
                           (0.4, f"~{med}", "scenarios each", INK), (0.56, "=", "", SOFT),
                           (0.8, f"{R['n_rows']:,}", "coupon decisions", ACCENT)]:
    ax.text(x, 0.6, big, ha="center", va="center", fontsize=58 if small else 48, fontweight="bold", color=col)
    if small: ax.text(x, 0.36, small, ha="center", fontsize=18, color=SOFT)
ax.text(0.5, 0.1, "Answers from the same person are kept together when we test the models",
        ha="center", fontsize=17, color=INK)
save(fig, "s1_data.png", "One survey, 534 people, 12,079 coupon decisions")

# S2 coupon type: highlight the two winners
names = {"Bar": "Bar", "Restaurant(20-50)": "Restaurant $20–50", "Coffee House": "Coffee house",
         "Restaurant(<20)": "Restaurant <$20", "Carry out & Take away": "Takeaway"}
c = R["coupon"].sort_values()
fig, ax = plt.subplots(figsize=SIZE)
bars = ax.barh([names[i] for i in c.index], c.values, color=[ACCENT if v > 65 else MUTED for v in c.values], height=0.62)
for b, v in zip(bars, c.values):
    ax.text(v + 1.2, b.get_y() + b.get_height() / 2, f"{v:.0f}%", va="center", fontsize=22, fontweight="bold",
            color=ACCENT if v > 65 else SOFT)
ax.axvline(R["overall"], color=SOFT, lw=1.2, ls=(0, (4, 4)))
ax.text(R["overall"], 4.62, f"average {R['overall']:.0f}%", ha="center", fontsize=13, color=SOFT)
ax.set_xlim(0, 92); ax.set_ylim(-0.5, 4.9); clean(ax); ax.tick_params(axis="y", labelsize=18)
save(fig, "s2_coupon_type.png", "Cheap food coupons are accepted far more often")

# S3 situation uplift: dumbbells from worse to better level
pairs = [("Coupon expiry", "expiration", "2h", "1d", "2 hours", "1 day"),
         ("Companion", "passanger", "Alone", "Friend(s)", "alone", "friends"),
         ("Destination", "destination", "Work", "No Urgent Place", "to work", "no rush"),
         ("Weather", "weather", "Rainy", "Sunny", "rainy", "sunny"),
         ("Distance", "toCoupon_GEQ25min", 1, 0, "25+ min", "nearby")]
pairs.sort(key=lambda p: R["context"][p[1]][p[3]] - R["context"][p[1]][p[2]])
fig, ax = plt.subplots(figsize=SIZE)
for i, (lab, col, lo, hi, lo_t, hi_t) in enumerate(pairs):
    a, b = R["context"][col][lo], R["context"][col][hi]
    ax.plot([a, b], [i, i], color=MUTED, lw=6, solid_capstyle="round", zorder=1)
    ax.scatter([a], [i], s=230, color=MUTED, zorder=2); ax.scatter([b], [i], s=260, color=ACCENT, zorder=3)
    ax.text(a - 1.5, i, f"{lo_t} {a:.0f}%", ha="right", va="center", fontsize=13, color=SOFT)
    ax.text(b + 1.5, i, f"{hi_t} {b:.0f}%", ha="left", va="center", fontsize=13, color=ACCENT, fontweight="bold")
    ax.text(97, i, f"+{b - a:.0f} pts", ha="right", va="center", fontsize=15, fontweight="bold", color=INK)
ax.set_yticks(range(len(pairs))); ax.set_yticklabels([p[0] for p in pairs]); ax.set_xlim(22, 98); ax.set_ylim(-0.6, len(pairs) - 0.4)
clean(ax); ax.tick_params(axis="y", labelsize=16)
save(fig, "s3_context.png", "The right situation adds 13–15 points (time of day left out: no effect once other factors are controlled)")

# S4 habit: never vs regulars
h = R["habit"]
groups = [("Never", h["never"]), ("< once a month", h["less1"]), ("1–3 / month", h["1~3"]), ("4–8 / month", h["4~8"]), ("8+ / month", h["gt8"])]
fig, ax = plt.subplots(figsize=SIZE)
xx = np.arange(len(groups))
bars = ax.bar(xx, [g[1] for g in groups], color=[WARN] + [MUTED] + [ACCENT] * 3, width=0.62)
for x, (lab, v) in zip(xx, groups):
    ax.text(x, v + 2, f"{v:.0f}%", ha="center", fontsize=24, fontweight="bold", color=WARN if lab == "Never" else (ACCENT if v > 60 else SOFT))
ax.set_xticks(xx); ax.set_xticklabels([g[0] for g in groups], fontsize=15)
ax.set_ylim(0, 92); ax.set_yticks([])
for s in ("top", "right", "left"): ax.spines[s].set_visible(False)
ax.tick_params(length=0)
ax.annotate(f"{h['4~8'] / h['never']:.1f}× more likely", xy=(3, h["4~8"] + 9), xytext=(1.0, 84), fontsize=17, color=INK,
            arrowprops=dict(arrowstyle="->", color=SOFT, lw=1.3))
ax.text(2, -15, "How often the person visits this type of venue", ha="center", fontsize=14, color=SOFT)
save(fig, "s4_habit.png", "Push to people who already go there")

# S5 logistic: top three highlighted
short = {"coupon_cheap_food": "Cheap food coupon", "visits_this_venue_per_month": "Already visits this venue type",
         "expiry_1day": "Valid 1 day, not 2 hours", "sunny": "Sunny", "with_friends_or_partner": "With friends / partner",
         "no_urgent_place": "No rush", "midday_10am_2pm": "10AM / 2PM push", "far_25min": "Venue 25+ min away"}
coef = R["coef"].sort_values()
top3 = set(R["coef"].abs().sort_values(ascending=False).index[:3])
fig, ax = plt.subplots(figsize=SIZE)
cols = [ACCENT if k in top3 else (WARN if v < -0.02 else MUTED) for k, v in coef.items()]
bars = ax.barh([short[k] for k in coef.index], coef.values, color=cols, height=0.62)
for b, (k, v) in zip(bars, coef.items()):
    ax.text(v + (0.012 if v >= 0 else -0.012), b.get_y() + b.get_height() / 2, f"{v:+.2f}", va="center",
            ha="left" if v >= 0 else "right", fontsize=15, fontweight="bold" if k in top3 else "normal",
            color=ACCENT if k in top3 else SOFT)
ax.axvline(0, color=SOFT, lw=1); ax.set_xlim(-0.16, 0.56); clean(ax); ax.tick_params(axis="y", labelsize=15)
ax.text(0.55, -0.9, "logistic regression, standardised effect →", ha="right", fontsize=12, color=SOFT)
save(fig, "s5_drivers.png", "Three levers matter most: coupon type, habit, expiry")

# S6 simplified decision tree
T = R["tree_simple"]
def col_for(rate): return ACCENT if rate >= 60 else (WARN if rate < 35 else MUTED)
def box(ax, x, y, w, h, title, rate, n, big=False, small=False):
    c = col_for(rate)
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.01,rounding_size=0.02", fc=c, ec="none"))
    tc = "white" if c in (ACCENT, WARN) else INK
    ax.text(x, y + h * 0.2, title, ha="center", va="center", fontsize=11 if small else (14 if big else 13), color=tc)
    ax.text(x, y - h * 0.18, f"{rate:.0f}%", ha="center", va="center", fontsize=20 if small else (26 if big else 22), fontweight="bold", color=tc)
fig, ax = plt.subplots(figsize=SIZE); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
box(ax, 0.5, 0.88, 0.3, 0.17, "All pushes", R["overall"], R["n_rows"], big=True)
order = ["Never", "Less than monthly", "At least monthly"]; xs = [0.17, 0.5, 0.83]
label1 = {"Never": "Never visits", "Less than monthly": "Visits < monthly", "At least monthly": "Visits ≥ monthly"}
for x, k in zip(xs, order):
    ax.plot([0.5, x], [0.79, 0.64], color=MUTED, lw=2)
    box(ax, x, 0.55, 0.26, 0.17, label1[k], T[k]["rate"], T[k]["n"])
    for dx, side in ((-0.068, "yes"), (0.068, "no")):
        name, rate, n = T[k][side]
        name = {"Cheap food coupon": "Cheap coupon", "Alone / with kids": "Alone / kids", "Valid 1 day": "1-day expiry", "Valid 2 hours": "2-hour expiry"}.get(name, name)
        ax.plot([x, x + dx], [0.46, 0.33], color=MUTED, lw=2)
        box(ax, x + dx, 0.22, 0.118, 0.2, name, rate, n, small=True)
ax.text(0.5, 0.02, "First split = habit; second split differs by group (decision tree, simplified)", ha="center", fontsize=12, color=SOFT)
save(fig, "s6_tree.png", "The decision tree in one picture")

# S7 best vs worst situations
S = sorted(R["situations"], key=lambda s: s["rate"])
pick = S[:3] + S[-3:]
fig, ax = plt.subplots(figsize=SIZE)
yy = [0, 1, 2, 3.8, 4.8, 5.8]
for y, s in zip(yy, pick):
    good = s["rate"] > R["overall"]
    ax.hlines(y, 0, s["rate"], color=ACCENT if good else WARN, lw=10)
    ax.text(s["rate"] + 1.5, y, f"{s['rate']:.0f}%", va="center", fontsize=22, fontweight="bold", color=ACCENT if good else WARN)
    ax.text(-1.5, y, s["habit"] + "\n" + " · ".join(s["parts"]), va="center", ha="right", fontsize=11.5, color=INK, linespacing=1.15)
ax.text(-1.5, 6.6, "Best 3 situations", ha="right", fontsize=14, color=ACCENT, fontweight="bold")
ax.text(-1.5, 2.75, "Worst 3 situations", ha="right", fontsize=14, color=WARN, fontweight="bold")
ax.set_xlim(0, 95); ax.set_ylim(-0.6, 6.9); ax.axis("off")
save(fig, "s7_situations.png", f"Same coupon idea, {S[0]['rate']:.0f}% vs {S[-1]['rate']:.0f}% acceptance")

# S8 stability
st = R["stability"]
fig, ax = plt.subplots(figsize=SIZE)
ax.plot([0, 100], [0, 100], color=MUTED, lw=1.5, ls=(0, (4, 4)))
ax.scatter(st["train"], st["test"], s=np.array(st["n_test"]) * 1.4, color=ACCENT, alpha=0.8, edgecolor="white", lw=1.5)
ax.set_xlim(0, 100); ax.set_ylim(0, 100)
for s in ("top", "right"): ax.spines[s].set_visible(False)
ax.set_xlabel("Acceptance in each situation — people the tree learned from (%)", fontsize=13)
ax.set_ylabel("Same situation — new people (%)", fontsize=13); ax.tick_params(labelsize=12)
ax.text(6, 88, f"r = {st['r']:.2f}", fontsize=34, fontweight="bold", color=ACCENT)
ax.text(6, 78, "the situations hold for people\nthe model has never seen", fontsize=14, color=SOFT, va="top")
save(fig, "s8_stability.png", "The patterns hold for new people")

# S9 model comparison: lollipops, forest highlighted
M = R["models"].iloc[::-1].reset_index(drop=True)
fig, ax = plt.subplots(figsize=SIZE)
best = M.loc[M.kind == "model", "cv"].idxmax()
for i, r in M.iterrows():
    c = ACCENT if i == best else (MUTED if r.kind == "baseline" else SOFT)
    ax.hlines(i, 50, r.cv, color=c, lw=4 if i == best else 3)
    ax.scatter([r.cv], [i], s=320 if i == best else 200, color=c, zorder=3)
    ax.text(r.cv + 0.7, i, f"{r.cv:.1f}%", va="center", fontsize=20 if i == best else 16,
            fontweight="bold" if i == best else "normal", color=c if i == best else INK)
ax.set_yticks(range(len(M))); ax.set_yticklabels(M.model); ax.set_xlim(50, 78); clean(ax); ax.tick_params(axis="y", labelsize=15)
ax.text(77.5, -0.9, "accuracy on new people (grouped 5-fold CV)", ha="right", fontsize=12, color=SOFT)
save(fig, "s9_models.png", "Every model beats the simple rule; random forest is best")

# S10 strategy: rule → forest arrows with waste saved
T2 = R["strategy"]
fig, ax = plt.subplots(figsize=SIZE)
for i, r in T2.iloc[::-1].reset_index(drop=True).iterrows():
    ax.annotate("", xy=(r.rf_rate, i), xytext=(r.rule_rate, i), arrowprops=dict(arrowstyle="-|>", color=ACCENT, lw=3, mutation_scale=22))
    ax.scatter([r.rule_rate], [i], s=260, color=MUTED, zorder=3)
    ax.text(r.rule_rate - 0.6, i + 0.28, f"rule {r.rule_rate:.0f}%", ha="right", fontsize=13, color=SOFT)
    ax.text(r.rf_rate + 0.6, i + 0.28, f"ML {r.rf_rate:.0f}%", ha="left", fontsize=15, fontweight="bold", color=ACCENT)
    ax.text(85.5, i, f"{(r.rf_waste / r.rule_waste - 1) * 100:.0f}% wasted\ncoupons", ha="right", va="center", fontsize=14, color=INK)
ax.axvline(R["overall"], color=WARN, lw=1.5, ls=(0, (4, 4)))
ax.text(R["overall"] + 0.3, 2.62, f"push to everyone {R['overall']:.0f}%", fontsize=12, color=WARN)
ax.set_xlim(53, 86); ax.set_ylim(-0.6, 2.85); clean(ax)
ax.set_yticks(range(len(T2))); ax.set_yticklabels(T2.rule.iloc[::-1]); ax.tick_params(axis="y", labelsize=14)
save(fig, "s10_strategy.png", "Simple rules lift acceptance to ~70%; ML adds 3–7 points and fewer wasted coupons")


# S9a / S9b method: split by person
from matplotlib.patches import Rectangle
N_TR, N_TE = 427, 107
rng = np.random.default_rng(3)
fig, axs = plt.subplots(1, 2, figsize=SIZE)
rand = rng.random((6, 22)) < 0.2
grp = np.zeros((6, 22), bool); grp[[1, 4]] = True
for ax, mask, head, sub, acc in [(axs[0], rand, "Random split", "same person in training AND test", "RF 76.6%  (inflated)"),
                                 (axs[1], grp, "Split by person", "each person on one side only", "RF 71.8%  (honest)")]:
    for p in range(6):
        for q in range(22):
            ax.add_patch(Rectangle((q, 5 - p), 0.84, 0.7, color=ACCENT if mask[p, q] else MUTED, lw=0))
        ax.text(-0.5, 5 - p + 0.35, f"P{p + 1}", ha="right", va="center", fontsize=13, color=SOFT)
    ax.set_xlim(-1.5, 22); ax.set_ylim(-2.6, 8.2); ax.axis("off")
    ax.text(0, 7.4, head, fontsize=22, fontweight="bold", color=INK)
    ax.text(0, 6.55, sub, fontsize=14, color=SOFT)
    ax.text(0, -1.4, acc, fontsize=20, fontweight="bold", color=WARN if "inflated" in acc else ACCENT)
axs[1].add_patch(Rectangle((12.5, -2.45), 0.84, 0.6, color=MUTED, lw=0)); axs[1].text(13.6, -2.15, "training", va="center", fontsize=12, color=SOFT)
axs[1].add_patch(Rectangle((17.5, -2.45), 0.84, 0.6, color=ACCENT, lw=0)); axs[1].text(18.6, -2.15, "test", va="center", fontsize=12, color=SOFT)
save(fig, "s9a_split_by_person.png", "We test on people the model has never seen — otherwise accuracy is inflated by ~5 points")

fig, ax = plt.subplots(figsize=SIZE); ax.axis("off"); ax.set_xlim(0, 100); ax.set_ylim(0, 10)
ax.add_patch(FancyBboxPatch((0, 8.1), 78.5, 1.3, boxstyle="round,pad=0,rounding_size=0.3", fc=MUTED, ec="none"))
ax.text(39, 8.75, f"{N_TR} people  ·  train + tune", ha="center", va="center", fontsize=17, color=INK, fontweight="bold")
ax.add_patch(FancyBboxPatch((80, 8.1), 20, 1.3, boxstyle="round,pad=0,rounding_size=0.3", fc=ACCENT, ec="none"))
ax.text(90, 8.75, f"{N_TE} people\nfinal test", ha="center", va="center", fontsize=14, color="white", fontweight="bold")
for k in range(5):
    y = 6.3 - k * 1.3
    for j in range(5):
        ax.add_patch(FancyBboxPatch((j * 15.8 + 0.4, y), 15.0, 0.9, boxstyle="round,pad=0,rounding_size=0.2",
                                    fc=WARN if j == k else "#eef2f6", ec="none"))
    ax.text(-1, y + 0.45, f"Round {k + 1}", ha="right", va="center", fontsize=13, color=SOFT)
ax.text(82, 4.3, "5 rounds:\n4 groups learn,\n1 group checks", fontsize=15, color=INK, va="center")
ax.text(82, 1.5, "best settings →\nscored once on\nthe final test", fontsize=15, color=ACCENT, va="center", fontweight="bold")
save(fig, "s9b_cv_scheme.png", "How we test: grouped 5-fold cross-validation + 20% of people held out")

with open(os.path.join(OUT, "slide_titles.md"), "w", encoding="utf-8") as f:
    f.write("# Suggested slide titles (the message each chart makes)\n\n" + "\n\n".join(TITLES) + "\n")
print("titles written")
