# Right Coupon, Right Person, Right Moment

**What makes a driver accept a pushed food & drink coupon — and is machine learning worth using to decide who gets one?**

Interpretable machine learning on 12,079 coupon decisions from the UCI *In-Vehicle Coupon Recommendation* survey, evaluated the honest way: on people the model has never seen.

![Same idea, 13% vs 81% acceptance](figures/slides/s7_situations.png)

## TL;DR

- **Pushing to everyone wastes 43% of coupons** (56.9% acceptance).
- **Three levers matter most:** a cheap food coupon (takeaway or restaurant < $20), a person who already visits that kind of venue, and a 1-day rather than 2-hour expiry. Time of day, which looks important in raw averages (+16 points), has **no effect** once other factors are controlled.
- **A decision tree turns these into 12 concrete situations**, from 13% to 81% acceptance, and the pattern holds on new people (r = 0.94).
- **One or two simple rules lift acceptance from 57% to about 70%.** A random forest adds another 3–7 points and wastes 9–24% fewer coupons for the same number of pushes.
- **The key methodological catch:** the 12,079 rows come from only **534 people** (≈22 answers each, no ID column). A normal random split lets models recognise people and inflates random-forest accuracy by **4.8 points** (76.6% → 71.8%). Every result here is validated **by person**.

## The question

Food and coffee apps push coupons to users. Push to everyone and nearly half go unused while users get annoyed. We ask: **in which situations is a coupon most likely to be accepted**, and does machine learning find better targets than common-sense rules?

## Data

UCI In-Vehicle Coupon Recommendation (Wang et al., 2017; CC BY 4.0). Each row is one pushed coupon: who received it, in what situation, and whether they accepted.

| Group | Fields |
|---|---|
| Coupon | type (takeaway, restaurant < $20, coffee house, restaurant $20–50, bar), expiry (2 h / 1 day) |
| Person | gender, age, marital status, children, education, occupation, income, monthly visits to bars / coffee houses / takeaway / restaurants |
| Situation | destination, companion, weather, temperature, time, distance to venue, same / opposite direction |
| Outcome | `Y` = 1 if accepted |

Cleaning: drop `car` (99% missing) and `toCoupon_GEQ5min` (constant), drop rows with missing visit frequencies → **12,079 rows, 56.9% accepted**.

### Finding the 534 people

There is no respondent ID. Rows with identical values on 13 profile columns (demographics, visit habits, `car`) were treated as one person. In the raw data this gives 567 profiles, **489 of which have exactly 22 rows** (88% have a multiple of 22) — matching a survey where each person answered one set of ~22 scenarios. After cleaning: 534 people, median 22 rows each.

## Validation: split by person, not by row

![Random split vs split by person](figures/slides/s9a_split_by_person.png)

Rows from one person share an identical profile, which acts like an ID card. Under a random split, ~18 of a person's answers land in training and ~4 in testing, so the model can score by recognising people. Every split here keeps each person entirely on one side:

- 20% of respondents (107 people) held out as a final test set (`GroupShuffleSplit`)
- hyperparameters tuned by **grouped 5-fold cross-validation** on the other 427 (`GroupKFold`)
- the tuned model scored once on the held-out people

What a random split would have done (`grouping_check.py`, 5-fold CV on all rows):

| Model | Random split | Split by person | Inflation |
|---|---|---|---|
| Logistic regression | 68.7% | 67.0% | +1.7 |
| Decision tree | 70.5% | 69.3% | +1.2 |
| K-NN | 67.2% | 64.2% | +3.0 |
| Random forest | 76.6% | 71.8% | **+4.8** |

A random split also picks the most memorising forest (`min_samples_leaf=1`) and exaggerates the forest's lead over a single tree (6 points instead of ~2.5).

## Approach

| Question | Method |
|---|---|
| Which factors raise acceptance, and by how much? | Logistic regression on 8 interpretable factors (standardised coefficients) |
| How do factors combine into concrete situations? | Decision tree (depth and leaf size chosen by grouped CV — pre-pruning) + stability check on new people |
| Are the patterns real or memorised? | Logistic regression, decision tree, K-NN, SVM, random forest vs two baselines, all validated by person |
| Is ML worth it? | Push strategies at equal volume: everyone vs common-sense rules vs random-forest scores |

"Significant" here means **practically worth it** — how much ML improves on the obvious rule — rather than p-values.

## Results

**Drivers (logistic regression, standardised coefficients):** cheap food coupon +0.45, already visits this venue type +0.42, 1-day expiry +0.38, sunny +0.22, with friends or partner +0.18, no urgent destination +0.13, venue 25+ min away −0.07, 10 AM / 2 PM push 0.00.

![Push to people who already go there](figures/slides/s4_habit.png)

**Situations (decision tree, 12 leaves):** the first split is habit. People who never visit that venue type top out at 27%; regular visitors with a 1-day coupon on a sunny day accept 81% of the time.

**Models (accuracy on new people):**

| Model | Grouped 5-fold CV | Held-out test |
|---|---|---|
| Always "accept" | 56.9% | 55.3% |
| Coupon type only | 60.7% | 59.9% |
| Logistic regression | 67.0% | 66.5% |
| Decision tree | 69.6% | 71.0% |
| K-NN | 64.0% | 63.5% |
| SVM (RBF) | 69.5% | 69.3% |
| **Random forest** | **71.2%** | **72.4%** |

**Is ML worth it?** At the same number of pushes:

| Strategy | Acceptance | Wasted coupons |
|---|---|---|
| Push to everyone | 56.9% | 5,202 |
| Rule: cheap food coupons only | 72.2% | 1,370 |
| Random forest, same volume | **78.9%** | **1,042** (−24%) |
| Rule: regular customers only | 69.6% | 2,128 |
| Random forest, same volume | **74.2%** | **1,808** (−15%) |
| Rule: cheap coupon OR regular | 69.4% | 2,403 |
| Random forest, same volume | **72.1%** | **2,194** (−9%) |

![Simple rules get most of the way; ML adds the rest](figures/slides/s10_strategy.png)

The "common-sense" rules are themselves what logistic regression and the tree found — a marketer would not know beforehand that coupon type and habit dominate while time of day does not. **ML's main value is finding and validating who to target, with what coupon, and when;** the random forest then squeezes out fewer wasted coupons.

## Limitations

- Hypothetical survey answers, not real redemption logs; real acceptance is likely lower.
- US Mechanical Turk respondents, collected around 2017.
- Respondent identity is inferred from identical profiles.
- Accuracy plateaus around 72%: hunger, mood and similar factors are not recorded.

Next step for a real app: an A/B test of the targeting rules on live push data.

## Run it

```bash
pip install -r requirements.txt
python analysis.py                       # EDA, logistic regression, tree, model comparison
python strategy_comparison.py data/in-vehicle-coupon-recommendation.csv
python grouping_check.py                 # random vs person-grouped CV
python figure_data.py                    # compute and cache all figure numbers (a few minutes)
python report_figures.py                 # academic figures  -> figures/report/
python slide_figures.py                  # presentation figures -> figures/slides/
```

Tested with Python 3.14, scikit-learn 1.9, pandas 3.0.

## Repository

| File | Purpose |
|---|---|
| `analysis.py` | Full pipeline: cleaning, respondent IDs, EDA, logistic regression, tree tuning and stability, five-model comparison |
| `strategy_comparison.py` | Push strategies: everyone vs rules vs model scores at equal volume |
| `grouping_check.py` | Same models under random vs person-grouped CV |
| `figure_data.py` | Computes every number used in the figures once and caches it |
| `report_figures.py` / `slide_figures.py` | Two figure styles from the same numbers: academic (serif, report width) and presentation (16:9) |
| `figures/` | Rendered figures and captions |
| `data/` | The UCI dataset (CC BY 4.0) |

## Context

Built for the group project of *AN6805 Machine Learning Methodology* (MSc, Nanyang Technological University), December 2026. This repository contains the analysis code and figures, which I wrote as the team's code owner; the written report, slides and video were produced together with five teammates. Methods are deliberately limited to those taught in the course.

## License

Code: MIT. Data: UCI In-Vehicle Coupon Recommendation, CC BY 4.0 — see `data/README.md`.
