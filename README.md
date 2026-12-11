<h1 align="center">Right Coupon, Right Person, Right Moment</h1>

<p align="center"><b>What makes a driver accept a pushed food &amp; drink coupon — and is machine learning worth using to decide who gets one?</b></p>

<p align="center">
  <a href="https://github.com/thrqz101/coupon-acceptance-ml/actions/workflows/tests.yml"><img src="https://github.com/thrqz101/coupon-acceptance-ml/actions/workflows/tests.yml/badge.svg" alt="tests"></a>
  <img src="https://img.shields.io/badge/python-3.11%2B-3776AB?logo=python&logoColor=white" alt="python">
  <img src="https://img.shields.io/badge/scikit--learn-1.5%2B-F7931E?logo=scikitlearn&logoColor=white" alt="scikit-learn">
  <a href="LICENSE"><img src="https://img.shields.io/badge/code-MIT-1f4e79" alt="MIT"></a>
  <a href="data/README.md"><img src="https://img.shields.io/badge/data-CC%20BY%204.0-6f9cc6" alt="CC BY 4.0"></a>
</p>

<p align="center">
  <img src="reports/figures/slides/s7_situations.png" width="760" alt="Best and worst situations: 81% vs 13% acceptance">
  <br><sub>Same app, same kind of coupon: acceptance ranges from 13% to 81% depending on who receives it and when.</sub>
</p>

## At a glance

| | |
|---|---|
| **Business question** | Pushing coupons to everyone wastes 43% of them. Who should get which coupon, and when? |
| **Data** | 12,079 coupon decisions from 534 survey respondents (UCI In-Vehicle Coupon Recommendation) |
| **Methods** | Logistic regression, decision tree, K-NN, SVM, random forest; grouped cross-validation |
| **Key catch** | Rows come from only 534 people. A random split inflates accuracy by up to 4.8 points, so every result is validated **by person** |
| **Result** | Simple rules lift acceptance from 57% to ~70%; random-forest targeting adds 3–7 points and wastes 9–24% fewer coupons |
| **Read first** | [Executive summary](reports/executive_summary.md) (1 page) · [Notebooks](#notebooks) |

## Contents
[Business problem](#business-problem) · [Data](#data) · [Approach](#approach) · [Results](#results) · [Recommendations](#recommendations) · [Notebooks](#notebooks) · [Project structure](#project-structure) · [Reproduce](#reproduce) · [Limitations](#limitations) · [Context](#context)

## Business problem

Food and coffee apps push coupons to users on the move. Push to everyone and nearly half are ignored while users grow tired of notifications. This project asks:

1. Which factors make acceptance more likely, and by how much?
2. How do they combine into concrete situations a marketer can act on?
3. Are the patterns real, or would a model just be memorising individual people?
4. Is machine learning worth it compared with common-sense targeting rules?

"Significant" here means **practically worth it** (fewer wasted coupons at the same volume), not a p-value.

## Data

[UCI In-Vehicle Coupon Recommendation](https://archive.ics.uci.edu/dataset/603/in+vehicle+coupon+recommendation) (Wang et al., 2017; CC BY 4.0). Mechanical Turk respondents were shown driving scenarios and asked whether they would accept a pushed coupon. Each row records the **coupon** (type, expiry), the **person** (demographics, monthly venue visits), the **situation** (destination, companion, weather, time, distance) and the **outcome** `Y`. Full column list: [data dictionary](references/data_dictionary.md).

Cleaning drops `car` (99% missing) and `toCoupon_GEQ5min` (constant), then rows missing a visit frequency: **12,079 rows, 56.9% accepted.**

**Recovering respondents.** There is no ID column. Treating rows with identical values on 13 profile columns as one person gives 567 profiles, **489 of which have exactly 22 rows** — matching a survey in which each person answered one set of ~22 scenarios. After cleaning: 534 people. ([notebook 01](notebooks/01_data_and_respondents.ipynb))

## Approach

| Question | Method | Notebook |
|---|---|---|
| Which factors matter, and how much? | Logistic regression on 8 readable factors; standardised coefficients, respondent-clustered odds ratios | [02](notebooks/02_drivers_and_situations.ipynb) |
| Which situations? | Decision tree, depth and leaf size chosen by grouped CV (pre-pruning); stability on unseen people | [02](notebooks/02_drivers_and_situations.ipynb) |
| Real or memorised? | Five models vs two baselines, tuned and tested by person | [03](notebooks/03_model_validation.ipynb) |
| Worth it? | Push strategies at equal volume: everyone vs rules vs out-of-fold model scores | [04](notebooks/04_business_impact.ipynb) |

### Validation by person, not by row

<p align="center"><img src="reports/figures/slides/s9a_split_by_person.png" width="700" alt="Random split vs split by person"></p>

A person's ~22 rows share an identical profile, which acts like an ID card. Under a random split, ~18 of them land in training and ~4 in testing, and a flexible model scores by recognising people. Here, 20% of respondents (107) are held out as a final test set and hyper-parameters are tuned by grouped 5-fold CV on the other 427. What a random split would have reported:

| Model | Random split | Split by person | Inflation |
|---|---|---|---|
| Logistic regression | 68.7% | 67.0% | +1.7 |
| Decision tree | 70.5% | 69.3% | +1.2 |
| K-NN | 67.2% | 64.2% | +3.0 |
| Random forest | 76.6% | 71.8% | **+4.8** |

The random split also picks the most memorising forest (`min_samples_leaf=1`) and makes the forest's lead over a single tree look twice as large. Two tests in [`tests/test_validation.py`](tests/test_validation.py) guarantee no respondent appears on both sides of any split.

## Results

### 1 · Three levers matter most

<p align="center"><img src="reports/figures/slides/s5_drivers.png" width="680" alt="Logistic regression drivers"></p>

Standardised logistic-regression coefficients: cheap food coupon **+0.45**, already visits this venue type **+0.42**, 1-day expiry **+0.38**, sunny +0.22, with friends or partner +0.18, no urgent destination +0.13, venue 25+ min away −0.07, pushed at 10 AM / 2 PM **0.00**. Time of day shows a 16-point raw gap that disappears once the other factors are held constant.

### 2 · Habit comes first

<p align="center"><img src="reports/figures/slides/s6_tree.png" width="680" alt="Simplified decision tree"></p>

The tree's first split is always whether the person already visits that venue type. Its 12 leaves range from 13% to 81% acceptance, and leaf rates on unseen people correlate r = 0.94 with the training rates.

### 3 · The patterns are real

| Model | Grouped 5-fold CV | Held-out test (107 people) |
|---|---|---|
| Always "accept" | 56.9% | 55.3% |
| Coupon type only | 60.7% | 59.9% |
| Logistic regression | 67.0% ± 1.0 | 66.5% |
| Decision tree | 69.6% ± 1.4 | 71.0% |
| K-NN | 64.0% ± 0.8 | 63.5% |
| SVM (RBF) | 69.5% ± 1.7 | 69.3% |
| **Random forest** | **71.2% ± 1.6** | **72.4%** |

Every model except K-NN beats the coupon-type baseline by 6–11 points on people it has never seen, and CV and test agree within 1.5 points.

### 4 · Is ML worth it?

<p align="center"><img src="reports/figures/slides/s10_strategy.png" width="700" alt="Rules vs random forest at equal volume"></p>

| Strategy (same number of pushes) | Acceptance | Wasted coupons |
|---|---|---|
| Push to everyone | 56.9% | 5,202 |
| Cheap food coupons only → random forest | 72.2% → **78.9%** | 1,370 → **1,042** (−24%) |
| Regular customers only → random forest | 69.6% → **74.2%** | 2,128 → **1,808** (−15%) |
| Cheap coupon OR regular → random forest | 69.4% → **72.1%** | 2,403 → **2,194** (−9%) |

## Recommendations

1. **Start with the rules the models found:** push cheap food coupons and target existing visitors of that venue type (≈70% acceptance instead of 57%).
2. **Lengthen expiry** from 2 hours to 1 day — one of the three strongest levers and fully under the app's control.
3. **Use model scores where waste is costly:** at the same volume they remove another 9–24% of wasted coupons.
4. **A/B test before scaling,** since the data are hypothetical survey answers.

The common-sense rules are themselves model output: nobody knew beforehand that coupon type and habit dominate while time of day does not. **The main value of ML here is finding and validating who to target, with what coupon and when.**

## Notebooks

The notebooks tell the story; the [`coupon_acceptance`](coupon_acceptance) package holds the reusable code they call.

| Notebook | What it shows |
|---|---|
| [01 · Data and respondents](notebooks/01_data_and_respondents.ipynb) | Cleaning, recovering the 534 respondents, one-factor EDA |
| [02 · Drivers and situations](notebooks/02_drivers_and_situations.ipynb) | Logistic regression, tree size by grouped CV, 12 situations, stability |
| [03 · Model validation](notebooks/03_model_validation.ipynb) | Random vs grouped split, five models vs baselines |
| [04 · Business impact](notebooks/04_business_impact.ipynb) | Rules vs model targeting at equal volume, recommendations |

## Project structure

```
├── README.md
├── LICENSE                  <- MIT (code); the data keep their CC BY 4.0 licence
├── CITATION.cff
├── Makefile                 <- make install | results | figures | notebooks | test
├── pyproject.toml           <- package metadata and dependencies
├── requirements.txt
├── .github/workflows/       <- CI: runs the tests on every push
├── data
│   ├── raw/                 <- original UCI file, never modified
│   └── processed/           <- cached results (git-ignored)
├── notebooks/               <- 01–04, numbered in reading order
├── references/
│   └── data_dictionary.md
├── reports
│   ├── executive_summary.md <- one-page memo for a business reader
│   └── figures
│       ├── report/          <- academic figures + captions.md
│       └── slides/          <- presentation figures + slide_titles.md
├── coupon_acceptance        <- source code
│   ├── config.py            <- paths, constants, factor definitions
│   ├── dataset.py           <- load, recover respondent IDs, clean
│   ├── features.py          <- readable factors and one-hot design matrix
│   ├── modeling.py          <- grouped splits, models, tree situations, stability
│   ├── strategy.py          <- push strategies at equal volume
│   ├── results.py           <- computes and caches every reported number
│   └── plots/               <- report.py and slides.py: two figure styles
└── tests/                   <- data checks and leakage checks for the splits
```

## Reproduce

```bash
git clone https://github.com/thrqz101/coupon-acceptance-ml.git
cd coupon-acceptance-ml
python -m venv .venv && source .venv/bin/activate
make install      # pip install -e ".[dev]"
make test         # 8 checks, ~10 s
make results      # recompute all numbers (a few minutes)
make figures      # redraw report and slide figures
make notebooks    # re-execute the notebooks
```

Tested with Python 3.14, pandas 3.0, scikit-learn 1.9. All randomness is seeded (`SEED = 0`).

## Limitations

- Hypothetical survey answers, not redemption logs; real acceptance is likely lower.
- US Mechanical Turk respondents, collected around 2017; other markets may differ.
- Respondent identity is inferred from identical profiles (strong but indirect evidence).
- Accuracy plateaus near 72%: hunger, mood and similar factors are not recorded.
- Methods are limited to those taught in the course (no gradient boosting or SHAP) by design.

## Context

Built for the group project of *AN6805 Machine Learning Methodology* (MSc, Nanyang Technological University), December 2026. This repository contains the analysis code and figures, which I wrote as the team's code owner; the written report, slides and video were produced together with five teammates. Questions and suggestions are welcome via [issues](https://github.com/thrqz101/coupon-acceptance-ml/issues).

## Citation

If you use this analysis, see [`CITATION.cff`](CITATION.cff), and please cite the dataset:

> Wang, T., Rudin, C., Doshi-Velez, F., Liu, Y., Klampfl, E., & MacNeille, P. (2017). A Bayesian framework for learning rule sets for interpretable classification. *Journal of Machine Learning Research*, 18(70), 1–37.

## License

Code: [MIT](LICENSE). Data: UCI In-Vehicle Coupon Recommendation, [CC BY 4.0](data/README.md).
