# Data

`raw/in-vehicle-coupon-recommendation.csv` — UCI Machine Learning Repository, *In-Vehicle Coupon Recommendation* (dataset 603), 12,684 rows × 26 columns.

- Source: https://archive.ics.uci.edu/dataset/603/in+vehicle+coupon+recommendation
- License: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); redistributed here unchanged.
- Citation: Wang, T., Rudin, C., Doshi-Velez, F., Liu, Y., Klampfl, E., & MacNeille, P. (2017). A Bayesian framework for learning rule sets for interpretable classification. *Journal of Machine Learning Research*, 18(70), 1–37.

Collected through Amazon Mechanical Turk: each respondent was shown driving scenarios (destination, companion, weather, time, distance) and asked whether they would accept a pushed coupon. Note that the column `passanger` is misspelt in the original data.

## Layout

| Folder | Content |
|---|---|
| `raw/` | The original file, never modified |
| `processed/` | Cached results written by `python -m coupon_acceptance.results` (git-ignored) |

Column definitions: see [`references/data_dictionary.md`](../references/data_dictionary.md).
