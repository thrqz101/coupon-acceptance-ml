"""Paths, constants and the definitions shared by every module."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw" / "in-vehicle-coupon-recommendation.csv"
DATA_PROCESSED = ROOT / "data" / "processed"
RESULTS_CACHE = DATA_PROCESSED / "results.pkl"
FIGURES = ROOT / "reports" / "figures"
REPORT_FIGURES = FIGURES / "report"
SLIDE_FIGURES = FIGURES / "slides"

SEED = 0
N_FOLDS = 5          # grouped K-fold cross-validation
TEST_SIZE = 0.2      # share of respondents held out for the final test

# There is no respondent ID: rows with identical values on these columns are treated as one person.
PERSON_COLS = ["gender", "age", "maritalStatus", "has_children", "education", "occupation", "income",
               "Bar", "CoffeeHouse", "CarryAway", "RestaurantLessThan20", "Restaurant20To50", "car"]
DROP_COLS = ["car",               # 99% missing
             "toCoupon_GEQ5min"]  # always 1, carries no information

# Monthly visit bands -> approximate visits per month
FREQ = {"never": 0, "less1": 0.5, "1~3": 2, "4~8": 6, "gt8": 10}
# Which visit-frequency column belongs to each coupon type
VENUE_COL = {"Bar": "Bar", "Coffee House": "CoffeeHouse", "Carry out & Take away": "CarryAway",
             "Restaurant(<20)": "RestaurantLessThan20", "Restaurant(20-50)": "Restaurant20To50"}

# Eight readable factors used by the explanation models (logistic regression, decision tree)
READABLE = ["coupon_cheap_food", "visits_this_venue_per_month", "expiry_1day", "with_friends_or_partner",
            "no_urgent_place", "sunny", "midday_10am_2pm", "far_25min"]
NICE = {"coupon_cheap_food": "Cheap food coupon (takeaway / <$20)",
        "visits_this_venue_per_month": "Visits this type of venue (per month)",
        "expiry_1day": "Coupon valid 1 day (vs 2 hours)", "with_friends_or_partner": "With friends or partner",
        "no_urgent_place": "No urgent destination", "sunny": "Sunny weather", "midday_10am_2pm": "Pushed at 10AM or 2PM",
        "far_25min": "Venue 25+ min away"}
