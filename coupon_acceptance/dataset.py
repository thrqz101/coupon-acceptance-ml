"""Load the UCI survey, recover respondent IDs and clean the data."""
import pandas as pd

from .config import DATA_RAW, DROP_COLS, PERSON_COLS
from .features import add_readable_features


def load_raw(path=DATA_RAW) -> pd.DataFrame:
    """The original 12,684 x 26 table."""
    return pd.read_csv(path)


def add_person_id(raw: pd.DataFrame) -> pd.DataFrame:
    """Give every distinct respondent profile an integer ``person_id``.

    The data has no ID column, but each respondent answered ~22 scenarios with an identical
    profile, so rows that agree on all PERSON_COLS are treated as the same person.
    """
    out = raw.copy()
    out["person_id"] = out.fillna("NA").groupby(PERSON_COLS).ngroup()
    return out


def clean(raw: pd.DataFrame) -> pd.DataFrame:
    """Drop the uninformative columns, then rows with a missing visit frequency."""
    return raw.drop(columns=DROP_COLS).dropna().copy()


def profile_sizes(raw: pd.DataFrame) -> pd.Series:
    """Number of rows per respondent profile in the raw data (evidence for the 22-scenario design)."""
    return raw.fillna("NA").groupby(PERSON_COLS).size()


def load_clean():
    """Return ``(raw, d)``: raw data with ``person_id`` and the cleaned table with readable features."""
    raw = add_person_id(load_raw())
    return raw, add_readable_features(clean(raw))
