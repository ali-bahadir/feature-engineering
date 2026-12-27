"""Feature engineering on the Pima diabetes data."""

import numpy as np
import pandas as pd

from evaluation import DATA_DIR, compare

# A living patient cannot have zero for these, so zero means "not measured".
ZERO_IS_MISSING = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]


def mark_missing(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out[ZERO_IS_MISSING] = out[ZERO_IS_MISSING].replace(0, np.nan)
    return out


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Expects missing values to be marked already."""
    return df.assign(
        InsulinMissing=df["Insulin"].isna().astype(int),
        GlucoseBMI=df["Glucose"] * df["BMI"],
        GlucoseAge=df["Glucose"] * df["Age"],
        PregnanciesPerAge=df["Pregnancies"] / df["Age"],
        Obese=(df["BMI"] >= 30).astype(int),
        HighGlucose=(df["Glucose"] >= 140).astype(int),
    )


def main() -> None:
    df = pd.read_csv(DATA_DIR / "diabetes.csv")
    y = df.pop("Outcome")
    clean = mark_missing(df)
    print("Share not measured:")
    print(clean[ZERO_IS_MISSING].isna().mean().round(3).to_string())
    sets = {"raw": df, "zeros as missing": clean, "missing + new features": add_features(clean)}
    print(compare(sets, y).round(4).to_string())


if __name__ == "__main__":
    main()
