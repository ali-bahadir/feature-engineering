"""Feature engineering on the Telco churn data."""

import pandas as pd

from evaluation import DATA_DIR, compare

SERVICES = [
    "PhoneService", "OnlineSecurity", "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV", "StreamingMovies",
]  # fmt: skip


def load_churn() -> tuple[pd.DataFrame, pd.Series]:
    df = pd.read_csv(DATA_DIR / "Telco-Customer-Churn.csv")
    # Blank for the 11 customers in their first month, who have not been billed yet.
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0)
    return df.drop(columns=["customerID", "Churn"]), (df["Churn"] == "Yes").astype(int)


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    services = (df[SERVICES] == "Yes").sum(axis=1) + (df["InternetService"] != "No")
    average_charge = (df["TotalCharges"] / df["tenure"].clip(lower=1)).where(
        df["tenure"] > 0, df["MonthlyCharges"]
    )
    return df.assign(
        TenureYear=pd.cut(df["tenure"], [-1, 12, 24, 48, 72], labels=["1", "2", "3-4", "5-6"]).astype(str),
        ServiceCount=services,
        ChargePerService=df["MonthlyCharges"] / services.clip(lower=1),
        PriceIncrease=df["MonthlyCharges"] / average_charge - 1,
        AutoPayment=df["PaymentMethod"].str.contains("automatic").astype(int),
        NoSupport=((df["OnlineSecurity"] == "No") & (df["TechSupport"] == "No")).astype(int),
        FlexibleNewCustomer=((df["Contract"] == "Month-to-month") & (df["tenure"] <= 12)).astype(int),
    )


def main() -> None:
    X, y = load_churn()
    engineered = add_features(X)
    print(pd.crosstab(engineered["TenureYear"], X["Contract"], y, aggfunc="mean").round(3).to_string())
    print(compare({"raw": X, "with new features": engineered}, y).round(4).to_string())


if __name__ == "__main__":
    main()
