import numpy as np
import pandas as pd

import diabetes_features
import telco_features


def test_zero_becomes_missing_only_where_impossible():
    row = {c: [0.0] for c in diabetes_features.ZERO_IS_MISSING} | {"Pregnancies": [0], "Age": [30]}
    out = diabetes_features.mark_missing(pd.DataFrame(row))
    assert out[diabetes_features.ZERO_IS_MISSING].isna().all().all()
    assert out["Pregnancies"].iloc[0] == 0
    assert diabetes_features.add_features(out)["InsulinMissing"].iloc[0] == 1


def customer(**changes) -> pd.DataFrame:
    row = dict.fromkeys(telco_features.SERVICES, "No") | {
        "InternetService": "DSL", "tenure": 10, "MonthlyCharges": 60.0, "TotalCharges": 500.0,
        "PaymentMethod": "Mailed check", "Contract": "Month-to-month",
    }  # fmt: skip
    return pd.DataFrame([row | changes])


def test_telco_features():
    out = telco_features.add_features(customer(PhoneService="Yes")).iloc[0]
    assert out["ServiceCount"] == 2
    assert out["ChargePerService"] == 30
    assert np.isclose(out["PriceIncrease"], 0.2)
    assert out["NoSupport"] == 1 and out["FlexibleNewCustomer"] == 1


def test_unbilled_customer_has_no_price_increase():
    out = telco_features.add_features(customer(tenure=0, TotalCharges=0.0)).iloc[0]
    assert out["PriceIncrease"] == 0
