# Feature Engineering: Does It Actually Help?

New features are easy to create and easy to overrate. This project builds features for two classic datasets and measures what each step adds, using the same models and the same 15 cross-validation folds.

## Key results

**The gains are small.** Treating impossible zeros as missing helped most on the diabetes data. On the churn data the new features changed almost nothing.

| Dataset | Features | Logistic regression | Random forest |
|---|---|---:|---:|
| Diabetes | Raw | 0.830 | 0.836 |
| | Impossible zeros marked as missing | 0.836 | **0.839** |
| | + new features | **0.837** | 0.838 |
| Telco churn | Raw | 0.845 | **0.845** |
| | + new features | **0.846** | 0.845 |

Values are mean ROC AUC. With 768 patients, differences of this size on the diabetes data could be chance.

## What was built

**[Diabetes](src/diabetes_features.py)** (768 patients)
- A glucose, blood pressure, skin thickness, insulin or BMI value of zero is impossible in a living patient. It means "not measured", and affects 49% of insulin values.
- New features: missing-insulin flag, glucose × BMI, glucose × age, pregnancies relative to age, and clinical thresholds.

**[Telco churn](src/telco_features.py)** (7,043 customers)
- New features: number of services, charge per service, price increase against the customer's own average, automatic payment, lack of support services, and new customers on flexible contracts.
- The features still describe the customers well: 51% of first-year customers on monthly contracts leave, against 11% on one-year contracts. The models already learn this from the raw columns.

## Avoiding leakage

Medians, scales and category lists are learned inside each training fold ([`evaluation.py`](src/evaluation.py)). Filling missing values on the full dataset first would let test rows influence training.

## Run it

```bash
pip install -r requirements.txt
python src/diabetes_features.py
python src/telco_features.py
PYTHONPATH=src pytest tests
```

## Credits

The business cases come from the Feature Engineering course by [Miuul](https://miuul.com). The data are the Pima Indians Diabetes dataset and the IBM Telco Customer Churn sample. The MIT licence covers the code, not the data.
