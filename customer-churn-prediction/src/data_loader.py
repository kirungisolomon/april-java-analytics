from __future__ import annotations

import numpy as np
import pandas as pd


def make_demo_data(n_rows: int = 800, random_state: int = 42) -> pd.DataFrame:
    """Create a reproducible synthetic customer dataset for pipeline development."""
    rng = np.random.default_rng(random_state)
    tenure = rng.integers(1, 73, n_rows)
    monthly_charges = np.round(rng.normal(70, 25, n_rows).clip(20, 150), 2)
    support_calls = rng.poisson(2, n_rows)
    contract = rng.choice(["month-to-month", "one-year", "two-year"], n_rows, p=[0.55, 0.25, 0.20])
    auto_pay = rng.choice([0, 1], n_rows, p=[0.45, 0.55])
    logit = (
        1.7
        - 0.035 * tenure
        + 0.018 * monthly_charges
        + 0.28 * support_calls
        + 0.9 * (contract == "month-to-month")
        - 0.55 * auto_pay
    )
    probability = 1 / (1 + np.exp(-logit))
    churn = rng.binomial(1, probability)
    return pd.DataFrame(
        {
            "tenure_months": tenure,
            "monthly_charges": monthly_charges,
            "support_calls": support_calls,
            "contract": contract,
            "auto_pay": auto_pay,
            "churn": churn,
        }
    )


def load_csv(path: str) -> pd.DataFrame:
    """Load a customer CSV and validate the churn target."""
    frame = pd.read_csv(path)
    if "churn" not in frame.columns:
        raise ValueError("Input data must contain a 'churn' target column")
    return frame
