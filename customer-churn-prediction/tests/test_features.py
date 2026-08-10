import pandas as pd

from src.features import build_preprocessor


def test_preprocessor_handles_expected_schema():
    frame = pd.DataFrame(
        {
            "tenure_months": [12, 24],
            "monthly_charges": [55.0, 90.0],
            "support_calls": [1, 3],
            "contract": ["one-year", "month-to-month"],
            "auto_pay": [1, 0],
        }
    )
    transformed = build_preprocessor().fit_transform(frame)
    assert transformed.shape[0] == 2
    assert transformed.shape[1] >= 5
