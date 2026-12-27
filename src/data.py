"""Synthetic customer churn data (no external download needed)."""
import numpy as np
import pandas as pd

FEATURES = ["tenure_months", "monthly_charges", "support_tickets", "contract_months"]


def make_data(n: int = 5000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "tenure_months": rng.integers(1, 73, n),
        "monthly_charges": rng.uniform(20, 120, n).round(2),
        "support_tickets": rng.poisson(1.5, n),
        "contract_months": rng.choice([1, 12, 24], n, p=[0.5, 0.3, 0.2]),
    })
    score = (-0.04 * df.tenure_months + 0.025 * df.monthly_charges
             + 0.45 * df.support_tickets - 0.09 * df.contract_months - 0.5)
    df["churn"] = (rng.random(n) < 1 / (1 + np.exp(-score))).astype(int)
    return df
