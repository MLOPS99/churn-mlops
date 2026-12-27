"""Simple data drift check using the Kolmogorov-Smirnov test."""
from scipy.stats import ks_2samp

from src.data import FEATURES, make_data


def detect_drift(reference, current, threshold: float = 0.1) -> list[str]:
    return [f for f in FEATURES
            if ks_2samp(reference[f], current[f]).statistic > threshold]


if __name__ == "__main__":
    reference = make_data()
    current = make_data(seed=7)
    current["monthly_charges"] *= 1.3  # simulate a price increase
    print("Drifted features:", detect_drift(reference, current))
