"""Create a fully synthetic Lassa dataset so the app can be tried without patient data.

Every row is generated from the made-up probabilities below. No real records are
used, so scores obtained on this file say nothing about clinical performance.
"""
from pathlib import Path

import numpy as np
import pandas as pd

# symptom: (probability if negative, probability if positive) - illustrative values
SYMPTOMS = {
    "fever": (0.70, 0.92), "headache": (0.50, 0.62), "vomiting": (0.30, 0.48),
    "sore_throat": (0.20, 0.42), "abdominal_pain": (0.32, 0.46), "diarrhea": (0.22, 0.34),
    "cough": (0.25, 0.33), "myalgia": (0.30, 0.42), "conjunctivitis": (0.06, 0.16),
    "edema": (0.03, 0.11), "hemorrhage_signs": (0.05, 0.20), "fatigue": (0.45, 0.60),
}


def make(n: int = 1000, positive_rate: float = 0.35, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    positive = rng.random(n) < positive_rate
    data = {"case_id": np.arange(1, n + 1), "age": rng.integers(1, 85, n), "sex": rng.integers(0, 2, n)}
    for name, (neg, pos) in SYMPTOMS.items():
        data[name] = (rng.random(n) < np.where(positive, pos, neg)).astype(int)
    data["lassa_positive"] = positive.astype(int)
    return pd.DataFrame(data)


if __name__ == "__main__":
    out = Path(__file__).parent / "sample_data" / "synthetic_lassa.csv"
    make().to_csv(out, index=False)
    print(f"Wrote {out}")
