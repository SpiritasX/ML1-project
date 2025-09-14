import os
import pandas as pd
from ucimlrepo import fetch_ucirepo

def load_data():
    filepath = "data/heart_failure_clinical_records.csv"

    if os.path.exists(filepath):
        df = pd.read_csv(filepath)
    else:
        dataset = fetch_ucirepo(id=519)
        df = pd.concat([dataset.data.features, dataset.data.targets], axis=1)
        os.makedirs("data", exist_ok=True)
        df.to_csv(filepath, index=False)

    y = df["death_event"]
    X = df.drop(columns=["death_event"])

    return X, y