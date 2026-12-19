
from pathlib import Path

import pandas as pd
from ucimlrepo import fetch_ucirepo


PROJECT_ROOT = Path(__file__).resolve().parents[2]

RAW_DATA_DIR = PROJECT_ROOT / "ml" / "data" / "raw"
RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)


def download_dataset():

    print("Downloading AI4I 2020 dataset...")

    dataset = fetch_ucirepo(id=601)

    features = dataset.data.features
    targets = dataset.data.targets

    data = pd.concat([features, targets], axis=1)

    output_path = RAW_DATA_DIR / "ai4i2020.csv"
    data.to_csv(output_path, index=False)

    print("\nDataset downloaded successfully!")
    print(f"Rows: {data.shape[0]}")
    print(f"Columns: {data.shape[1]}")
    print(f"Saved to: {output_path}")

    print("\nFirst five records:")
    print(data.head())


if __name__ == "__main__":
    download_dataset()

