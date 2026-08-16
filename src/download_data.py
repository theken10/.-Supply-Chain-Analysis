"""
download_data.py
-----------------
The full DataCo Supply Chain dataset is ~95MB / 180,519 rows -- too
large to commit to a normal GitHub repo. This script downloads it
directly into data/ so the rest of the pipeline (data_preprocessing.py
onward) can run on the full dataset locally.

The repo ships with data/supply_chain_sample.csv (a 15,000-row random
sample of the *cleaned* data) so you can explore the pipeline without
downloading anything.

Run:
    python src/download_data.py
"""

import os
import urllib.request

RAW_URL = (
    "https://raw.githubusercontent.com/ashishpatel26/"
    "DataCo-SMART-SUPPLY-CHAIN-FOR-BIG-DATA-ANALYSIS/main/DataCoSupplyChainDataset.csv"
)
DEST_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "DataCoSupplyChainDataset.csv")


def main():
    os.makedirs(os.path.dirname(DEST_PATH), exist_ok=True)
    print(f"Downloading full dataset from {RAW_URL} ...")
    urllib.request.urlretrieve(RAW_URL, DEST_PATH)
    size_mb = os.path.getsize(DEST_PATH) / (1024 * 1024)
    print(f"Saved {size_mb:.1f} MB to {DEST_PATH}")
    print("Now run: python src/data_preprocessing.py")


if __name__ == "__main__":
    main()
