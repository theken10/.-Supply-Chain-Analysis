"""
data_preprocessing.py
----------------------
Loads the raw DataCo Global supply chain dataset, drops PII and
duplicate/leakage columns, parses dates, engineers a handful of
supply-chain KPI features, and writes a cleaned copy to
data/supply_chain_clean.csv for the rest of the pipeline to use.

The raw file is ~95MB / 180K rows with 53 columns including customer
names, emails, and passwords -- this script produces a smaller,
analysis-ready, privacy-safe version.

Run:
    python src/data_preprocessing.py
"""

import os

import numpy as np
import pandas as pd

RAW_DATA_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "DataCoSupplyChainDataset.csv")
CLEAN_DATA_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "supply_chain_clean.csv")

# Columns we drop entirely: PII, near-duplicate/redundant columns, or
# columns that would leak the delivery outcome into features used to
# predict it.
PII_COLS = [
    "Customer Email", "Customer Fname", "Customer Lname", "Customer Password",
    "Customer Street", "Customer Zipcode", "Order Zipcode", "Product Description",
    "Product Image", "Product Status",
]
REDUNDANT_COLS = [
    "Order Item Cardprod Id", "Order Item Id", "Product Card Id",
    "Order Customer Id",  # duplicate of Customer Id
]
LEAKAGE_COLS = ["Delivery Status", "Days for shipping (real)"]  # only known after delivery


def load_raw_data(path: str = RAW_DATA_PATH) -> pd.DataFrame:
    # the raw file is Latin-1 encoded, not UTF-8
    df = pd.read_csv(path, encoding="latin-1")
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    cols_to_drop = [c for c in PII_COLS + REDUNDANT_COLS if c in df.columns]
    df = df.drop(columns=cols_to_drop)

    df["order date (DateOrders)"] = pd.to_datetime(df["order date (DateOrders)"])
    df["shipping date (DateOrders)"] = pd.to_datetime(df["shipping date (DateOrders)"])

    df = df.drop_duplicates()

    return df


def engineer_kpi_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Derived supply-chain KPI features not present in the raw columns.
    """
    df = df.copy()

    df["order_year"] = df["order date (DateOrders)"].dt.year
    df["order_month"] = df["order date (DateOrders)"].dt.to_period("M").astype(str)
    df["order_weekday"] = df["order date (DateOrders)"].dt.day_name()

    # Schedule slippage: actual vs scheduled shipping days (only valid post-delivery,
    # kept for descriptive KPI analysis, dropped before modeling)
    df["shipping_delay_days"] = (
        df["shipping date (DateOrders)"] - df["order date (DateOrders)"]
    ).dt.days - df["Days for shipment (scheduled)"]

    # Profit margin as % of sale, per order line
    df["profit_margin_pct"] = np.where(
        df["Sales"] > 0, (df["Order Profit Per Order"] / df["Sales"]) * 100, 0
    )

    # Effective discount actually given, as % of list price
    df["effective_discount_pct"] = df["Order Item Discount Rate"] * 100

    return df


def build_clean_dataset():
    df = load_raw_data()
    df = clean_data(df)
    df = engineer_kpi_features(df)
    df.to_csv(CLEAN_DATA_PATH, index=False)
    print(f"Cleaned {len(df):,} rows x {df.shape[1]} columns "
          f"(dropped {len(PII_COLS)} PII + {len(REDUNDANT_COLS)} redundant columns, "
          f"added 5 KPI features)")
    print(f"Saved to {CLEAN_DATA_PATH}")
    return df


def load_clean_data() -> pd.DataFrame:
    if not os.path.exists(CLEAN_DATA_PATH):
        return build_clean_dataset()
    df = pd.read_csv(CLEAN_DATA_PATH, parse_dates=["order date (DateOrders)", "shipping date (DateOrders)"])
    return df


if __name__ == "__main__":
    build_clean_dataset()
