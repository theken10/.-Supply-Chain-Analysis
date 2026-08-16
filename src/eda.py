"""
eda.py
------
Visual exploratory analysis of the supply chain dataset: sales/profit
trends, category performance, regional patterns, and delivery
performance by shipping mode.

Run (after data_preprocessing.py has built the clean CSV):
    python src/eda.py
"""

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from data_preprocessing import load_clean_data
from kpi_metrics import category_profitability, region_performance, shipping_mode_performance, monthly_trend

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "..", "outputs", "eda")


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    df = load_clean_data()

    # Monthly sales & profit trend
    trend = monthly_trend(df)
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.plot(trend.index, trend["total_sales"], label="Sales", marker="o", markersize=3)
    ax.plot(trend.index, trend["total_profit"], label="Profit", marker="o", markersize=3)
    ax.set_xticks(ax.get_xticks()[::3])
    ax.tick_params(axis="x", rotation=45)
    ax.set_title("Monthly Sales & Profit Trend")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, "monthly_trend.png"), dpi=150)
    plt.close(fig)

    # Top categories by profit
    cat = category_profitability(df, top_n=10)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(cat.index[::-1], cat["total_profit"][::-1], color="#4C72B0")
    ax.set_title("Top 10 Product Categories by Total Profit")
    ax.set_xlabel("Total Profit ($)")
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, "top_categories_profit.png"), dpi=150)
    plt.close(fig)

    # Late delivery rate by shipping mode
    ship = shipping_mode_performance(df)
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.bar(ship.index, ship["late_delivery_rate"], color="#DD8452")
    ax.set_title("Late Delivery Rate by Shipping Mode")
    ax.set_ylabel("Late Delivery Rate")
    ax.tick_params(axis="x", rotation=20)
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, "late_delivery_by_shipping_mode.png"), dpi=150)
    plt.close(fig)

    # Sales by market/region (top 10)
    region = region_performance(df).head(10)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(region.index[::-1], region["total_sales"][::-1], color="#55A868")
    ax.set_title("Top 10 Regions by Total Sales")
    ax.set_xlabel("Total Sales ($)")
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, "top_regions_sales.png"), dpi=150)
    plt.close(fig)

    # Customer segment split
    fig, ax = plt.subplots(figsize=(5, 5))
    df["Customer Segment"].value_counts().plot(kind="pie", ax=ax, autopct="%1.0f%%")
    ax.set_ylabel("")
    ax.set_title("Orders by Customer Segment")
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, "customer_segment_split.png"), dpi=150)
    plt.close(fig)

    # Order Status breakdown
    fig, ax = plt.subplots(figsize=(7, 4.5))
    df["Order Status"].value_counts().plot(kind="bar", ax=ax, color="#8172B2")
    ax.set_title("Order Status Breakdown")
    ax.tick_params(axis="x", rotation=45)
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, "order_status_breakdown.png"), dpi=150)
    plt.close(fig)

    print(f"EDA plots saved to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
