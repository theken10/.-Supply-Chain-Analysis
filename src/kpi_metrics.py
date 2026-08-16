"""
kpi_metrics.py
--------------
Computes standard supply-chain / operations KPIs from the cleaned
dataset: on-time delivery rate, average shipping delay, profit margin
by category, order fulfillment rate, and sales/profit concentration
by region -- the kind of numbers an ops or supply-chain analyst would
report to leadership.

Run:
    python src/kpi_metrics.py
"""

import os

import pandas as pd

from data_preprocessing import load_clean_data

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "..", "outputs")


def on_time_delivery_rate(df: pd.DataFrame) -> float:
    return 1 - df["Late_delivery_risk"].mean()


def fulfillment_rate(df: pd.DataFrame) -> float:
    fulfilled_statuses = {"COMPLETE", "CLOSED"}
    return df["Order Status"].isin(fulfilled_statuses).mean()


def avg_shipping_delay(df: pd.DataFrame) -> float:
    return df["shipping_delay_days"].mean()


def category_profitability(df: pd.DataFrame, top_n: int = 10) -> pd.DataFrame:
    summary = (
        df.groupby("Category Name")
        .agg(
            total_sales=("Sales", "sum"),
            total_profit=("Order Profit Per Order", "sum"),
            avg_margin_pct=("profit_margin_pct", "mean"),
            order_count=("Order Id", "nunique"),
        )
        .sort_values("total_profit", ascending=False)
    )
    return summary.head(top_n)


def region_performance(df: pd.DataFrame) -> pd.DataFrame:
    summary = (
        df.groupby("Order Region")
        .agg(
            total_sales=("Sales", "sum"),
            total_profit=("Order Profit Per Order", "sum"),
            late_delivery_rate=("Late_delivery_risk", "mean"),
            order_count=("Order Id", "nunique"),
        )
        .sort_values("total_sales", ascending=False)
    )
    return summary


def shipping_mode_performance(df: pd.DataFrame) -> pd.DataFrame:
    summary = (
        df.groupby("Shipping Mode")
        .agg(
            avg_scheduled_days=("Days for shipment (scheduled)", "mean"),
            late_delivery_rate=("Late_delivery_risk", "mean"),
            order_count=("Order Id", "nunique"),
        )
        .sort_values("order_count", ascending=False)
    )
    return summary


def monthly_trend(df: pd.DataFrame) -> pd.DataFrame:
    summary = (
        df.groupby("order_month")
        .agg(total_sales=("Sales", "sum"), total_profit=("Order Profit Per Order", "sum"))
        .sort_index()
    )
    return summary


def build_kpi_report():
    df = load_clean_data()
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    report_lines = []
    report_lines.append("=== Supply Chain KPI Report ===\n")
    report_lines.append(f"Total orders analyzed: {df['Order Id'].nunique():,}")
    report_lines.append(f"Total order lines: {len(df):,}")
    report_lines.append(f"On-time delivery rate: {on_time_delivery_rate(df):.2%}")
    report_lines.append(f"Order fulfillment rate: {fulfillment_rate(df):.2%}")
    report_lines.append(f"Average shipping delay vs. schedule: {avg_shipping_delay(df):.2f} days")
    report_lines.append(f"Total sales: ${df['Sales'].sum():,.0f}")
    report_lines.append(f"Total profit: ${df['Order Profit Per Order'].sum():,.0f}")
    report_lines.append("")

    cat = category_profitability(df)
    report_lines.append("--- Top 10 categories by profit ---")
    report_lines.append(cat.to_string())
    report_lines.append("")

    region = region_performance(df)
    report_lines.append("--- Performance by region ---")
    report_lines.append(region.to_string())
    report_lines.append("")

    ship = shipping_mode_performance(df)
    report_lines.append("--- Performance by shipping mode ---")
    report_lines.append(ship.to_string())

    report_text = "\n".join(report_lines)
    print(report_text)

    with open(os.path.join(OUTPUT_DIR, "kpi_report.txt"), "w") as f:
        f.write(report_text)

    cat.to_csv(os.path.join(OUTPUT_DIR, "category_profitability.csv"))
    region.to_csv(os.path.join(OUTPUT_DIR, "region_performance.csv"))
    ship.to_csv(os.path.join(OUTPUT_DIR, "shipping_mode_performance.csv"))
    monthly_trend(df).to_csv(os.path.join(OUTPUT_DIR, "monthly_trend.csv"))

    print(f"\nSaved KPI report and CSVs to {OUTPUT_DIR}")


if __name__ == "__main__":
    build_kpi_report()
