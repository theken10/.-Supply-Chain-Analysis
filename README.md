# Supply Chain Analytics — DataCo Global

An end-to-end supply chain analytics project: KPI reporting, exploratory
analysis, and a machine learning model that predicts **late delivery risk
before an order ships** — going beyond descriptive reporting into
something operationally actionable.

This project follows the same overall theme as a small supply-chain
analysis project (a 100-row synthetic fashion/beauty startup dataset,
purely descriptive/KPI reporting) but is built independently on a real,
much larger, multi-category dataset (clothing, sports, electronics —
not a single fashion/beauty vertical), and takes the analysis further:
alongside descriptive KPIs, it trains and evaluates a predictive model
for late deliveries using only information genuinely available at order
time, so it could realistically flag at-risk orders before they ship.

| | |
|---|---|
| **Domain** | Retail / Global Supply Chain & Logistics |
| **Dataset** | DataCo Global Supply Chain Dataset |
| **Records** | 180,519 order lines (65,752 unique orders), 2015–2018 |
| **Industry Simulated** | Global e-commerce — clothing, sports, and electronics |
| **Task Type** | KPI reporting + EDA + Late Delivery Risk Prediction (binary classification) |

## Dataset

Source: "DataCo SMART SUPPLY CHAIN FOR BIG DATA ANALYSIS", originally
published on Mendeley Data by Constante, Silva & Pereira (2019), also
mirrored on Kaggle. 53 raw columns covering orders, customers, products,
shipping, and financials across multiple world regions.

**Because the raw file is ~95MB (180,519 rows × 53 columns, including
PII like customer names/emails), this repo does not commit it directly.**
Instead:
- `data/supply_chain_sample.csv` — a 15,000-row random sample of the
  **cleaned, PII-stripped** data, small enough to explore the pipeline
  immediately without downloading anything.
- `src/download_data.py` — downloads the full raw dataset so you can
  run the full pipeline (`data_preprocessing.py` onward) at full scale.

## Project Structure

```
supply-chain-analytics/
├── data/
│   └── supply_chain_sample.csv         # 15K-row cleaned sample (committed)
├── src/
│   ├── download_data.py                # fetches the full 95MB raw dataset
│   ├── data_preprocessing.py           # cleaning, PII removal, KPI feature engineering
│   ├── kpi_metrics.py                  # on-time delivery, fulfillment rate, category/region KPIs
│   ├── eda.py                          # visual exploratory analysis
│   └── late_delivery_prediction.py     # XGBoost model predicting late delivery risk
├── models/                             # saved trained model (generated)
├── outputs/                            # KPI report, plots, model results (generated)
├── requirements.txt
└── README.md
```

## Workflow

1. **Cleaning** (`data_preprocessing.py`) — drop 10 PII columns (email,
   name, password, street address, zip) and 4 redundant/duplicate ID
   columns, parse order/shipping dates, remove exact duplicate rows.
2. **KPI feature engineering** — derive `shipping_delay_days` (actual vs.
   scheduled), `profit_margin_pct`, `effective_discount_pct`, order
   month/weekday.
3. **KPI reporting** (`kpi_metrics.py`) — on-time delivery rate, order
   fulfillment rate, category profitability, regional performance,
   shipping-mode performance, monthly sales/profit trend.
4. **EDA** (`eda.py`) — visualizes all of the above.
5. **Late delivery risk prediction** (`late_delivery_prediction.py`) —
   trains an XGBoost classifier using only features known at order time
   (schedule, price, discount, region, shipping mode, customer segment,
   etc.) — deliberately excluding `Delivery Status` and actual shipping
   days, which are only known *after* the fact, to avoid data leakage.

## Key Findings (full 180,519-row dataset)

- **On-time delivery rate: 45.2%** — more than half of all orders ship late.
- **First Class shipping has the *worst* on-time rate (95.3% late)**,
  worse than Standard Class (38.1% late) — counter-intuitive, and a
  concrete finding worth flagging operationally.
- **Fishing, Cleats, and Camping & Hiking** are the top 3 categories by
  total profit.
- **Western Europe and Central America** generate the most sales and profit.
- The late-delivery prediction model reaches **70.4% accuracy / 0.777
  ROC-AUC** predicting delays before shipment, using only pre-shipment
  information — useful for flagging high-risk orders for expediting.

Full numbers in `outputs/kpi_report.txt` and
`outputs/late_delivery_prediction_report.txt`.

## Setup & Usage

```bash
pip install -r requirements.txt

# Quick start with the included 15K-row sample:
python src/kpi_metrics.py       # note: point at the sample if not running full pipeline
python src/eda.py

# For the full 180K-row dataset:
python src/download_data.py         # downloads the ~95MB raw file
python src/data_preprocessing.py    # cleans it -> data/supply_chain_clean.csv
python src/kpi_metrics.py
python src/eda.py
python src/late_delivery_prediction.py
```

Trained models are saved to `models/`, and reports/plots to `outputs/`
(already populated with results from a full run for reference).

## Notes

- `load_clean_data()` in `data_preprocessing.py` looks for
  `data/supply_chain_clean.csv`; if it isn't there yet it builds it from
  the raw file (so `download_data.py` must be run first).
- PII columns (email, name, password, street address) are dropped before
  any analysis — the cleaned/sample CSVs contain no personal data.
- `Delivery Status` and actual shipping days are excluded from the
  prediction model's features since they're only known after delivery
  — including them would leak the answer into the model.
- Random seed fixed (`random_state=42`) for reproducibility.
