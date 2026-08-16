# Project Architecture

The project follows a simple analytics pipeline:

Raw Data -> Cleaning -> Feature Engineering -> KPI Analysis -> EDA -> ML Prediction

- src/download_data.py: obtains the full source dataset.
- src/data_preprocessing.py: removes PII/redundant fields, parses dates and engineers features.
- src/kpi_metrics.py: produces operational supply-chain KPIs.
- src/eda.py: generates exploratory visualizations.
- src/late_delivery_prediction.py: trains and evaluates the late-delivery classifier.
