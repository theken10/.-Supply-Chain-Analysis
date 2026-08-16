# Leakage Controls

The prediction pipeline deliberately excludes post-delivery information such as:
- Delivery Status
- actual shipping duration
- engineered shipping_delay_days

Only information available around order time is used for the predictive model.
