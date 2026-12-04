# Late Delivery Model Validation

The prediction task is to flag orders at risk of late delivery using
information available before shipment. The README describes an XGBoost
classifier and explicitly excludes post-delivery fields from model inputs.

## Leakage review
Before training, verify that no feature reveals the eventual delivery
outcome. In particular, exclude:
- Delivery status or any field derived from the final delivery outcome
- Actual shipping days or actual delivery timestamps
- Shipping delay calculated from actual versus scheduled delivery
- Any post-shipment intervention or fulfillment result

Keep these fields available only for constructing the target or for
post-hoc analysis where appropriate.

## Split strategy
- Prefer a chronological split when the goal is to predict future orders.
- Keep all rows belonging to the same order in one split when multiple
  order lines could otherwise cross train/test boundaries.
- Fit preprocessing and feature transformations on training data only.
- Preserve a final holdout period for one-time evaluation.

## Operational metrics
Report ROC-AUC and PR-AUC, plus precision, recall, and a confusion matrix
at the chosen alert threshold. Since alerts consume operational capacity,
also report the share of orders flagged and the proportion of flagged
orders that are actually late.

## Reproducibility
Record the dataset version, feature list, split dates, random seed, model
parameters, and threshold. Re-evaluate on a later time window before
treating the model as ready for operational use.
