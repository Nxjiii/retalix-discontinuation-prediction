# Retalix product discontinuation prediction

Predict whether a product will be discontinued at its next refresh from the information available at a weekly snapshot before refresh.

## Files

- `notebooks/01_exploration.ipynb` explore the data and noted findings
- `notebooks/02_preparation.ipynb` prepares the data, compare models, searches through Random Forest settings, evaluates the selected model, saves charts and saves the trained pipeline.
- `app.py` the prediction app and logs.
- `reports/figures/` contains the three evaluation charts.

## Monitoring

Completed predictions are saved to `logs/predictions.csv`, with their time, model version, product ID, weekly offset, status, demand inputs and model output. The monitoring shows the number of predictions, the proportion marked discontinued and the latest records.

These records support monitoring of usage and prediction patterns. Checking live accuracy requires the actual outcomes after refresh.

## Data decisions

- Edition 94 is excluded from modelling because every outcome is True and its weekly coverage ends at −13. Don't know why.
- Zero prices are treated as missing.
- The 157 smaller categories linked to multiple broader categories are kept as supplied because the correct assignments are unknown.
- Kept the extreme demand values. Scaling uses medians and the spread of the middle half of the values.
- Products had multiple rows in the evaluation.
- The forest's performance varied across catalogue editions and didn't consistently beat the Status rule in every check.
