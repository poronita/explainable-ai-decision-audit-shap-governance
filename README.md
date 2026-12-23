# Explainable AI Decision Audit: SHAP explanations for government decisions

Can an officer defend a model's score to the person it affects? This project takes one public
decision, rating groundwater stress by district, and gives every prediction a record: the score,
the reasons, what to check, and a place for the reviewer to disagree.

**Status:** demonstration on synthetic district data. It is not a finding about any real place.

## What you get
- `dashboard.html`: open it in a browser. Pick a district, read the reasons, record a decision, download the log.
- `reports/`: one decision record for each of the 60 audited districts.

## Run it
    pip install -r requirements.txt
    python run.py
    python -m unittest discover -s tests

## Results from this run
| Measure | Value |
|---|---|
| Error on 200 unseen districts (MAE) | 4.74 points |
| R² | 0.86 |
| Strongest factor | water drawn as % of recharge (8.0 points on average) |
| Predictions sent for a second look | 30 of 60 |

Half the districts are flagged, mostly because a score within 4 points of a band edge is inside the
model's own error. That is the conversation to have with a department: tighten the model, widen the
bands, or staff the review.

## How explanations are computed
SHAP (Shapley) values, calculated exactly over all 256 feature subsets, so no extra library is needed.
A test checks that base value plus contributions equals the prediction.

## Limits
- Explanations describe the model, not what causes groundwater to fall.
- Correlated inputs share credit, and the split can mislead.
- Real use needs measured data, field validation and an appeal route.
