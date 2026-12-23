# Explainable AI Decision Audit: SHAP explanations for government decisions

> If an officer cannot say why a district was rated "Critical", the rating will not survive its first challenge.

This is how I would help a department use a predictive model and still own the decision. The example
is groundwater stress rating by district.

`Explainable AI` · `SHAP` · `AI governance` · `Public sector` · `Human-in-the-loop`

![What moves the score](docs/drivers.png)

## The situation
A department has more districts than it can study closely. A model can rank them. But money,
restrictions and public trust follow the ranking, so each result needs reasons, a check and a named
person who decided.

## Questions I would ask before building
1. What decision changes because of this score, and who signs it?
2. Who is affected, and how do they contest it?
3. Which inputs are measured, and which are estimated?
4. How wrong can the score be before it does harm?
5. Who maintains this after the pilot?

## The solution
```mermaid
flowchart LR
  A[District data] --> B[Prediction model]
  B --> C[Reasons for each score]
  C --> D{Flag for a second look?}
  D -- yes --> E[Officer investigates]
  D -- no --> F[Officer reviews]
  E --> G[Decision, reason, name, time]
  F --> G
  G --> H[Audit log]
```

![One decision explained](docs/one-decision.png)

## What the demonstration showed
| Measure | Value |
|---|---|
| Error on 200 unseen districts | 4.74 points |
| R² | 0.86 |
| Strongest factor | water drawn as % of recharge |
| Predictions flagged for a second look | 30 of 60 |

**My reading:** half the list being flagged is the most useful finding. The model's error is as wide
as the margin around each band edge. A department should know that before it attaches consequences
to the bands.

## Using it for governance
| Role | Uses | Accountable for |
|---|---|---|
| District officer | one-district view and reasons | the decision and its written reason |
| Review committee | flagged districts, monthly | overrides and appeals |
| Department head | regional comparison | whether the model stays in use |
| Auditor | decision log and input fingerprint | rebuilding any past decision |

## How to do it better
| Today | Next | Later |
|---|---|---|
| Made-up data | Measured CGWB and India-WRIS figures, with gaps shown | Scheduled refresh with data quality checks |
| One point estimate | A range on every score | Bands set from the real cost of each mistake |
| SHAP values | Stability checks across retraining | Plain-language reasons in local languages |
| Log downloaded as a file | Signed-in reviewers, tamper-evident store | Appeals linked to the original decision |
| Accuracy only | Error compared across regions | Drift alerts and a retirement rule |

## Plan and scope for a 90-day pilot
| Weeks | Work | Exit test |
|---|---|---|
| 1 to 2 | Discovery workshop, decision map, data check | Decision owner named |
| 3 to 6 | Model on real data, back-test on past years | Better than the current method |
| 7 to 10 | Officers use it beside the current process | Reasons understood without help |
| 11 to 13 | Review overrides, decide go or stop | Written decision by the department |

**In scope:** ranking support, reasons, review log. **Out of scope:** automatic restrictions or
penalties, farm-level judgements, replacing field surveys.

**Success looks like:** every rating can be reconstructed, overrides carry reasons, and no action is
taken on a score alone.

| Risk | Response |
|---|---|
| Officers accept every score | Track override rate and sample accepted cases |
| Reasons read as causes | Wording says "the model used", field check before action |
| Data missing for some blocks | Show as unknown, never as safe |

## Run it
    pip install -r requirements.txt
    python run.py                 # dashboard.html and one record per district in reports/
    python charts.py              # the figures above
    python -m unittest discover -s tests

## Limits
Explanations describe the model, not what causes groundwater to fall. Correlated inputs share credit.
SHAP values are computed exactly in `audit.py`, without the `shap` library.

## About this work
I am Prathvi G Bhatti. I work in presales and solution consulting, and my MSc in Machine Learning
and AI had a thesis on explainable AI. This is independent portfolio work built on made-up data. It
is not client work and is not connected to any employer.

[LinkedIn](https://www.linkedin.com/in/prathvibhatti08)

Related: [Decision Audit](https://github.com/poronita/explainable-ai-decision-audit-shap-governance) ·
[Agent Governance Sandbox](https://github.com/poronita/agentic-ai-governance-sandbox-human-approval) ·
[Assessment Toolkit](https://github.com/poronita/responsible-ai-assessment-toolkit-nist-iso42001)
