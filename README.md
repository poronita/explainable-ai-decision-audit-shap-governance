![Explainable AI Decision Audit](docs/banner.png)

![licence](https://img.shields.io/badge/licence-MIT-blue) ![code](https://img.shields.io/badge/code-Python_and_JavaScript-1f8a8a) ![data](https://img.shields.io/badge/data-made_up-b7791f) ![app](https://img.shields.io/badge/app-runs_in_browser-1f8a5b)

# Explainable AI Decision Audit: SHAP explanations for government decisions

> If an officer cannot say why a district was rated "Critical", the rating will not survive its first challenge.

This is how I would help a department use a predictive model and still own the decision. The example
is groundwater stress rating by district.

`Explainable AI` · `SHAP` · `AI governance` · `Public sector` · `Human-in-the-loop`

![What moves the score](docs/drivers.png)

**[Open the live app](https://poronita.github.io/explainable-ai-decision-audit-shap-governance/)** · nothing to install, nothing sent to a server.

![Headline numbers](docs/numbers.png)

## Contents
- [Try it live](#try-it-live)
- [The situation](#the-situation)
- [The solution](#the-solution)
- [The proof](#the-proof)
- [Using it for governance](#using-it-for-governance)
- [How to do it better](#how-to-do-it-better)
- [How it works](#how-it-works)
- [Run it](#run-it)
- [Limits](#limits)
- [What is in the box](#what-is-in-the-box)
- [About this work](#about-this-work)

## Try it live
Move eight sliders, see the score and its reasons, read the model statistics, score your own CSV file and keep a decision log.

**Try a district**

![Try a district](docs/app-try.png)

**The statistics**

![The statistics](docs/app-stats.png)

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

## The proof
Every number below is produced by `analysis.py` and shown again in the app.

| Check | Result |
|---|---|
| Average error, 200 unseen districts | 4.74 points (95% bootstrap interval 4.27 to 5.24) |
| R² | 0.86 |
| 90% range around a score (split from out-of-fold errors) | ±9.6 points; held 88% of the time |
| District placed in the right band | 82% |

| Model, five-fold cross-validation | Error (MAE) | R² |
|---|---|---|
| Random forest | 4.57 | 0.866 |
| **Linear regression** | **3.23** | **0.936** |
| Guess the average | 12.78 | -0.006 |

**What I learned:** the simpler model wins on this data. I would tell a department that before they
paid for complexity. The forest stays here to show how a harder-to-read model can still be audited.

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
| Made-up data | Measured official groundwater records, with gaps shown | Scheduled refresh with data quality checks |
| A 90% range on every score | Ranges that adapt to each district | Bands set from the real cost of each mistake |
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

## How it works
1. `audit.py` makes the synthetic districts, trains the forest and computes exact Shapley values over all 256 input subsets.
2. `analysis.py` runs cross-validation, bootstrap intervals, permutation importance, region and band checks, then exports the model to `docs/data.js`.
3. `docs/engine.js` runs the same model in the browser. A test checks that browser and Python give the same scores.

## Run it
    pip install -r requirements.txt
    python run.py                 # dashboard.html and one record per district in reports/
    python analysis.py            # statistics and the web app data
    python charts.py              # figures
    python -m unittest discover -s tests
    node --test tests/app.test.js

## Limits
Explanations describe the model, not what causes groundwater to fall. Correlated inputs share credit.
SHAP values are computed exactly in `audit.py`, without the `shap` library.

## What is in the box
| Path | What it holds |
|---|---|
| `audit.py` | model, explanations, review flags |
| `analysis.py` | statistics and model export |
| `run.py` | records and reports |
| `docs/` | the web app |
| `tests/` | Python and JavaScript tests |

## About this work
I am Prathvi G Bhatti. I work in presales and solution consulting, and my MSc in Machine Learning
and AI had a thesis on explainable AI. This is independent portfolio work built on made-up data. It
is not client work and is not connected to any employer.

[LinkedIn](https://www.linkedin.com/in/prathvibhatti08)

Related: [Decision Audit](https://github.com/poronita/explainable-ai-decision-audit-shap-governance) ·
[Agent Governance Sandbox](https://github.com/poronita/agentic-ai-governance-sandbox-human-approval) ·
[Assessment Toolkit](https://github.com/poronita/responsible-ai-assessment-toolkit-nist-iso42001)
