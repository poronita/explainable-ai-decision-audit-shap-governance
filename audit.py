"""Model, explanations and audit records for the groundwater stress decision.

The district data is synthetic. To use real figures, load a CSV with the same
columns (plus 'district' and 'region') in place of make_districts().
"""
import hashlib
import json
from itertools import combinations
from math import factorial

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

SEED = 42
REGIONS = ["North", "South", "East", "West"]
FEATURES = {
    "extraction_ratio": "Water drawn as % of recharge",
    "rainfall_departure": "Rainfall against normal (%)",
    "water_level_trend": "Water table fall (m per year)",
    "irrigated_share": "Farm area irrigated by wells (%)",
    "water_hungry_crops": "Area under water-hungry crops (%)",
    "recharge_structures": "Recharge structures per 100 sq km",
    "population_density": "People per sq km",
    "piped_supply": "Households on surface piped supply (%)",
}
BANDS = [(70, "Critical"), (50, "Stressed"), (30, "Watch"), (0, "Stable")]
MARGIN = 4  # scores this close to a band edge go to a person


def make_districts(n, seed=SEED):
    rng = np.random.default_rng(seed)
    region = rng.choice(REGIONS, n)
    dry = np.isin(region, ["North", "West"]).astype(float)
    d = pd.DataFrame({
        "extraction_ratio": np.clip(rng.normal(70 + 25 * dry, 25), 10, 180),
        "rainfall_departure": np.clip(rng.normal(-12 * dry, 18), -60, 45),
        "water_level_trend": np.clip(rng.normal(0.2 + 0.3 * dry, 0.3), -0.5, 1.5),
        "irrigated_share": np.clip(rng.normal(50 + 10 * dry, 18), 5, 95),
        "water_hungry_crops": np.clip(rng.normal(32, 16, n), 0, 80),
        "recharge_structures": np.clip(rng.gamma(3, 5, n), 0, 60),
        "population_density": np.clip(rng.lognormal(5.9, 0.6, n), 50, 2500),
        "piped_supply": np.clip(rng.normal(45, 18, n), 5, 95),
    }).round(2)
    # The "truth" the model has to learn. It is written here so anyone can
    # check the explanations against it.
    score = (
        0.34 * d.extraction_ratio
        - 0.28 * d.rainfall_departure
        + 18 * d.water_level_trend
        + 0.12 * d.irrigated_share
        + 0.14 * d.water_hungry_crops
        - 0.22 * d.recharge_structures
        + 0.003 * d.population_density
        - 0.07 * d.piped_supply
        + rng.normal(0, 4, n)
    )
    d["stress"] = np.clip(score, 0, 100).round(1)
    d["region"] = region
    d["district"] = [f"District {i:03d}" for i in range(1, n + 1)]
    return d


def train(data):
    model = RandomForestRegressor(n_estimators=150, min_samples_leaf=3,
                                  random_state=SEED, n_jobs=1)
    model.fit(data[list(FEATURES)].to_numpy(), data.stress)
    return model


def evaluate(model, data):
    pred = model.predict(data[list(FEATURES)].to_numpy())
    return {"mae": round(float(mean_absolute_error(data.stress, pred)), 2),
            "r2": round(float(r2_score(data.stress, pred)), 3)}


def shapley(model, x, background):
    """Exact SHAP values by walking every subset of features.

    2^8 = 256 subsets is small enough that no sampling or extra library is
    needed. Returns (base value, one contribution per feature).
    """
    m = len(x)
    subsets = [s for k in range(m + 1) for s in combinations(range(m), k)]
    batch = np.repeat(background[None, :, :], len(subsets), axis=0)
    for i, s in enumerate(subsets):
        batch[i][:, list(s)] = x[list(s)]
    value = model.predict(batch.reshape(-1, m)).reshape(len(subsets), -1).mean(axis=1)
    lookup = dict(zip(subsets, value))
    phi = np.zeros(m)
    for j in range(m):
        for s in subsets:
            if j in s:
                continue
            w = factorial(len(s)) * factorial(m - len(s) - 1) / factorial(m)
            phi[j] += w * (lookup[tuple(sorted(s + (j,)))] - lookup[s])
    return float(lookup[()]), phi


def band(score):
    return next(name for floor, name in BANDS if score >= floor)


def review_reasons(row, score, train_data):
    """Why this prediction should not be accepted without a second look."""
    reasons = []
    if any(abs(score - floor) <= MARGIN for floor, _ in BANDS if floor):
        reasons.append("score is close to a band boundary")
    low = train_data[list(FEATURES)].quantile(0.01)
    high = train_data[list(FEATURES)].quantile(0.99)
    odd = [FEATURES[f] for f in FEATURES if not low[f] <= row[f] <= high[f]]
    if odd:
        reasons.append("unusual input: " + ", ".join(odd))
    return reasons


def build_records(model, train_data, audit_data, n_background=80):
    background = train_data[list(FEATURES)].sample(n_background, random_state=SEED).to_numpy()
    records = []
    for _, row in audit_data.iterrows():
        x = row[list(FEATURES)].to_numpy(dtype=float)
        score = float(model.predict(x[None, :])[0])
        base, phi = shapley(model, x, background)
        inputs = {f: float(row[f]) for f in FEATURES}
        order = np.argsort(-np.abs(phi))
        records.append({
            "district": row.district,
            "region": row.region,
            "score": round(score, 1),
            "band": band(score),
            "base": round(base, 2),
            "contributions": {f: round(float(v), 3) for f, v in zip(FEATURES, phi)},
            "inputs": inputs,
            "top_reasons": [
                f"{FEATURES[list(FEATURES)[j]]} {'raises' if phi[j] > 0 else 'lowers'} "
                f"the score by {abs(phi[j]):.1f}" for j in order[:3]],
            "review": review_reasons(row, score, train_data),
            "input_hash": hashlib.sha256(
                json.dumps(inputs, sort_keys=True).encode()).hexdigest()[:12],
        })
    return records
