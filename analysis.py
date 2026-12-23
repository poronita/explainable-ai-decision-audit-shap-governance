"""Statistics behind the web app, and the export of the model to the browser.

Usage: python analysis.py      (writes docs/data.js)
"""
import json
from pathlib import Path

import numpy as np
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold

from audit import BANDS, FEATURES, MARGIN, SEED, band, make_districts, train

HERE = Path(__file__).parent
NAMES = list(FEATURES)


def mae(a, b):
    return float(np.mean(np.abs(a - b)))


def r2(a, b):
    return float(1 - np.sum((a - b) ** 2) / np.sum((a - a.mean()) ** 2))


def cross_validate(data, folds=5):
    """Scores for the forest and two simpler rivals, plus out-of-fold errors."""
    X, y = data[NAMES].to_numpy(), data.stress.to_numpy()
    scores = {"Random forest": [], "Linear regression": [], "Guess the average": []}
    residuals = []
    for tr, te in KFold(folds, shuffle=True, random_state=SEED).split(X):
        forest = train(data.iloc[tr]).predict(X[te])
        linear = LinearRegression().fit(X[tr], y[tr]).predict(X[te])
        flat = np.full(len(te), y[tr].mean())
        for key, pred in zip(scores, (forest, linear, flat)):
            scores[key].append((mae(y[te], pred), r2(y[te], pred)))
        residuals.extend(np.abs(y[te] - forest))
    table = [{"model": k, "mae": round(float(np.mean([m for m, _ in v])), 2),
              "mae_sd": round(float(np.std([m for m, _ in v])), 2),
              "r2": round(float(np.mean([r for _, r in v])), 3)} for k, v in scores.items()]
    return table, np.array(residuals)


def bootstrap_ci(errors, n=2000):
    rng = np.random.default_rng(SEED)
    means = [rng.choice(errors, len(errors)).mean() for _ in range(n)]
    return [round(float(q), 2) for q in np.percentile(means, [2.5, 97.5])]


def export_forest(model):
    trees = []
    for est in model.estimators_:
        t = est.tree_
        trees.append({"f": t.feature.tolist(), "t": [float(v) for v in t.threshold],
                      "l": t.children_left.tolist(), "r": t.children_right.tolist(),
                      "v": [round(float(v), 4) for v in t.value[:, 0, 0]]})
    return trees


def main():
    data = make_districts(700, seed=1)
    test = make_districts(200, seed=2)
    model = train(data)
    X_test, y_test = test[NAMES].to_numpy(), test.stress.to_numpy()
    pred = model.predict(X_test)
    errors = np.abs(y_test - pred)

    cv, out_of_fold = cross_validate(data)
    # Conformal half-width: 90% of unseen districts should fall inside it.
    half = float(np.quantile(out_of_fold, 0.9 * (1 + 1 / len(out_of_fold))))
    perm = permutation_importance(model, X_test, y_test, n_repeats=10, random_state=SEED,
                                  scoring="neg_mean_absolute_error")
    labels = [name for _, name in BANDS][::-1]
    confusion = [[int(sum(band(a) == row and band(p) == col for a, p in zip(y_test, pred)))
                  for col in labels] for row in labels]
    regions = []
    for name in sorted(test.region.unique()):
        e = errors[(test.region == name).to_numpy()]
        regions.append({"region": name, "n": len(e), "mae": round(float(e.mean()), 2), "ci": bootstrap_ci(e)})

    sample = test.head(12)[NAMES].to_numpy()
    payload = {
        "features": FEATURES,
        "ranges": {f: [round(float(data[f].min()), 2), round(float(data[f].max()), 2),
                       round(float(data[f].median()), 2)] for f in NAMES},
        "limits": {f: [float(data[f].quantile(0.01)), float(data[f].quantile(0.99))] for f in NAMES},
        "bands": BANDS, "margin": MARGIN,
        "trees": export_forest(model),
        "background": data[NAMES].sample(80, random_state=SEED).to_numpy().round(2).tolist(),
        "districts": make_districts(60, seed=3)[["district", "region"] + NAMES].to_dict("records"),
        "stats": {
            "test_mae": round(float(errors.mean()), 2), "test_mae_ci": bootstrap_ci(errors),
            "test_r2": round(r2(y_test, pred), 3), "cv": cv,
            "half_width": round(half, 2),
            "coverage": round(float(np.mean(errors <= half)), 3),
            "scatter": [[round(float(a), 1), round(float(p), 1)] for a, p in zip(y_test, pred)],
            "residuals": [round(float(v), 2) for v in y_test - pred],
            "permutation": [[FEATURES[f], round(float(m), 2), round(float(s), 2)]
                            for f, m, s in zip(NAMES, perm.importances_mean, perm.importances_std)],
            "correlation": data[NAMES + ["stress"]].corr().round(2).values.tolist(),
            "band_labels": labels, "confusion": confusion,
            "band_accuracy": round(float(np.trace(np.array(confusion)) / len(pred)), 3),
            "regions": regions,
        },
        # Checked by the JavaScript tests so browser and Python agree.
        "parity": {"rows": sample.round(2).tolist(), "scores": model.predict(sample.round(2)).round(3).tolist()},
    }
    (HERE / "docs" / "data.js").write_text("const DATA=" + json.dumps(payload, separators=(",", ":")) + ";\n"
                                           "if(typeof module!=='undefined')module.exports=DATA;\n", encoding="utf-8")
    s = payload["stats"]
    print("test MAE", s["test_mae"], s["test_mae_ci"], "R2", s["test_r2"])
    for row in cv:
        print(row)
    print("interval +/-", s["half_width"], "coverage", s["coverage"], "band accuracy", s["band_accuracy"])


if __name__ == "__main__":
    main()
