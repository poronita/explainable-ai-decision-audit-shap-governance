"""Train, explain and write the dashboard.  Usage: python run.py"""
import json
from pathlib import Path

import numpy as np

from audit import FEATURES, build_records, evaluate, make_districts, train

HERE = Path(__file__).parent


def summarise(records):
    names = list(FEATURES)
    overall = {f: round(float(np.mean([abs(r["contributions"][f]) for r in records])), 2)
               for f in names}
    regions = {}
    for region in sorted({r["region"] for r in records}):
        rows = [r for r in records if r["region"] == region]
        push = {f: float(np.mean([r["contributions"][f] for r in rows])) for f in names}
        top = max(push, key=lambda f: abs(push[f]))
        regions[region] = {
            "districts": len(rows),
            "mean_score": round(float(np.mean([r["score"] for r in rows])), 1),
            "critical": sum(r["band"] == "Critical" for r in rows),
            "main_driver": FEATURES[top],
            "driver_effect": round(push[top], 1),
        }
    return overall, regions


def write_reports(records, metrics):
    out = HERE / "reports"
    out.mkdir(exist_ok=True)
    for r in records:
        lines = [
            f"# Decision record: {r['district']} ({r['region']})", "",
            f"**Predicted stress score:** {r['score']} ({r['band']})  ",
            f"**Input fingerprint:** `{r['input_hash']}`  ",
            f"**Model error on unseen data:** about {metrics['mae']} points", "",
            "## Main reasons", *[f"- {t}" for t in r["top_reasons"]], "",
            "## Before acting",
            *[f"- Check: {t}" for t in (r["review"] or ["no automatic flag raised"])], "",
            "## Reviewer", "- Decision (accept / change / reject):", "- Reason:", "- Name and date:", "",
            "These reasons describe how the model behaved. They are not proof of cause.",
        ]
        name = r["district"].lower().replace(" ", "-")
        (out / f"{name}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    train_data = make_districts(700, seed=1)
    test_data = make_districts(200, seed=2)
    audit_data = make_districts(60, seed=3)
    model = train(train_data)
    metrics = evaluate(model, test_data)
    records = build_records(model, train_data, audit_data)
    overall, regions = summarise(records)
    payload = {"features": FEATURES, "metrics": metrics, "records": records,
               "overall": overall, "regions": regions}
    page = (HERE / "template.html").read_text(encoding="utf-8")
    (HERE / "dashboard.html").write_text(
        page.replace("__DATA__", json.dumps(payload)), encoding="utf-8")
    write_reports(records, metrics)
    print(metrics)
    print("overall:", overall)
    for name, info in regions.items():
        print(name, info)
    print("flagged for review:", sum(bool(r["review"]) for r in records), "of", len(records))


if __name__ == "__main__":
    main()
