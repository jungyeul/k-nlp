"""Summarize available native comparisons and select by development accuracy."""

import argparse
import json
from pathlib import Path

PLANNED = {"sejong": ("stanza",), "penn": ("kanana", "stanza"), "kaist": ("kanana", "stanza")}


def normalize(metrics):
    return {"segmentation_f1": metrics["segmentation_f1"],
            "exact_full_analysis": metrics.get("exact_full_analysis", metrics.get("eojeol_joint_accuracy")),
            "restoration_exact": metrics.get("restoration_exact", metrics.get("predicted_restoration_exact")),
            "restoration_coverage": metrics.get("restoration_coverage", metrics.get("predicted_restoration_coverage"))}


def summarize(results, data):
    rows = []
    comparisons = {}
    for scheme, planned in PLANNED.items():
        reference = results / f"{scheme}-test.json"
        if reference.exists():
            r = json.loads(reference.read_text())
            rows.append({"scheme": scheme, "backend": "rules", "metrics": normalize(r["metrics"])})
        devs = {}
        ready = []
        for backend in planned:
            test = results / f"{scheme}-{backend}-test.json"
            dev = results / f"{scheme}-{backend}-dev.json"
            if test.exists():
                report = json.loads(test.read_text())
                rows.append({"scheme": scheme, "backend": backend, "metrics": normalize(report["metrics"])})
            if test.exists() and dev.exists():
                devs[backend] = normalize(json.loads(dev.read_text())["metrics"])
                ready.append(backend)
        complete = set(ready) == set(planned)
        recommendation = None
        if complete:
            baseline = data / scheme / "dev.symbolic.json"
            if baseline.exists():
                devs["rules"] = normalize(json.loads(baseline.read_text())["metrics"])
            recommendation = max(devs, key=lambda b: (devs[b]["exact_full_analysis"], devs[b]["segmentation_f1"]))
        comparisons[scheme] = {"complete": complete, "pending": [b for b in planned if b not in ready],
                               "recommended_backend": recommendation, "development_metrics": devs}
    report = {"selection": "development exact full analysis; segmentation F1 breaks ties", "comparisons": comparisons, "test_results": rows}
    (results / "native-comparison.json").write_text(json.dumps(report, indent=2) + "\n")
    table = ["| Tagset | Backend | Segmentation F1 | Exact full analysis | Restoration | Coverage |", "|---|---|---:|---:|---:|---:|"]
    for row in rows:
        m = row["metrics"]
        values = [m[k] for k in ("segmentation_f1", "exact_full_analysis", "restoration_exact", "restoration_coverage")]
        table.append("| " + row["scheme"] + " | " + row["backend"] + " | " + " | ".join("—" if v is None else f"{v:.2%}" for v in values) + " |")
    table += ["", "Recommendations are populated after all planned backends finish and use development results only.", ""]
    (results / "native-comparison.md").write_text("\n".join(table))
    print(json.dumps(comparisons, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--data", type=Path, default=Path(".data/neural"))
    args = parser.parse_args()
    summarize(args.results, args.data)
