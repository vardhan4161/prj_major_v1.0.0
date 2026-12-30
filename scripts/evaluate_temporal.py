"""Run matched contract cases. Ground truth must come from the input, never the prediction."""

import csv
from pathlib import Path
import sys
import json
import argparse
from collections import Counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from indian_legal_rag.review import Facts, review, evidence


def evaluate(cases):
    for c in cases:
        facts = Facts.model_validate(c["facts"])
        for use_dates in [False, True]:
            rows = review(c["text"], facts, temporal=use_dates)
            issues = [
                i for r in rows for i in r["issues"] if i["topic"] == "Enforcement restrictions"
            ]
            if len(issues) != 1:
                raise ValueError(f"{c['id']} must have one target restriction")
            actual = issues[0]
            v = actual["version"]
            expected = c["version"]
            got = v["id"] if v else None
            resolved = actual["status"] != "Review"
            expected_resolved = c["status"] != "Review"
            yield dict(
                case=c["id"],
                method="dated" if use_dates else "latest",
                expected=expected,
                predicted=got,
                known=int(bool(expected)),
                correct=int(bool(expected) and got == expected),
                cited=int(bool(v)),
                supported=int(
                    bool(evidence(rows)) and got == expected and actual["status"] == c["status"]
                ),
                incomplete=int(not expected_resolved),
                unsupported=int(not expected_resolved and resolved),
                answerable=int(expected_resolved),
                withheld=int(expected_resolved and not resolved),
                status=actual["status"],
                expected_status=c["status"],
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, default=Path("data/legal/evaluation.json"))
    parser.add_argument("--output", type=Path, default=Path("outputs/temporal.csv"))
    args = parser.parse_args()
    results = list(evaluate(json.loads(args.cases.read_text())))
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)
    for method in ("latest", "dated"):
        totals = Counter()
        for r in results:
            if r["method"] == method:
                totals.update({k: v for k, v in r.items() if isinstance(v, int)})
        print(method, dict(totals))


if __name__ == "__main__":
    main()
