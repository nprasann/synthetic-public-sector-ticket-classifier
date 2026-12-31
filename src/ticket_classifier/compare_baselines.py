"""Compare fixed rules and a saved local model on the same synthetic rows."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from ticket_classifier.data_validate import iter_jsonl, validate_file
from ticket_classifier.labels import LABELS
from ticket_classifier.rules_baseline import MANUAL_REVIEW, RULES_VERSION, classify_rules


def summarize(expected: list[str], predicted: list[str]) -> dict[str, Any]:
    """Include abstentions as misses in overall accuracy and category recall."""
    from sklearn.metrics import classification_report, confusion_matrix, f1_score

    answered = [index for index, label in enumerate(predicted) if label != MANUAL_REVIEW]
    correct = sum(a == b for a, b in zip(expected, predicted, strict=True))
    answered_correct = sum(expected[i] == predicted[i] for i in answered)
    order = [*LABELS, MANUAL_REVIEW]
    return {
        "total": len(expected),
        "correct": correct,
        "accuracy": correct / len(expected),
        "coverage": len(answered) / len(expected),
        "manual_review": len(expected) - len(answered),
        "accuracy_when_answered": answered_correct / len(answered) if answered else None,
        "macro_f1": float(f1_score(expected, predicted, labels=list(LABELS), average="macro", zero_division=0)),
        "per_label": classification_report(expected, predicted, labels=list(LABELS), output_dict=True, zero_division=0),
        "confusion_labels": order,
        "confusion_matrix": confusion_matrix(expected, predicted, labels=order).tolist(),
    }


def fingerprint(directory: Path) -> dict[str, str]:
    """Hash inference artifacts so a report identifies actual local weights."""
    result = {}
    for path in sorted(directory.iterdir()):
        if path.is_file() and (path.suffix == ".safetensors" or path.name in (
            "config.json", "tokenizer.json", "tokenizer_config.json", "vocab.txt", "special_tokens_map.json"
        )):
            digest = hashlib.sha256()
            with path.open("rb") as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(chunk)
            result[path.name] = digest.hexdigest()
    return result


def write_markdown(report: dict[str, Any], path: Path) -> None:
    lines = [
        "# Rules and model comparison", "",
        "Both methods use the same synthetic rows. Manual-review outcomes count as misses in overall accuracy.",
        "These previously inspected examples are a development benchmark, not a fresh independent test.", "",
        "| Method | Correct | Accuracy | Coverage | Manual review | Macro F1 |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for name, metrics in report["metrics"].items():
        lines.append(
            f"| {name} | {metrics['correct']}/{metrics['total']} | {metrics['accuracy']:.1%} "
            f"| {metrics['coverage']:.1%} | {metrics['manual_review']} | {metrics['macro_f1']:.3f} |"
        )
    lines.extend(["", "Full per-label scores, confusion matrices, artifact hashes and row-level decisions are in the JSON report.", ""])
    for index, row in enumerate(report["rows"], 1):
        lines.extend([
            f"## Ticket {index}", "", row["text"], "",
            f"Expected category: {row['expected']}",
            f"Rules: {row['rules_label']} ({row['rules_reason']})",
            f"Model: {row['model_label']} (score {row['model_score']:.4f})", "",
        ])
    path.write_text("\n".join(lines), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--test", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True, help="New report directory; existing reports are not overwritten.")
    args = parser.parse_args(argv)
    errors = validate_file(args.test)
    if errors:
        parser.error("\n".join(error.format() for error in errors))
    records = [record for _, record, _ in iter_jsonl(args.test)]
    if not records:
        parser.error("dataset must contain at least one ticket")
    if not args.model_dir.is_dir():
        parser.error("--model-dir must be an existing local model directory")
    if args.output_dir.exists():
        parser.error("output directory already exists; choose a new report directory")

    from transformers import AutoModelForSequenceClassification, AutoTokenizer, pipeline

    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(args.model_dir, local_files_only=True, use_safetensors=True)
    if set(model.config.id2label.values()) != set(LABELS):
        parser.error("saved model labels do not match the project's six categories")
    classify = pipeline("text-classification", model=model, tokenizer=tokenizer, device=-1)
    rows = []
    for record in records:
        assert record is not None
        rules = classify_rules(record["text"])
        scores = classify(record["text"], top_k=3, truncation=True)
        winner = max(scores, key=lambda item: item["score"])
        rows.append({
            "text": record["text"], "expected": record["label"],
            "rules_label": rules.label, "rules_reason": rules.reason,
            "rules_matches": list(rules.matched_labels),
            "model_label": winner["label"], "model_score": float(winner["score"]),
            "model_top_three": scores,
        })
    expected = [row["expected"] for row in rows]
    report = {
        "schema_version": 1, "rules_version": RULES_VERSION,
        "benchmark_note": "Previously inspected synthetic development benchmark; neither model superiority nor real-world performance is established.",
        "dataset_sha256": hashlib.sha256(args.test.read_bytes()).hexdigest(),
        "model_artifact_sha256": fingerprint(args.model_dir),
        "metrics": {
            name: summarize(expected, [row[key] for row in rows])
            for name, key in (("rules", "rules_label"), ("model", "model_label"))
        },
        "rows": rows,
    }
    args.output_dir.mkdir(parents=True, exist_ok=False)
    (args.output_dir / "comparison.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    write_markdown(report, args.output_dir / "comparison.md")
    print(json.dumps(report["metrics"], indent=2))
    print(f"Reports saved to {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
