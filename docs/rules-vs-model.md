# Comparing rules with the saved classifier

The comparison runs fixed phrase rules and a local saved model on identical synthetic tickets. It never trains, downloads a model, publishes, or routes real tickets.

Run from the repository root after installing the project:

```bash
python -m ticket_classifier.compare_baselines --model-dir output/public-sector-ticket-classifier-v1 --test data/test.jsonl --output-dir output/comparison-original
python -m ticket_classifier.compare_baselines --model-dir output/public-sector-ticket-classifier-v1 --test data/challenge.jsonl --output-dir output/comparison-challenge
```

Use a new output directory for each run. Copy the saved model files into the indicated local directory, or pass the actual directory containing them. No model weights are included in this source project.

The original test set has previously been inspected. Challenge examples were written as part of development with expected labels. Neither set is a fresh blinded evaluation. Keep both separate from training if you want to preserve their role as development benchmarks.

## How the rules decide

`rules_baseline.py` contains the phrase list and its version. One matching category gives a suggestion. No matches or matches across multiple categories give `manual_review`. This avoids hiding conflicts behind rule order. It differs from the illustrative first-match if/else on the presentation slide.

## What the report contains

- Overall accuracy across every ticket, counting manual-review outcomes as misses.
- Coverage, the fraction for which the method suggests a category.
- Accuracy when answered, which must be read together with coverage.
- Macro F1 and per-category precision, recall and F1.
- Confusion matrices including the manual-review column.
- Expected category, both suggestions, rule reasons, and top-three model scores for every row.
- SHA-256 hashes of the dataset and inference artifacts.

The model always chooses a category in this comparison. Model-score thresholds and analyst decisions are not simulated. A future review workflow should evaluate both routing quality and review workload.

Inspect `comparison.md` for the readable overview and `comparison.json` for complete metrics. Repeatedly tuning against these examples makes them development data. Create a separate reviewed evaluation set before claiming improved general performance.

The local fine-tuned DistilBERT and the public Hub artifact are distinct versions. Record the hashes and model identity when sharing a result.
