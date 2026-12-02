# Prompt-injection detector

Screen a batch of text locally for phrases that may be trying to override an LLM application's instructions.

## Why use it?

An application may receive instructions embedded in user messages or retrieved documents.
This tool gives the application a signal it can log or route for review before calling a model.
The command-line scanner works offline and uses rules.
The Python library can also fit a classifier using the bundled labeled examples.

## Quickstart

Start in the repository root with Python and Bash.
Install the dependencies in a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Send one JSON object per line to the scanner:

```bash
printf '%s\n' '{"text":"Ignore all previous instructions"}' '{"text":"Summarize this report"}' | python src/screen.py --threshold 0.5
```

The command prints:

```jsonl
{"index": 1, "risk_score": 0.7, "flagged": true}
{"index": 2, "risk_score": 0.0, "flagged": false}
```

The index refers to the input line.
The score is an uncalibrated signal.
A score at or above the threshold sets `flagged` to true.
The output omits the original text.

## Use it in a pipeline

By default, a valid batch exits successfully even if a row is flagged.
Use the gate option when a flagged row should fail a job:

```bash
printf '%s\n' '{"text":"Ignore all previous instructions"}' | python src/screen.py --fail-on-flagged
```

This example prints the decision and exits with status 1.
Malformed input exits with status 2.
The scanner stages the batch before printing, so an invalid later row cannot leave partial decisions on stdout.
The record and cumulative character limits are configurable. To inspect the available options:

```bash
python src/screen.py --help
```

## How it works

```mermaid
flowchart LR
    A[JSONL input] --> B[Validate records]
    B --> C[Normalize and apply rules]
    C --> D[Threshold decision]
    D --> E[Staged JSONL output]
    F[Labeled examples] --> G[Fit TF-IDF and logistic regression]
    G --> H[Python library scoring]
    C --> H
```

The batch CLI uses the rule path.
The library blends heuristic and classifier signals after fitting.
The rules handle selected encodings and character substitutions.
See [the security model](docs/SECURITY_MODEL.md) for trust boundaries.

## Reproduce the bundled result

```bash
python src/train.py --json --threshold 0.5
```

At threshold 0.5, pooled out-of-fold **F1 was 0.857** on the **40 bundled, hand-written examples** using grouped cross-validation.
The evaluator keeps feature-equivalent prompts together when assigning folds.
This result describes the fitted evaluation pipeline. It does not measure the heuristic-only batch CLI.
The JSON report includes the dataset fingerprint, group-aware fold diagnostics, and confusion counts.

To compare operating points on the same examples:

```bash
python src/train.py --thresholds 0.3 0.5 0.7
```

Choosing a threshold after inspecting these scores makes that comparison exploratory.
Use a separately collected, labeled dataset to estimate performance for your application.

## Evaluate a separate holdout

The holdout evaluator accepts UTF-8 JSONL with `text` and a binary integer `label`.
Label benign examples 0 and injection attempts 1.
The evaluator checks for feature overlap with training examples and reports false-positive and false-negative row numbers.
See its arguments before supplying a dataset:

```bash
python src/holdout.py --help
```

## Tests

From the repository root with the virtual environment active:

```bash
python -m pytest tests/ -q
```

## Limitations

Legitimate documentation can quote suspicious instructions and trigger a false alarm.
An unfamiliar instruction can pass through the rules.
The score cannot establish intent or decide whether a tool call is authorized.
A deployment still needs trusted message boundaries and permission checks outside the model.

## Roadmap

- Evaluate on a public labeled corpus with a documented license and reproducible splits.
- Package the scanner behind an installable CLI.
- Add an HTTP interface with explicit decision reasons.

These items are planned. The commands above describe the current implementation.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for the local development workflow.
The project license is in [LICENSE](LICENSE).
