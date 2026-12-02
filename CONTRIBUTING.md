# Contributing

Run the installation commands in the README in a fresh virtual environment.
Use a branch for your change and run `python -m pytest tests/ -q` before opening a pull request.
For a change to detection behavior, include a regression case and a benign example that should keep its existing decision.
For an evaluation change, describe the dataset, threshold and split strategy, and include the command that produced any reported metrics.
Use synthetic examples or data you have permission to share.
