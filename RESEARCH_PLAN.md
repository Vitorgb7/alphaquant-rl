# Research Plan

This project is a research workspace for DDQN + FinRL trading experiments.

## Phase 1: Make the pipeline reproducible

Goal: the same inputs should always produce the same dataset and environment setup.

Tasks:

1. Freeze the experiment window, tickers, indicators, and random seeds in a config file.
2. Keep local caches for raw market data and preprocessed datasets.
3. Log the exact config for every run.

Exit criteria:

1. `--smoke` runs quickly and reproducibly.
2. Full runs can be reproduced from config alone.

## Phase 2: Add train/eval separation

Goal: do not mix data preparation, training, and evaluation in one script.

Tasks:

1. Create a training entry point.
2. Create an evaluation entry point.
3. Use a shared environment builder.

Exit criteria:

1. Train and eval can be run independently.
2. Evaluation can run without retraining.

## Phase 3: Establish baseline metrics

Goal: know if a change is actually better.

Tasks:

1. Add out-of-sample returns.
2. Add max drawdown.
3. Add Sharpe or another risk-adjusted metric.
4. Record benchmark vs agent performance.

Exit criteria:

1. Every run emits comparable metrics.
2. A baseline strategy exists for comparison.

## Phase 4: Run controlled experiments

Goal: answer specific research questions instead of only testing ad hoc ideas.

Suggested experiment families:

1. Different ticker universes.
2. Different time windows.
3. Different reward scaling.
4. Different action spaces or trading costs.
5. Different model architectures or DDQN settings.

Exit criteria:

1. Each experiment has a clear hypothesis.
2. Each experiment has one expected outcome.

## Phase 5: Turn results into a paper-quality workflow

Goal: make the project reviewable by others.

Tasks:

1. Save plots for equity curve, drawdown, and actions.
2. Keep experiment notes with the hypothesis and result.
3. Track the best run and why it won.
4. Document known limitations.

Exit criteria:

1. Another person can repeat the run.
2. Another person can understand the result without reading the code first.
