# Docs Index

This directory separates current facts from historical records so future work can
start with a clean context.

## Default Read Set

Read these first for most model, training, or experiment-design work:

```text
docs/current/
docs/experiments/<selected_experiment>/README.md
docs/results/README.md
```

Then open only the specific linked files needed for the task.

## Directories

- `docs/current/`: global facts that still affect current code behavior.
- `docs/experiments/anchorvla_traj/`: AnchorVLA-traj design, implementation state, conclusions, and deferred work.
- `docs/experiments/phase2/`: completed Phase2 DiT-DINO condition-injection record. Historical only.
- `docs/results/`: durable result summaries and interpretation after raw outputs were pruned.
- `docs/operations/`: environment, job, node, command, and long operational history. Read only when operational context is needed.
- `docs/superpowers/`: superpowers-generated specs and plans. Treat as draft/workflow artifacts, not default fact sources.

## Current Global Fact Sources

```text
docs/current/precision_control.md
docs/current/model_loading_optimization.md
docs/current/dinov3_backbone.md
```

## Completed Experiment Fact Sources

Open these when the task explicitly needs historical experiment context:

```text
docs/experiments/anchorvla_traj/implementation.md
docs/experiments/anchorvla_traj/anchor_targets.md
docs/experiments/anchorvla_traj/bridge_v2.md
docs/experiments/anchorvla_traj/future_canonical_padding.md
docs/experiments/phase2/README.md
```

## Results

Raw experiment outputs are not kept in the working tree. Final Phase2 and
AnchorVLA LIBERO-Pro summaries are kept in:

```text
docs/results/phase2_anchorvla_summary.md
results/results_index.json
```

## Context Hygiene Rule

Do not treat archived plans, old operation logs, or superpowers specs/plans as
current truth. When an old document contains a useful conclusion, promote the
short conclusion into `docs/current/`, the corresponding experiment directory, or
`docs/results/`.
