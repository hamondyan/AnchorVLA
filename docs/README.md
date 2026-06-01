# Docs Index

This directory is intentionally small. Default context for new work should stay
focused on current code facts, not completed experiment history.

## Default Read Set

Read these first for most work:

```text
docs/current/
```

Then open only task-specific files. Read `docs/archive/anchorvla_traj.md` only
when the task needs the completed AnchorVLA-traj conclusion. Read
`docs/operations.md` only for environment, Slurm, eval, or download issues.

## Directories

- `docs/current/`: current global code facts.
- `docs/archive/`: completed experiment summaries and retained conclusions.
- `docs/operations.md`: operational notes for cluster, eval, environment, and downloads.
- `docs/superpowers/`: specs/plans scratch area used by superpowers skills.

## Current Fact Sources

```text
docs/current/precision_control.md
docs/current/model_loading_optimization.md
docs/current/dinov3_backbone.md
```

## Historical Summaries

```text
docs/archive/anchorvla_traj.md
docs/archive/phase2.md
```

Context rule: do not treat archived experiment designs as current direction.
Promote any reusable conclusion into `docs/current/`, `docs/archive/*.md`, or
AGENTS Memory before using it as next-stage context.
