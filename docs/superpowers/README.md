# Superpowers Workflow Artifacts

This directory is reserved for superpowers-generated specs and plans:

```text
docs/superpowers/specs/
docs/superpowers/plans/
```

Treat these files as workflow artifacts. They can explain how a task was planned
or reviewed, but they are not default project truth.

When a task completes, promote any durable conclusion into one of:

```text
docs/current/
docs/experiments/<experiment>/
docs/results/
AGENTS.md Memory
```

Do not let old specs or plans drive new work unless the user explicitly asks to
resume that plan.
