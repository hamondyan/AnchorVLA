# Results Summary

This file is the compact result record kept after pruning raw experiment outputs from `results/`.

## Keep Policy

- Keep final tables, exact success counts, and paths to reproducible code/config.
- Do not keep raw rollout videos, Slurm logs, transient debug outputs, or duplicated refill directories in the working tree.
- Phase2 is historical and no longer a project focus; keep only its final LIBERO-goal summary.
- AnchorVLA-traj / LIBERO-Pro results are used to motivate the next design phase, not as a direction for more exhaustive ablation.

## Phase2 LIBERO-Goal

Copied before pruning from the final Phase2 LIBERO-goal combined summary.

| Experiment | Step | Episodes | Successes | Success Rate |
| --- | ---: | ---: | ---: | ---: |
| B | 30000 | 500 | 484 | 96.8% |
| B | 40000 | 500 | 470 | 94.0% |
| B | 50000 | 500 | 482 | 96.4% |
| B | 60000 | 500 | 473 | 94.6% |
| B | 70000 | 500 | 484 | 96.8% |
| B | 80000 | 500 | 478 | 95.6% |
| B | 90000 | 500 | 472 | 94.4% |
| B | 100000 | 500 | 472 | 94.4% |
| C | 30000 | 500 | 478 | 95.6% |
| C | 40000 | 500 | 475 | 95.0% |
| C | 50000 | 500 | 478 | 95.6% |
| C | 60000 | 500 | 469 | 93.8% |
| C | 70000 | 500 | 478 | 95.6% |
| C | 80000 | 500 | 481 | 96.2% |
| C | 90000 | 500 | 477 | 95.4% |
| C | 100000 | 500 | 481 | 96.2% |

Phase2 conclusion: DiT-DINO condition injection was completed and should remain historical. Do not add new Phase2 experiments unless explicitly reviving that line of work.

## AnchorVLA LIBERO-Pro

Copied before pruning from the final combined LIBERO-Pro leaderboard.

Rows are task-shard counts on LIBERO-Pro. Complete rows have `200/200` task results and `10000/10000` episodes. Partial rows are not comparable to complete rows.

| Method | Step | Task Results | Episodes | Successes | Success Rate | Complete |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| avla_adaln | 30000 | 200/200 | 10000/10000 | 4178 | 41.78% | yes |
| avla_adaln | 40000 | 200/200 | 10000/10000 | 4124 | 41.24% | yes |
| avla_adaln | 50000 | 100/200 | 5000/10000 | 2110 | 42.20% | no |
| avla_adaln | 60000 | 200/200 | 10000/10000 | 4141 | 41.41% | yes |
| avla_adaln | 70000 | 200/200 | 10000/10000 | 4180 | 41.80% | yes |
| avla_adaln | 80000 | 200/200 | 10000/10000 | 4220 | 42.20% | yes |
| avla_adaln | 90000 | 200/200 | 10000/10000 | 4181 | 41.81% | yes |
| avla_adaln | 100000 | 200/200 | 10000/10000 | 4147 | 41.47% | yes |
| avla_cross_attn | 30000 | 200/200 | 10000/10000 | 4118 | 41.18% | yes |
| avla_cross_attn | 40000 | 200/200 | 10000/10000 | 4137 | 41.37% | yes |
| avla_cross_attn | 50000 | 165/200 | 8250/10000 | 3708 | 44.95% | no |
| avla_cross_attn | 60000 | 165/200 | 8250/10000 | 3634 | 44.05% | no |
| avla_cross_attn | 70000 | 70/200 | 3500/10000 | 1936 | 55.31% | no |
| avla_cross_attn | 80000 | 19/200 | 950/10000 | 749 | 78.84% | no |
| avla_replace | 30000 | 200/200 | 10000/10000 | 3767 | 37.67% | yes |
| avla_replace | 40000 | 200/200 | 10000/10000 | 3820 | 38.20% | yes |
| avla_replace | 50000 | 200/200 | 10000/10000 | 3812 | 38.12% | yes |
| avla_replace | 60000 | 200/200 | 10000/10000 | 3799 | 37.99% | yes |
| avla_replace | 70000 | 200/200 | 10000/10000 | 3855 | 38.55% | yes |
| avla_replace | 80000 | 200/200 | 10000/10000 | 3846 | 38.46% | yes |
| avla_replace | 90000 | 200/200 | 10000/10000 | 3817 | 38.17% | yes |
| avla_replace | 100000 | 200/200 | 10000/10000 | 3835 | 38.35% | yes |
| avla_replace_dinov3 | 30000 | 200/200 | 10000/10000 | 3439 | 34.39% | yes |
| avla_replace_dinov3 | 40000 | 200/200 | 10000/10000 | 3508 | 35.08% | yes |
| avla_replace_dinov3 | 50000 | 200/200 | 10000/10000 | 3549 | 35.49% | yes |
| avla_replace_dinov3 | 60000 | 200/200 | 10000/10000 | 3611 | 36.11% | yes |
| avla_replace_dinov3 | 70000 | 200/200 | 10000/10000 | 3595 | 35.95% | yes |
| avla_replace_dinov3 | 80000 | 154/200 | 7700/10000 | 2931 | 38.06% | no |
| avla_replace_dinov3 | 90000 | 50/200 | 2500/10000 | 949 | 37.96% | no |

Complete-checkpoint summary:

| Method | Complete Ckpts | Micro Average | Best Complete Step | Best Complete Rate |
| --- | ---: | ---: | ---: | ---: |
| avla_adaln | 7 | 41.67% | 80000 | 42.20% |
| avla_cross_attn | 2 | 41.28% | 40000 | 41.37% |
| avla_replace | 8 | 38.19% | 70000 | 38.55% |
| avla_replace_dinov3 | 5 | 35.40% | 60000 | 36.11% |

Interpretation for the next phase:

- `avla_replace` and `avla_replace_dinov3` do not support continuing the current Anchor Bridge design unchanged.
- `avla_replace_dinov3` is worse than DINOv2 replace in complete rows, so DINOv3 is not a simple improvement here.
- `avla_adaln` is the best complete result among this set, but the gain is not strong enough to justify more low-information exhaustive ablations.
- Next phase should revisit Anchor Bridge design rather than only expanding checkpoints or perturbation tables.

## AnchorVLA-Traj Stage Conclusion

AnchorVLA-traj verified the engineering path, not the policy-improvement claim.
The dataloader schema, opt-in state/anchor targets, mask handling, Bridge V2
forward path, training launchers, and LIBERO-Pro eval adapter are usable
infrastructure. The result table above does not show enough gain to justify
continuing the current Contact Anchor Bridge V2 design unchanged.

What the result supports:

- trajectory-derived anchor targets are a workable auxiliary-supervision
  interface, but only as interaction proxies rather than true contact labels;
- action-facing injection should prefer modulation-style designs over hard
  replacement, because `adaln` is the strongest complete result and `replace`
  is consistently weaker;
- DINOv3 is not a simple improvement for this setting;
- the next phase should redesign what the Bridge learns, how it is supervised,
  and how it conditions the action expert.

What the result does not support:

- it does not prove anchor supervision, geometry supervision, or contact-aware
  policy design is useless;
- it does not justify more low-information sweeps over the same Bridge V2
  checkpoints, perturbations, or DINOv3 replace variants;
- it does not establish VGGT-Omega teacher supervision as solved or unnecessary.

## Pruned Raw Outputs

The following raw output classes were removed from the working tree:

- LIBERO-Pro raw per-task rollout directories, debug/smoke runs, scheduler logs, and node timing logs.
- Phase2 LIBERO-goal raw eval/refill directories, videos, Slurm logs, and duplicate summaries.
- AnchorVLA diagnostic outputs, after retaining their reusable conclusions in project docs and AGENTS memory.
