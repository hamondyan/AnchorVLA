# DINOv3 Transformers Backbone Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a Transformers-only DINOv3 ViT backend that preserves the existing InternVLA DINO encoder interface.

**Architecture:** Keep DINOv2 behavior unchanged and hide DINOv2/DINOv3 differences inside `InternVLA/model/modules/dino_model/dino.py`. `M1.py` reads optional `framework.dino.dino_version` and `framework.dino.image_size`, while downstream QFormer, Anchor Bridge, and DiT routing continue consuming patch-only DINO tokens.

**Tech Stack:** PyTorch, torchvision transforms, Transformers 4.56 `DINOv3ViTModel`, OmegaConf YAML configs, unittest/pytest, Slurm compute-node smoke.

---

### Task 1: DINO Wrapper Unit Tests

**Files:**
- Create: `tests/model/test_dino_loading.py`
- Modify: none

- [ ] **Step 1: Write failing tests for version defaults, DINOv3 patch extraction, and DINOv2 compatibility**

Create tests that monkeypatch heavy model loaders. The DINOv3 fake body must return `last_hidden_state` with one CLS token plus patch tokens; the wrapper must return only patch tokens.

- [ ] **Step 2: Run tests to verify they fail**

Run:

```bash
PYTHONNOUSERSITE=1 /public/home/chenglongyan/apps/miniconda3/envs/libero/bin/python -m pytest tests/model/test_dino_loading.py -q
```

Expected: fail because `get_dino_model()` does not yet accept `dino_version` or `image_size`, and `DINOv3BackBone` does not exist.

### Task 2: Implement Version-Aware DINO Factory

**Files:**
- Modify: `InternVLA/model/modules/dino_model/dino.py`
- Test: `tests/model/test_dino_loading.py`

- [ ] **Step 1: Add shared preprocessing support**

Allow `DINOv2BackBone` to accept `image_size=None`, defaulting to `224`, while preserving current DINOv2 behavior.

- [ ] **Step 2: Add `DINOv3BackBone`**

Use Transformers `DINOv3ViTModel`. For `load_pretrained=True`, call `DINOv3ViTModel.from_pretrained(backbone_name)`. For `load_pretrained=False`, build from `DINOv3ViTConfig`. Always return patch-only tokens and validate the token count from `image_size // patch_size`.

- [ ] **Step 3: Extend `get_dino_model()`**

Accept `dino_version`, `backone_name`, `backbone_name`, `image_size`, and `load_pretrained`. Preserve the misspelled `backone_name` compatibility path.

- [ ] **Step 4: Run DINO tests**

Run the same pytest command and expect all tests in `tests/model/test_dino_loading.py` to pass.

### Task 3: Wire M1 Config Fields

**Files:**
- Modify: `InternVLA/model/framework/M1.py`
- Modify: `tests/model/test_dino_loading.py`

- [ ] **Step 1: Add a lightweight M1 source test**

Assert that `M1.py` passes `dino_version` and `image_size` from `config.framework.dino` into `get_dino_model()`.

- [ ] **Step 2: Run the test and verify failure**

Run:

```bash
PYTHONNOUSERSITE=1 /public/home/chenglongyan/apps/miniconda3/envs/libero/bin/python -m pytest tests/model/test_dino_loading.py -q
```

Expected: the new source test fails before M1 wiring.

- [ ] **Step 3: Update `M1.py` constructor**

Pass `dino_version=getattr(..., "dinov2")` and `image_size=getattr(..., None)` to `get_dino_model()`.

- [ ] **Step 4: Re-run tests**

Expected: DINO tests pass.

### Task 4: Add DINOv3 Experimental Config

**Files:**
- Create: `InternVLA/config/training/anchorvla_traj_libero_4suite_replace_dinov3.yaml`
- Modify: `docs/AnchorVLA-M1/implementation.md`
- Modify: `docs/AnchorVLA-M1/implementation_notes.md`

- [ ] **Step 1: Copy the replace AnchorVLA config**

Create a DINOv3-specific config from `anchorvla_traj_libero_4suite_replace.yaml`, changing only `run_id` and `framework.dino`.

- [ ] **Step 2: Record implementation decisions**

Document that the first backend is Transformers-only, DINOv3 returns patch-only tokens, and DINOv3 configs should be treated as backbone ablations rather than mixed into baseline configs.

### Task 5: Verification

**Files:**
- Modify: none

- [ ] **Step 1: Run local lightweight tests**

Run:

```bash
PYTHONNOUSERSITE=1 /public/home/chenglongyan/apps/miniconda3/envs/libero/bin/python -m pytest tests/model/test_dino_loading.py tests/model/test_qwen_precision.py -q
bash -n scripts/anchorvla/slurm_upgrade_internvla_transformers_456.sbatch
git diff --check
```

- [ ] **Step 2: Add a compute-node DINOv3 smoke script or command**

Submit a Slurm smoke that runs the DINOv3 config for one step in the `internvla-m1` environment. Use compute nodes only.

- [ ] **Step 3: Inspect job result**

Confirm Slurm exit `0:0` and log evidence that DINOv3 wrapper built, action loss computed, and final model saved.

### Task 6: Final Self-Review and Commit

**Files:**
- Modify: `AGENTS.md` if a reusable DINOv3 memory is formed after verification.

- [ ] **Step 1: Review code from first principles**

Check that DINOv2 behavior is unchanged, DINOv3 does not leak CLS/register tokens, downstream routing is untouched, and no fallback/heuristic path hides shape mismatches.

- [ ] **Step 2: Commit relevant files**

Use `git add -f` for files under ignored `tests/` if needed. Do not add untracked `conda`.

- [ ] **Step 3: Report concise outcome**

Summarize files changed, tests run, compute-node job id, and any limitations such as absence of local DINOv3 pretrained weights.
