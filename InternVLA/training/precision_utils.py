from collections import Counter
from contextlib import nullcontext
from typing import Iterable

import torch


VALID_MIXED_PRECISIONS = {"bf16", "fp16", "no"}
VALID_DIFFUSION_LOSS_DTYPES = {"fp32", "bf16"}
MAIN_MODULE_NAMES = ("qwen_vl_interface", "dino_encoder", "layer_qformer", "action_model")


def _get_config_value(section, key: str, default):
    if section is None:
        return default
    if hasattr(section, "get"):
        return section.get(key, default)
    return getattr(section, key, default)


def get_mixed_precision(cfg) -> str:
    trainer = getattr(cfg, "trainer", None)
    mixed_precision = str(_get_config_value(trainer, "mixed_precision", "bf16")).lower()
    if mixed_precision not in VALID_MIXED_PRECISIONS:
        raise ValueError("trainer.mixed_precision must be one of {'bf16', 'fp16', 'no'}")
    return mixed_precision


def get_diffusion_loss_dtype(cfg) -> str:
    trainer = getattr(cfg, "trainer", None)
    loss_dtype = str(_get_config_value(trainer, "diffusion_loss_dtype", "fp32")).lower()
    if loss_dtype not in VALID_DIFFUSION_LOSS_DTYPES:
        raise ValueError("trainer.diffusion_loss_dtype must be one of {'fp32', 'bf16'}")
    return loss_dtype


def get_precision_dtype(mixed_precision: str) -> torch.dtype:
    mixed_precision = str(mixed_precision).lower()
    if mixed_precision == "bf16":
        return torch.bfloat16
    if mixed_precision == "fp16":
        return torch.float16
    if mixed_precision == "no":
        return torch.float32
    raise ValueError("mixed_precision must be one of {'bf16', 'fp16', 'no'}")


def get_autocast_kwargs(mixed_precision: str) -> dict:
    return {
        "enabled": mixed_precision != "no",
        "dtype": get_precision_dtype(mixed_precision),
    }


def autocast_context(mixed_precision: str, device_type: str = "cuda"):
    kwargs = get_autocast_kwargs(mixed_precision)
    if not kwargs["enabled"]:
        return nullcontext()
    return torch.autocast(device_type=device_type, dtype=kwargs["dtype"])


def _iter_parameters(module) -> Iterable[torch.nn.Parameter]:
    if module is None or not hasattr(module, "parameters"):
        return ()
    return module.parameters()


def summarize_module_parameter_dtypes(module) -> dict[str, int]:
    counter = Counter(str(param.dtype) for param in _iter_parameters(module))
    return dict(sorted(counter.items()))


def get_deepspeed_precision_state(accelerator) -> dict[str, bool | None]:
    plugin = getattr(getattr(accelerator, "state", None), "deepspeed_plugin", None)
    config = getattr(plugin, "deepspeed_config", None) or {}
    return {
        "bf16.enabled": config.get("bf16", {}).get("enabled"),
        "fp16.enabled": config.get("fp16", {}).get("enabled"),
    }


def cast_model_to_mixed_precision(model, mixed_precision: str):
    target_dtype = get_precision_dtype(mixed_precision)
    if mixed_precision == "no":
        return model.to(dtype=torch.float32)
    return model.to(dtype=target_dtype)


def assert_deepspeed_precision_matches(expected_mixed_precision: str, accelerator) -> None:
    resolved = str(getattr(accelerator, "mixed_precision", "no")).lower()
    state = get_deepspeed_precision_state(accelerator)
    expected_state = {
        "bf16.enabled": expected_mixed_precision == "bf16",
        "fp16.enabled": expected_mixed_precision == "fp16",
    }
    state_mismatches = []
    for key, expected_value in expected_state.items():
        actual_value = state.get(key)
        if actual_value is not None and actual_value != expected_value:
            state_mismatches.append(f"{key}={actual_value} expected {expected_value}")

    if resolved != expected_mixed_precision or state_mismatches:
        raise RuntimeError(
            f"DeepSpeed precision mismatch: trainer.mixed_precision={expected_mixed_precision}, "
            f"accelerator.mixed_precision={resolved}, deepspeed={state}"
        )


def assert_main_module_dtypes(model, mixed_precision: str) -> dict[str, dict[str, int]]:
    expected_dtype = get_precision_dtype(mixed_precision)
    summaries = {}
    bad_modules = []
    for name in MAIN_MODULE_NAMES:
        module = getattr(model, name, None)
        summary = summarize_module_parameter_dtypes(module)
        summaries[name] = summary
        if module is None:
            bad_modules.append(f"{name}: missing")
            continue
        if mixed_precision == "no":
            continue
        if any(param.dtype != expected_dtype for param in _iter_parameters(module)):
            bad_modules.append(f"{name}: {summary}")
    if bad_modules:
        raise RuntimeError(
            f"Expected main modules to use {expected_dtype} for trainer.mixed_precision={mixed_precision}, "
            f"but found mismatched dtypes: {'; '.join(bad_modules)}"
        )
    return summaries
