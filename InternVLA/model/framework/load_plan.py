from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional, Union


COMPLETE_QWEN_RELOAD_MODULES = frozenset({"qwen_vl_interface", "qwen_vl_interface.model"})
COMPLETE_DINO_RELOAD_MODULES = frozenset({"dino_encoder", "dino_encoder.body"})


@dataclass(frozen=True)
class CheckpointLoadPlan:
    skip_qwen_base: bool = False
    skip_dino_base: bool = False
    full_checkpoint: bool = False
    reload_modules: tuple[str, ...] = ()


def parse_reload_modules(reload_modules: Optional[Union[str, Iterable[str]]]) -> tuple[str, ...]:
    if not reload_modules:
        return ()

    raw_modules = reload_modules.split(",") if isinstance(reload_modules, str) else reload_modules

    return tuple(module.strip() for module in raw_modules if module and module.strip())


def build_checkpoint_load_plan(
    pretrained_checkpoint: Optional[Union[str, Path]],
    reload_modules: Optional[Union[str, Iterable[str]]] = None,
    full_checkpoint: Optional[bool] = None,
) -> CheckpointLoadPlan:
    modules = parse_reload_modules(reload_modules)
    has_checkpoint = bool(pretrained_checkpoint)

    if full_checkpoint is None:
        full_checkpoint = has_checkpoint and not modules

    if not has_checkpoint:
        return CheckpointLoadPlan()

    if full_checkpoint:
        return CheckpointLoadPlan(
            skip_qwen_base=True,
            skip_dino_base=True,
            full_checkpoint=True,
            reload_modules=modules,
        )

    return CheckpointLoadPlan(
        skip_qwen_base=any(module in COMPLETE_QWEN_RELOAD_MODULES for module in modules),
        skip_dino_base=any(module in COMPLETE_DINO_RELOAD_MODULES for module in modules),
        full_checkpoint=False,
        reload_modules=modules,
    )


def load_checkpoint_state_dict(checkpoint_path: Union[str, Path]):
    import torch

    try:
        return torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    except TypeError:
        return torch.load(checkpoint_path, map_location="cpu")
