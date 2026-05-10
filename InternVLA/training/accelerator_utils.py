from accelerate import Accelerator, DeepSpeedPlugin

from InternVLA.training.precision_utils import get_mixed_precision


def build_accelerator(cfg):
    """Build Accelerate state from the resolved training config."""
    gradient_accumulation_steps = int(cfg.trainer.gradient_accumulation_steps)
    if gradient_accumulation_steps < 1:
        raise ValueError("trainer.gradient_accumulation_steps must be >= 1")

    gradient_clipping = getattr(cfg.trainer, "gradient_clipping", None)
    if gradient_clipping is not None:
        gradient_clipping = float(gradient_clipping)

    mixed_precision = get_mixed_precision(cfg)
    deepspeed_plugin = DeepSpeedPlugin(
        gradient_accumulation_steps=gradient_accumulation_steps,
        gradient_clipping=gradient_clipping,
    )
    accelerator = Accelerator(
        deepspeed_plugin=deepspeed_plugin,
        gradient_accumulation_steps=gradient_accumulation_steps,
        mixed_precision=mixed_precision,
    )
    accelerator.print(accelerator.state)
    return accelerator
