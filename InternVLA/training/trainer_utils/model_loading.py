from InternVLA.model.framework.load_plan import build_checkpoint_load_plan
from InternVLA.training.trainer_utils.metrics import TrainerUtils


def build_training_load_plan(cfg):
    pretrained_checkpoint = getattr(cfg.trainer, "pretrained_checkpoint", None)
    reload_modules = getattr(cfg.trainer, "reload_modules", None)
    return build_checkpoint_load_plan(pretrained_checkpoint=pretrained_checkpoint, reload_modules=reload_modules)


def load_checkpoint_and_freeze_model(cfg, model):
    pretrained_checkpoint = getattr(cfg.trainer, "pretrained_checkpoint", None)
    reload_modules = getattr(cfg.trainer, "reload_modules", None)
    if pretrained_checkpoint:
        model = TrainerUtils.load_pretrained_backbones(model, pretrained_checkpoint, reload_modules=reload_modules)

    freeze_modules = getattr(cfg.trainer, "freeze_modules", None) if cfg and hasattr(cfg, "trainer") else None
    model = TrainerUtils.freeze_backbones(model, freeze_modules=freeze_modules)
    TrainerUtils.print_trainable_parameters(model)
    return model
