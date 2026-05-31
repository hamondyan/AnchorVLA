from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import imageio
import numpy as np


def maybe_record_replay_image(replay_images: list[np.ndarray], image: np.ndarray, save_videos: bool) -> None:
    if save_videos:
        replay_images.append(image)


def save_replay_video(
    *,
    enabled: bool,
    output_path: str | Path,
    replay_images: Sequence[np.ndarray],
    writer: Callable[..., Any] = imageio.mimwrite,
    fps: int = 10,
) -> None:
    if not enabled:
        return
    writer(Path(output_path), [np.asarray(x) for x in replay_images], fps=fps)
