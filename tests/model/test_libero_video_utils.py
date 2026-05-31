import numpy as np

from examples.LIBERO.video_utils import maybe_record_replay_image, save_replay_video


def test_maybe_record_replay_image_skips_when_disabled():
    replay_images = []
    image = np.zeros((2, 2, 3), dtype=np.uint8)

    maybe_record_replay_image(replay_images, image, save_videos=False)

    assert replay_images == []


def test_maybe_record_replay_image_appends_when_enabled():
    replay_images = []
    image = np.zeros((2, 2, 3), dtype=np.uint8)

    maybe_record_replay_image(replay_images, image, save_videos=True)

    assert replay_images == [image]


def test_save_replay_video_skips_writer_when_disabled(tmp_path):
    calls = []

    save_replay_video(
        enabled=False,
        output_path=tmp_path / "rollout.mp4",
        replay_images=[np.zeros((2, 2, 3), dtype=np.uint8)],
        writer=lambda *args, **kwargs: calls.append((args, kwargs)),
    )

    assert calls == []


def test_save_replay_video_calls_writer_when_enabled(tmp_path):
    calls = []
    image = np.zeros((2, 2, 3), dtype=np.uint8)

    save_replay_video(
        enabled=True,
        output_path=tmp_path / "rollout.mp4",
        replay_images=[image],
        writer=lambda *args, **kwargs: calls.append((args, kwargs)),
    )

    assert len(calls) == 1
    args, kwargs = calls[0]
    assert args[0] == tmp_path / "rollout.mp4"
    assert len(args[1]) == 1
    assert np.array_equal(args[1][0], image)
    assert kwargs == {"fps": 10}
