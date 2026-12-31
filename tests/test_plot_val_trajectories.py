"""Trajectory video script: pure layout/clip/argument logic on synthetic data, plus one smoke test on local real data."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import plot_val_trajectories as video  # noqa: E402

VAL_RUN_ID = "2021-11-02-11-16"
FIXTURE_ROW_COUNT = 6
MICROSECONDS = 1_000_000


def test_clip_positions_and_label_limit():
    timestamps_us = np.arange(10) * MICROSECONDS
    assert video.clip_positions(timestamps_us, 3 * MICROSECONDS, 2.0).tolist() == [3, 4]
    assert video.clip_positions(timestamps_us, None, 2.0).tolist() == [0, 1]
    assert video.clip_positions(timestamps_us, 8 * MICROSECONDS, None).tolist() == [8, 9]
    with pytest.raises(ValueError, match="no frame"):
        video.clip_positions(timestamps_us, 20 * MICROSECONDS, None)
    with pytest.raises(ValueError, match="at most"):
        video.parse_predictions(["a=1.npz", "b=2.npz", "c=3.npz", "d=4.npz"])
    with pytest.raises(ValueError, match="twice"):
        video.parse_predictions(["a=1.npz", "a=2.npz"])


def test_birds_eye_has_forward_up_left_on_left_and_one_scale():
    pixels = video.birds_eye_pixels(np.array([[0.0, 0.0], [10.0, 0.0], [0.0, 10.0]]), (256, 384))
    origin, forward, left = pixels
    assert forward[0] == origin[0] and forward[1] < origin[1]
    assert left[1] == origin[1] and left[0] < origin[0]
    assert origin[1] - forward[1] == pytest.approx(origin[0] - left[0])


def test_frame_shows_banner_and_every_colour_in_both_panels():
    camera = Image.new("RGB", (512, 384), (90, 90, 90))
    times_s = 0.1 * np.arange(1, 65)
    human = np.stack([8.0 * times_s, np.zeros(64), np.zeros(64)], axis=1)
    models = {"left": human + [0.0, 3.0, 0.0], "right": human - [0.0, 3.0, 0.0]}

    def project(xyz):  # flat toy camera: left is left, farther is higher
        return np.stack([256 - 20 * xyz[:, 1], 380 - 4 * xyz[:, 0]], axis=1), np.ones(len(xyz), dtype=bool)

    frame = video.render_frame(camera, project, human, models, "t = 0.0 s", {"left": "x", "right": "y"}, "INVALID", 0.1)

    assert frame.shape[0] % 2 == 0 and frame.shape[1] % 2 == 0  # yuv420p needs even sizes
    assert tuple(frame[1, 1]) == video.BANNER_FILL
    body = frame[video.BANNER_HEIGHT_PX + video.HEADER_HEIGHT_PX:]
    camera_width = 512 * video.UPSCALE_FACTOR
    for panel in (body[:, :camera_width], body[:, camera_width:]):
        for colour in (video.HUMAN_COLOUR, *video.MODEL_COLOURS[:2]):
            assert (np.abs(panel.astype(int) - colour).max(axis=-1) < 30).sum() > 20


@pytest.mark.realdata
def test_video_clip_and_table_on_local_data(tmp_path, capsys):
    trainval = video.TRAINVAL_DIR
    manifest = [json.loads(line) for line in (trainval / "manifest.jsonl").read_text().splitlines()]
    row_indices = np.array([row for row, entry in enumerate(manifest) if entry["run_id"] == VAL_RUN_ID][:FIXTURE_ROW_COUNT])
    with np.load(trainval / "labels.npz") as labels:
        label_rows = np.array([manifest[row_index]["label_row"] for row_index in row_indices])
        targets = labels["waypoints_xyz"][label_rows].astype(np.float32)
        fixture = {"row_indices": row_indices, "episode_index": labels["episode_index"][label_rows],
                   "timestamp_us": labels["timestamp_us"][label_rows], "speed_mps": labels["speed_mps"][label_rows]}
    npz_path = tmp_path / "fixture.npz"
    np.savez(npz_path, **fixture, predictions=targets * 0.8, targets=targets, checkpoint_step=0,
             run_key="fixture/run", adapter_sha256="0" * 64)

    video.main(["--predictions", f"slow={npz_path}", "--output-dir", str(tmp_path), "--duration-s", "0.5"])

    assert (tmp_path / f"{video.DEFAULT_OUTPUT_NAME}{video.VIDEO_FILE_SUFFIX}").stat().st_size > 0
    assert (tmp_path / f"{video.DEFAULT_OUTPUT_NAME}_clip{video.VIDEO_FILE_SUFFIX}").stat().st_size > 0
    assert "slow" in capsys.readouterr().out


def test_mismatched_local_manifest_is_refused():
    records = [SimpleNamespace(timestamp_us=100, episode_index=1), SimpleNamespace(timestamp_us=200, episode_index=1)]
    results = {"row_indices": np.array([0, 1]), "timestamp_us": np.array([100, 201]), "episode_index": np.array([1, 1])}
    with pytest.raises(ValueError, match="differs from the one used for the predictions"):
        video.assert_records_match_npz(records, results)


def test_stopped_car_with_no_visible_path_still_renders():
    camera = Image.new("RGB", (512, 384))

    def nothing_in_front(xyz):
        return np.full((len(xyz), 2), np.nan), np.zeros(len(xyz), dtype=bool)

    stopped = np.zeros((64, 3))
    video.render_frame(camera, nothing_in_front, stopped, {"model": stopped}, "", {"model": ""}, "", 0.1)


def eval_fixture():
    """Two drives of one episode each, their manifest records (test drive only), labels and eval.py-style frame arrays."""
    waypoint_count, frame_count = 64, 4
    times_s = 0.1 * np.arange(1, waypoint_count + 1)
    speeds_mps = np.arange(1, 2 * frame_count + 1, dtype=np.float64)  # every frame has its own target
    targets = np.stack([speeds_mps[:, None] * times_s, np.zeros((2 * frame_count, waypoint_count)),
                        np.zeros((2 * frame_count, waypoint_count))], axis=-1)
    predictions = (targets[..., :2] * 0.9).astype(np.float32)
    difference = np.abs(video.two_second_forward_left(predictions, 0.1) - video.two_second_forward_left(targets, 0.1))
    eval_arrays = {"predictions": predictions, "error_l2": np.linalg.norm(difference, axis=-1).mean(axis=1),
                   "error_lateral": difference[..., 1].mean(axis=1), "error_longitudinal": difference[..., 0].mean(axis=1),
                   "episode_index": np.repeat([3, 3], frame_count),  # ids repeat across drives on purpose
                   "test_run": np.repeat(["other-drive", "snow-drive"], frame_count)}
    records = [SimpleNamespace(episode_index=3, label_row=label_row, timestamp_us=label_row)
               for label_row in range(frame_count, 2 * frame_count)]
    return records, targets, eval_arrays


def test_eval_rows_are_matched_by_content_when_shuffled_with_another_drive():
    records, targets, eval_arrays = eval_fixture()
    expected = eval_arrays["predictions"][4:]
    shuffle = np.random.default_rng(0).permutation(len(eval_arrays["episode_index"]))
    shuffled = {name: array[shuffle] for name, array in eval_arrays.items()}
    assert np.array_equal(video.match_eval_rows(records, targets, shuffled, "snow-drive", 0.1), expected)
    with pytest.raises(ValueError, match="no eval row"):  # targets from another build of the test set
        video.match_eval_rows(records, targets + [0.0, 0.5, 0.0], shuffled, "snow-drive", 0.1)


def test_eval_frame_file_is_refused_without_the_test_flags(tmp_path):
    npz_path = tmp_path / "snow_model__val_sim.npz"
    np.savez(npz_path, **eval_fixture()[2])
    with pytest.raises(ValueError, match="--test-dataset-dir"):
        video.main(["--predictions", f"model={npz_path}", "--output-dir", str(tmp_path)])


def test_plan_is_projected_at_the_human_path_height():
    times_s = 0.1 * np.arange(1, 65)
    human = np.stack([8.0 * times_s, 0.1 * times_s, 0.5 * times_s], axis=1)  # uphill label
    plan = human * [1.0, 1.0, 0.0]  # same forward/left, no height
    projected = []

    def record(xyz):
        projected.append(np.array(xyz))
        return np.zeros((len(xyz), 2)), np.zeros(len(xyz), dtype=bool)

    video.render_frame(Image.new("RGB", (512, 384)), record, human, {"model": plan}, "", {"model": ""}, "", 0.1)

    assert np.array_equal(projected[1], projected[0])  # human first, then the model
