"""Acceptance test for predict_val.py: one npz row per val row, manifest order, targets = labels.npz waypoints."""
import csv
import json

import numpy as np
import pytest

from boreas_cosmos_diffusion import predict_val

NUM_WAYPOINTS = 64
NUM_ROWS = 4


def test_val_set_episode_ids_picks_only_the_named_val_set():
    """Rows with other or empty val_set are skipped; ids come back sorted; an unknown set raises."""
    episodes = {3: {"val_set": "val_real_snow"}, 0: {"val_set": "val_clear"}, 1: {"val_set": ""},
                2: {"val_set": "val_real_snow"}}
    assert predict_val.val_set_episode_ids(episodes, "val_real_snow") == [2, 3]
    with pytest.raises(ValueError):
        predict_val.val_set_episode_ids(episodes, "val_missing")


def test_saves_one_row_per_val_row_in_manifest_order(tmp_path):
    """Episodes 0 and 2 are val (rows 0, 1, 3 and 2 by manifest order below); targets must equal labels rows."""
    dataset = tmp_path / "trainval"
    dataset.mkdir()
    episode_of_row = [0, 2, 1, 0]
    label_row_of_row = [3, 2, 1, 0]  # shuffled so label_row indexing is actually exercised
    rows = [{"run_id": "r", "episode_index": episode_of_row[row_index], "timestamp_us": 1000 + row_index,
             "frame_paths": [], "frame_timestamps_us": [], "label_row": label_row_of_row[row_index]}
            for row_index in range(NUM_ROWS)]
    (dataset / "manifest.jsonl").write_text("\n".join(json.dumps(row) for row in rows))
    rng = np.random.default_rng(0)
    waypoints = rng.normal(size=(NUM_ROWS, NUM_WAYPOINTS, 3))
    np.savez(dataset / "labels.npz", ego_history_xyz=np.zeros((NUM_ROWS, 20, 3)), ego_history_rot=np.zeros((NUM_ROWS, 20, 3, 3)),
             waypoints_xyz=waypoints, waypoints_rot=np.zeros((NUM_ROWS, NUM_WAYPOINTS, 3, 3)),
             speed_mps=np.arange(NUM_ROWS, dtype=np.float32))
    with open(dataset / "episodes.csv", "w", newline="") as episodes_file:
        writer = csv.DictWriter(episodes_file, fieldnames=["episode_index", "role", "drive_role"])
        writer.writeheader()
        for episode_index, role in enumerate(["val", "test_train_segment", "val"]):
            writer.writerow({"episode_index": episode_index, "role": role, "drive_role": "clear_val"})
    seen = {}

    def fake_predict(checkpoint_dir, dataset_dir, sample_ids, eval_seed):
        seen["checkpoint"] = checkpoint_dir.name
        return np.full((len(sample_ids), NUM_WAYPOINTS, 3), 7.0, dtype=np.float32)

    run_dir = tmp_path / "run"
    (run_dir / "checkpoint-5" / "adapter").mkdir(parents=True)
    (run_dir / "checkpoint-5" / "adapter" / "adapter.safetensors").write_bytes(b"weights")
    out_path = predict_val.save_val_predictions(run_dir, dataset, "val_a", [0, 2], 5, 0, predict_fn=fake_predict, run_key="snow/x/s1")
    assert out_path.name == "val_predictions_val_a_step5.npz" and seen["checkpoint"] == "checkpoint-5"
    with np.load(out_path) as saved:
        # episode 0 -> rows 0 and 3; episode 2 -> row 1; manifest order = 0, 1, 3
        assert saved["row_indices"].tolist() == [0, 1, 3]
        assert saved["episode_index"].tolist() == [0, 2, 0]
        assert saved["timestamp_us"].tolist() == [1000, 1001, 1003]
        assert saved["speed_mps"].tolist() == [3.0, 2.0, 0.0]
        assert saved["predictions"].shape == (3, NUM_WAYPOINTS, 3)
        np.testing.assert_array_equal(saved["targets"], waypoints[[3, 2, 0]])
        assert int(saved["checkpoint_step"]) == 5
        normal = dict(saved)
    assert set(normal) == {"row_indices", "episode_index", "timestamp_us", "speed_mps", "predictions", "targets",
                           "checkpoint_step", "run_key", "adapter_sha256"}
    normal_bytes = out_path.read_bytes()

    def fake_shuffled_predict(checkpoint_dir, dataset_dir, sample_ids, eval_seed, *, image_sample_ids):
        seen["donors"] = image_sample_ids
        return fake_predict(checkpoint_dir, dataset_dir, sample_ids, eval_seed)

    shuffled_path = predict_val.save_val_predictions(run_dir, dataset, "val_a", [0, 2], 5, 0, run_key="snow/x/s1",
                                                     predict_fn=fake_shuffled_predict, shuffle_images=True)
    assert shuffled_path.name == "val_predictions_val_a_step5_shuffled_images.npz"
    assert out_path.read_bytes() == normal_bytes
    with np.load(shuffled_path) as shuffled:
        assert shuffled["donor_row_indices"].tolist() == seen["donors"]
        # donors are manifest rows of this val set (0, 1, 3), each used once, never the row itself
        assert sorted(seen["donors"]) == [0, 1, 3]
        assert all(donor != own for donor, own in zip(seen["donors"], [0, 1, 3]))
        for key in ("row_indices", "targets", "speed_mps"):
            np.testing.assert_array_equal(shuffled[key], normal[key])


def test_row_derangement_is_a_seeded_permutation_without_fixed_points():
    """Every position donates exactly once, none to itself; the seed fixes the result; one row cannot be deranged."""
    for num_rows in (2, 3, 101):
        donors = predict_val.row_derangement(num_rows, 7)
        np.testing.assert_array_equal(donors, predict_val.row_derangement(num_rows, 7))
        assert sorted(donors.tolist()) == list(range(num_rows))
        assert not np.any(donors == np.arange(num_rows))
    with pytest.raises(ValueError):
        predict_val.row_derangement(1, 7)
