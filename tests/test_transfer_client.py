"""Acceptance tests for the synthesis render runner: resume and failed pairs."""
import csv
import json
import subprocess

import pytest

from boreas_cosmos_diffusion import transfer_client

CLIP_ID = "run_a_c3_p0_k0"
PROMPT_KEY = "snow_ind1"
CLIP_INFO = {"clip_id": CLIP_ID, "run_id": "run_a", "chunk_index": 3, "piece_index": 0,
             "timestamps_us": [1000, 2000, 3000]}
SYNTHETIC_CONFIG = {"generator_model": "nano_depth", "prompts": {PROMPT_KEY: {"weather": "snow", "text": "x", "alpha_range": "snow_storm"}}}


@pytest.fixture
def synthesis_root(tmp_path):
    """A stage folder with one prepared clip directory."""
    clip_dir = tmp_path / "clips" / CLIP_ID
    clip_dir.mkdir(parents=True)
    (clip_dir / "clip_info.json").write_text(json.dumps(CLIP_INFO))
    return tmp_path


def read_rows(synthesis_root):
    with (synthesis_root / "clips.csv").open(newline="") as handle:
        return list(csv.DictReader(handle))


def write_finished_output(synthesis_root, error=None):
    """Stand-in for run_transfer: raw.npy first, then (on success) output.mp4, always clip.json."""
    output_dir = synthesis_root / "outputs" / SYNTHETIC_CONFIG["generator_model"] / CLIP_ID / PROMPT_KEY
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "raw.npy").write_bytes(b"raw")
    clip = {"model_revision": "rev", "seed": 2026} if error is None else {"error": error}
    if error is None:
        (output_dir / "output.mp4").write_bytes(b"video")
    (output_dir / "clip.json").write_text(json.dumps(clip))


def render(synthesis_root, generator_calls, error=None):
    def run_depth(clip_dir):
        generator_calls.append("depth")

    def run_generator(clip_id, prompt_key):
        generator_calls.append("generator")
        write_finished_output(synthesis_root, error)

    return transfer_client.render_pair(synthesis_root, CLIP_ID, PROMPT_KEY, SYNTHETIC_CONFIG, run_depth, run_generator)


def test_resume_skips_finished_pair_and_keeps_one_registry_row(synthesis_root):
    calls = []
    assert render(synthesis_root, calls) == "rendered"
    assert render(synthesis_root, calls) == "skipped"
    assert calls == ["depth", "generator"]
    rows = read_rows(synthesis_root)
    assert [(row["clip_id"], row["gate2_status"], row["first_timestamp_us"], row["last_timestamp_us"]) for row in rows] == [
        (CLIP_ID, "pending", "1000", "3000")]


def test_finished_pair_deletes_raw_on_rendered_and_skipped_paths(synthesis_root):
    output_dir = synthesis_root / "outputs" / SYNTHETIC_CONFIG["generator_model"] / CLIP_ID / PROMPT_KEY
    assert render(synthesis_root, []) == "rendered"
    assert not (output_dir / "raw.npy").exists()
    assert (output_dir / "output.mp4").exists() and (output_dir / "clip.json").exists()
    (output_dir / "raw.npy").write_bytes(b"raw")  # a raw.npy left by an earlier run of an already finished pair
    assert render(synthesis_root, []) == "skipped"
    assert not (output_dir / "raw.npy").exists()


def test_failed_pair_keeps_raw_and_writes_no_registry_row(synthesis_root):
    assert render(synthesis_root, [], error="boom") == "failed"
    output_dir = synthesis_root / "outputs" / SYNTHETIC_CONFIG["generator_model"] / CLIP_ID / PROMPT_KEY
    assert (output_dir / "raw.npy").exists() and "error" in json.loads((output_dir / "clip.json").read_text())
    assert not (synthesis_root / "clips.csv").exists()


def test_run_renders_missing_pairs_keeps_going_after_a_failure_and_exits_1(tmp_path, monkeypatch):
    """`run` skips a finished pair, renders the rest of the plan, writes no row for a failed one, and reports failure."""
    clip_ids = ["run_a_c0_p0_k0", "run_a_c1_p0_k0", "run_a_c2_p0_k0"]
    finished_id, failing_id, good_id = clip_ids
    for clip_id in clip_ids:
        clip_dir = tmp_path / "clips" / clip_id
        clip_dir.mkdir(parents=True)
        (clip_dir / "meta.json").write_text("{}")  # prepare treats this as already built, so nothing is downloaded
        (clip_dir / "depth.mp4").write_bytes(b"depth")
        (clip_dir / "clip_info.json").write_text(json.dumps({**CLIP_INFO, "clip_id": clip_id}))
    plan_path = tmp_path / "plan.json"
    plan_path.write_text(json.dumps({"clips": [{**CLIP_INFO, "clip_id": clip_id} for clip_id in clip_ids],
                                     "todo": [{"clip_id": clip_id, "prompt_key": PROMPT_KEY} for clip_id in clip_ids]}))

    def output_dir(clip_id):
        return tmp_path / "outputs" / "nano_depth" / clip_id / PROMPT_KEY

    def finish(clip_id):
        output_dir(clip_id).mkdir(parents=True)
        (output_dir(clip_id) / "output.mp4").write_bytes(b"video")
        (output_dir(clip_id) / "clip.json").write_text(json.dumps({"model_revision": "rev", "seed": 2026}))

    finish(finished_id)
    generated = []

    def fake_generator(argv, check):
        clip_id = argv[argv.index("--windows") + 1]
        generated.append((argv[0], clip_id))
        if clip_id == good_id:
            finish(clip_id)

    monkeypatch.setattr(transfer_client.subprocess, "run", fake_generator)
    arguments = ["run", "--plan", str(plan_path), "--synthesis-root", str(tmp_path), "--generator-python", "/env/bin/python"]
    with pytest.raises(SystemExit) as raised:
        transfer_client.main(arguments)
    assert raised.value.code
    assert generated == [("/env/bin/python", failing_id), ("/env/bin/python", good_id)]
    assert [row["clip_id"] for row in read_rows(tmp_path)] == [finished_id, good_id]


def test_run_keeps_going_after_a_depth_error_and_exits_1(tmp_path, monkeypatch):
    """An error raised in this process (depth) fails only its own pair: no row for it, the next pair is rendered."""
    failing_id, good_id = clip_ids = ["run_a_c0_p0_k0", "run_a_c1_p0_k0"]
    for clip_id in clip_ids:
        clip_dir = tmp_path / "clips" / clip_id
        clip_dir.mkdir(parents=True)
        (clip_dir / "meta.json").write_text("{}")
        (clip_dir / "clip_info.json").write_text(json.dumps({**CLIP_INFO, "clip_id": clip_id}))
    plan_path = tmp_path / "plan.json"
    plan_path.write_text(json.dumps({"clips": [{**CLIP_INFO, "clip_id": clip_id} for clip_id in clip_ids],
                                     "todo": [{"clip_id": clip_id, "prompt_key": PROMPT_KEY} for clip_id in clip_ids]}))

    def fake_depth(clip_dir, depth_model_id):
        if clip_dir.name == failing_id:
            raise RuntimeError("CUDA out of memory")

    def fake_generator(argv, check):
        output_dir = tmp_path / "outputs" / "nano_depth" / argv[argv.index("--windows") + 1] / PROMPT_KEY
        output_dir.mkdir(parents=True)
        (output_dir / "output.mp4").write_bytes(b"video")
        (output_dir / "clip.json").write_text(json.dumps({"model_revision": "rev", "seed": 2026}))

    monkeypatch.setattr(transfer_client, "compute_depth", fake_depth)
    monkeypatch.setattr(transfer_client.subprocess, "run", fake_generator)
    with pytest.raises(SystemExit) as raised:
        transfer_client.main(["run", "--plan", str(plan_path), "--synthesis-root", str(tmp_path),
                              "--generator-python", "/env/bin/python"])
    assert raised.value.code == 1
    assert [row["clip_id"] for row in read_rows(tmp_path)] == [good_id]
