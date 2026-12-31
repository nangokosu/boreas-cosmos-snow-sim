"""Acceptance tests for assign_prompts and the synthesis to-do."""
from collections import Counter

import pytest

from boreas_cosmos_diffusion.synthesize import assign_prompts, plan_source_clips, read_clips_registry, build_plan

MIX = {"snow": 1, "snow_preserve": 1, "snow_light": 1}


def make_clips(run_id, count, role="snow_synth_source", segment="train_segment"):
    """Build `count` clips of one drive with increasing arc position."""
    return [
        {"run_id": run_id, "chunk_index": chunk_index, "drive_role": role, "segment": segment,
         "arc_m": 10.0 * chunk_index}
        for chunk_index in range(count)
    ]


@pytest.mark.parametrize("seed", [0, 1, 7])
def test_assignment_deterministic_balanced_and_spread_along_arc(seed):
    clips = make_clips("drive_a", 15) + make_clips("drive_b", 9)
    first = assign_prompts(clips, MIX, seed=seed)
    assert first == assign_prompts(clips, MIX, seed=seed)
    for run_id, count in (("drive_a", 15), ("drive_b", 9)):
        rows = sorted((row for row in first if row["run_id"] == run_id), key=lambda row: row["arc_m"])
        per_prompt = Counter(row["prompt_key"] for row in rows)
        assert set(per_prompt) == set(MIX)
        assert all(abs(per_prompt[key] - count / len(MIX)) <= 1 for key in MIX)
        third = count // 3
        for arc_third in (rows[:third], rows[third:2 * third], rows[2 * third:]):
            assert set(row["prompt_key"] for row in arc_third) == set(MIX)


def registry_rows(plan_clips, rendered_count, status="accepted"):
    """Registry rows (as read_clips_registry returns them) for the first `rendered_count` planned clips."""
    return [{"clip_id": clip["clip_id"], "source_run": clip["run_id"], "chunk_index": str(clip["chunk_index"]),
             "prompt_key": clip["prompt_key"], "gate2_status": status} for clip in plan_clips[:rendered_count]]


def test_read_registry_missing_file_is_empty(tmp_path):
    assert read_clips_registry(tmp_path / "missing.csv") == []


def test_build_plan_todo_is_only_unrendered_pairs_and_mix_change_is_sticky():
    chunk_count, period_us, chunk_span_us = 6, 100_000, 10_000_000
    frames = [index * period_us for index in range(chunk_count * 100)]
    episodes = [{"run_id": "drive_a", "chunk_index": chunk_index, "piece_index": 0, "drive_role": "snow_synth_source",
                 "segment": "train_segment", "first_timestamp_us": chunk_index * chunk_span_us + 2_000_000,
                 "last_timestamp_us": chunk_index * chunk_span_us + 4_900_000} for chunk_index in range(chunk_count)]
    arcs = {"drive_a": {stamp: stamp / 1e6 for stamp in frames}}

    def build(mix, registry):
        return build_plan(episodes, {"drive_a": frames}, arcs, CLIP_FRAMES, MAX_GAP_US, INPUT_WINDOW_US, mix, 0, registry)

    first = build({"snow": 1, "snow_preserve": 1}, [])
    assert len(first["clips"]) == chunk_count and len(first["todo"]) == chunk_count
    rendered_count = 3
    registry = registry_rows(first["clips"], rendered_count)
    rendered_ids = {row["clip_id"] for row in registry}
    resumed = build({"snow": 1, "snow_preserve": 1}, registry)
    assert {row["clip_id"] for row in resumed["todo"]} == {clip["clip_id"] for clip in first["clips"]} - rendered_ids
    # add a third prompt: rendered chunks keep their prompts, so no rendered pair re-enters the to-do
    widened = build(MIX, registry)
    assert {clip["clip_id"]: clip["prompt_key"] for clip in widened["clips"] if clip["clip_id"] in rendered_ids} == \
        {row["clip_id"]: row["prompt_key"] for row in registry}
    assert rendered_ids.isdisjoint(row["clip_id"] for row in widened["todo"])
    # rejected rows are ignored by the assignment: the plan equals a fresh one
    assert build(MIX, registry_rows(first["clips"], rendered_count, "rejected")) == build(MIX, [])


@pytest.mark.parametrize("role,segment", [("snow_train", "train_segment"), ("test", "train_segment"),
                                          ("snow_synth_source", "heldout_segment")])
def test_rejects_wrong_role_or_segment(role, segment):
    with pytest.raises(ValueError):
        assign_prompts(make_clips("drive_a", 3, role=role, segment=segment), MIX, seed=0)


FRAME_PERIOD_US = 100_000
CLIP_FRAMES = 50
INPUT_WINDOW_US = 2_000_000
MAX_GAP_US = 150_000


def make_episode(first_timestamp_us, last_timestamp_us, role="snow_synth_source", segment="train_segment"):
    """One episodes.csv row (ints, as the CLI parses them) for a single-piece chunk."""
    return {"run_id": "drive_a", "chunk_index": 0, "piece_index": 0, "drive_role": role, "segment": segment,
            "first_timestamp_us": first_timestamp_us, "last_timestamp_us": last_timestamp_us}


def plan(episodes, frame_timestamps):
    """Call plan_source_clips with the module-test constants."""
    return plan_source_clips(episodes, {"drive_a": frame_timestamps}, CLIP_FRAMES, MAX_GAP_US, INPUT_WINDOW_US)


def test_every_window_timestamp_has_one_owner_and_clips_are_full_length():
    frames = [index * FRAME_PERIOD_US for index in range(300)]
    clips, dropped = plan([make_episode(3_000_000, 15_000_000)], frames)
    window = [stamp for stamp in frames if 1_000_000 <= stamp <= 15_000_000]
    assert dropped == [] and len(clips) == 3
    assert all(len(clip["timestamps_us"]) == CLIP_FRAMES for clip in clips)
    owned = [stamp for clip in clips for stamp in clip["owned_timestamps_us"]]
    assert sorted(owned) == window and len(owned) == len(set(owned))
    assert clips[-1]["timestamps_us"][-1] == window[-1]
    assert [clip["clip_id"] for clip in clips][0] == "drive_a_c0_p0_k0"


def test_gap_splits_clips_and_a_short_run_is_dropped():
    long_run = [index * FRAME_PERIOD_US for index in range(120)]
    hole_end = long_run[-1] + 10 * FRAME_PERIOD_US
    short_run = [hole_end + index * FRAME_PERIOD_US for index in range(CLIP_FRAMES - 1)]
    clips, dropped = plan([make_episode(2_000_000, short_run[-1])], long_run + short_run)
    assert len(dropped) == 1 and dropped[0]["num_frames"] == CLIP_FRAMES - 1
    assert all(clip["timestamps_us"][-1] <= long_run[-1] for clip in clips) and len(clips) == 3


@pytest.mark.parametrize("role,segment", [("snow_train", "train_segment"), ("snow_synth_source", "heldout_segment")])
def test_plan_rejects_snow_train_or_heldout_episode(role, segment):
    frames = [index * FRAME_PERIOD_US for index in range(300)]
    with pytest.raises(ValueError):
        plan([make_episode(3_000_000, 15_000_000, role, segment)], frames)
