"""Which 20 s clips of a recording become closed-loop scenes: one fixed rule (config clip_rule).

A fixed number of clips per (recording, segment), evenly spaced along the loop. A start that breaks the rule is replaced
by the nearest valid one in path order, and the failure is listed. The rule reads times, poses and segment labels only:
never an image or a model's output.

    python scripts/sim/pick_clips.py --recording R --boreas-root D [--segments-json S]
"""

import argparse
import contextlib
import json
import sys
from pathlib import Path

import numpy as np
import yaml

MICROSECONDS_PER_SECOND = 1_000_000
CONFIG_NAMES = ("closed_loop", "segments", "splits", "data_prep", "eval")


def load_configs(config_dir: Path) -> dict:
    """{name: parsed configs/<name>.yaml}."""
    return {name: yaml.safe_load((config_dir / f"{name}.yaml").read_text()) for name in CONFIG_NAMES}


def full_rule(configs: dict) -> dict:
    """The clip_rule block plus the values it shares with other sections (one source each)."""
    closed_loop = configs["closed_loop"]
    return {**closed_loop["clip_rule"], "clip_duration_s": closed_loop["ncore"]["clip_duration_s"],
            "max_gap_s": closed_loop["ncore"]["max_sensor_gap_s"],
            "min_route_m": closed_loop["route_metrics"]["route_min_chord_m"],
            "min_credible_pace": configs["eval"]["pace_ratio_min_credible"]}


def clip_fault(times_us, positions, segment_labels, first, segment, rule) -> str | None:
    """Why the clip starting at frame `first` breaks the rule, or None."""
    start_us = times_us[first]
    duration_us = int(rule["clip_duration_s"] * MICROSECONDS_PER_SECOND)
    margin_us = int(rule["recording_margin_s"] * MICROSECONDS_PER_SECOND)
    begin_us, end_us = start_us - margin_us, start_us + duration_us + margin_us
    if begin_us < times_us[0] or end_us > times_us[-1]:
        return "the recording does not cover the clip and its margins"
    rows = slice(np.searchsorted(times_us, begin_us), np.searchsorted(times_us, end_us))
    if np.any(segment_labels[rows] != segment):
        return f"leaves the {segment}"
    edges_us = np.concatenate([[begin_us], times_us[rows], [end_us]])  # the ends count, as for the converter
    if np.max(np.diff(edges_us)) > rule["max_gap_s"] * MICROSECONDS_PER_SECOND:
        return "a gap in the poses"

    # The scored route (score_rollouts.scored_route): from the handover to where the slowest credible car can get.
    handover_us = start_us + int(rule["handover_s"] * MICROSECONDS_PER_SECOND)
    scored_end_us = handover_us + int(rule["min_credible_pace"] * (start_us + duration_us - handover_us))
    handover_xy = [np.interp(float(handover_us - start_us), (times_us[rows] - start_us).astype(float),
                             positions[rows, axis]) for axis in range(2)]
    scored = (times_us >= handover_us) & (times_us <= scored_end_us)
    if not np.any(np.linalg.norm(positions[scored] - handover_xy, axis=1) >= rule["min_route_m"]):
        return "the human does not move after the handover"

    clip_xy = positions[(times_us >= start_us) & (times_us < start_us + duration_us)]
    along_m = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(clip_xy, axis=0), axis=1))])
    near = np.linalg.norm(clip_xy[:, None] - clip_xy[None], axis=2) < rule["self_near_m"]
    if np.any(near & (np.abs(along_m[:, None] - along_m[None]) > rule["self_arc_m"])):
        return "the path runs back close to itself (U-turn)"
    return None


def arc_at(distance_m, intervals_m) -> float:
    """The arc position `distance_m` along the intervals laid end to end."""
    for low_m, high_m in intervals_m:
        if distance_m <= high_m - low_m:
            return low_m + distance_m
        distance_m -= high_m - low_m
    return intervals_m[-1][1]


def pick_clips(times_us, positions, segment_labels, arc_m, segment_intervals_m, rule) -> tuple:
    """(picked, rejected_with_reason) of one recording.

    Args:
        times_us: (N,) int64 frame times, increasing.
        positions: (N, 2) float64 positions.
        segment_labels: (N,) segment label per frame.
        arc_m: (N,) position along the loop per frame.
        segment_intervals_m: {segment: [[low, high] arc metres]}, only the segments to pick in.
        rule: full_rule(), with unbuildable_clips (optional) holding this recording's {start_us: reason}.

    Returns:
        picked: [{segment, target_m, start_us}]. rejected: [{segment, target_m, start_us (the evenly spaced start),
        reason, replaced_by_us (None: no valid start)}]; an unbuildable start has its own entry, with its own start_us.
    """
    positions = np.asarray(positions, dtype=np.float64)
    duration_us = int(rule["clip_duration_s"] * MICROSECONDS_PER_SECOND)
    unbuildable = rule.get("unbuildable_clips", {})
    picked, rejected, listed_unbuildable = [], [], set()
    for segment, intervals_m in segment_intervals_m.items():
        count = rule["clips_per_segment"][segment]
        length_m = sum(high_m - low_m for low_m, high_m in intervals_m)
        frames = np.flatnonzero(segment_labels == segment)
        for clip_index in range(count):
            target_m = float(arc_at((clip_index + 0.5) * length_m / count, intervals_m))
            even_us = reason = chosen_us = None
            blocking = []  # unbuildable starts this search ran into and no earlier one listed
            # Nearest along the loop first; a stable sort keeps the earlier time on ties.
            for first in frames[np.argsort(np.abs(arc_m[frames] - target_m), kind="stable")]:
                start_us = int(times_us[first])
                fault = clip_fault(times_us, positions, segment_labels, first, segment, rule)
                if fault is None and any(abs(start_us - clip["start_us"]) < duration_us for clip in picked):
                    fault = "overlaps a clip already picked"
                if fault is None:
                    blocked_by = [blocked_us for blocked_us in unbuildable if abs(start_us - blocked_us) < duration_us]
                    if blocked_by:
                        fault = "overlaps a clip that could not be built"
                        blocking += [blocked_us for blocked_us in blocked_by if blocked_us not in listed_unbuildable]
                        listed_unbuildable.update(blocked_by)
                if even_us is None:
                    even_us, reason = start_us, fault
                if fault is None:
                    chosen_us = start_us
                    break
            if chosen_us is not None:
                picked.append({"segment": segment, "target_m": target_m, "start_us": chosen_us})
            if chosen_us is None or reason is not None:
                rejected.append({"segment": segment, "target_m": target_m, "start_us": even_us,
                                 "reason": reason or "no frame in this segment", "replaced_by_us": chosen_us})
            rejected += [{"segment": segment, "target_m": target_m, "start_us": blocked_us,
                          "reason": unbuildable[blocked_us], "replaced_by_us": chosen_us} for blocked_us in blocking]
    return picked, rejected


def pick_for_recording(recording, boreas_root: Path, configs: dict, segments_json: Path, caller=None) -> tuple:
    """pick_clips on one recording's poses, in the segments this caller may reconstruct."""
    import boreas_to_ncore

    from boreas_cosmos_diffusion import boreas_io
    from boreas_cosmos_diffusion.data_prep import SEQUENCE_PREFIX, read_segment_buffer_m
    from boreas_cosmos_diffusion.segments import assign_segments, build_reference, project_onto_reference

    boreas_to_ncore.require_drive(recording, configs["splits"], caller)
    segments_config = configs["segments"]
    saved = json.loads(segments_json.read_text())
    reference = build_reference(np.array(saved["reference_xy_local_m"]) + np.array(saved["origin_enu_m"]),
                                segments_config["reference_heading_lookahead_m"])
    track = boreas_io.load_camera_track(boreas_root, SEQUENCE_PREFIX + recording)
    arc_m, offset_m, heading_diff_deg = project_onto_reference(
        track.poses_enu[:, :2, 3], track.velocities_enu[:, :2], reference, segments_config["min_heading_speed_mps"])
    labels = assign_segments(arc_m, offset_m, heading_diff_deg, segments_config["heldout_segment_arc_m"],
                             read_segment_buffer_m(segments_json, segments_config["heldout_segment_arc_m"]),
                             reference.loop_length_m, segments_config["max_segment_offset_m"],
                             segments_config["max_heading_diff_deg"])
    intervals = {"train_segment": saved["train_segment_intervals_m"],
                 "heldout_segment": [segments_config["heldout_segment_arc_m"]]}
    allowed = boreas_to_ncore.allowed_segments(recording, configs["splits"], caller)
    rule = full_rule(configs)
    rule["unbuildable_clips"] = rule.get("unbuildable_clips", {}).get(recording, {})
    return pick_clips(track.timestamps_us, track.poses_enu[:, :2, 3], labels, arc_m,
                      {segment: intervals[segment] for segment in allowed}, rule)


def main(argv=None) -> None:
    """CLI: print the picked and replaced clips of one recording as JSON (validation drives only)."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--recording", required=True)
    parser.add_argument("--boreas-root", type=Path, required=True, help="holds the recording's applanix/ and calib/")
    parser.add_argument("--segments-json", type=Path, default=Path("data/processed/segments.json"))
    parser.add_argument("--config-dir", type=Path, default=Path("configs"))
    args = parser.parse_args(argv)
    with contextlib.redirect_stdout(sys.stderr):  # pyboreas prints warnings on stdout; only the JSON belongs there
        picked, rejected = pick_for_recording(args.recording, args.boreas_root, load_configs(args.config_dir),
                                              args.segments_json)
    print(json.dumps({"recording": args.recording, "picked": picked, "rejected": rejected}, indent=2))


if __name__ == "__main__":
    main()
