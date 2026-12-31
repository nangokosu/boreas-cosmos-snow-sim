"""Acceptance tests for segments.py on a synthetic circular loop (pure numpy, no pyboreas)."""

import numpy as np
import pytest

from boreas_cosmos_diffusion.segments import (
    LABEL_HELDOUT,
    LABEL_TRAIN,
    LABEL_BUFFER,
    LABEL_OFF_SEGMENT,
    assign_segments,
    build_reference,
    buffer_metres_from_speeds,
    main,
    project_onto_reference,
    train_segment_intervals,
)

LOOP_RADIUS_M = 100.0
LOOP_LENGTH_M = 2 * np.pi * LOOP_RADIUS_M
# Large ENU offset, as real Boreas data has (UTM-scale metres).
ENU_ORIGIN_M = np.array([6.0e5, 4.8e6])
# The held-out segment touches the wrap (ends at the loop length), so the train segment's buffer from its end crosses the wrap.
HELDOUT_SEGMENT_ARC_M = (400.0, LOOP_LENGTH_M)
BUFFER_M = 20.0
MAX_OFFSET_M = 5.0
MAX_HEADING_DIFF_DEG = 45.0
MIN_HEADING_SPEED_MPS = 0.5
STOPPED_SAMPLE_COUNT = 100  # duplicate reference samples = a stop
PROBE_EPSILON_M = 1.0  # distance past the buffer edge
REFERENCE_HEADING_LOOKAHEAD_M = 2.0


def _loop(angle_rad, radius_m=LOOP_RADIUS_M):
    """Counter-clockwise circle points and unit-speed tangent velocities in large-offset ENU (float64)."""
    xy = ENU_ORIGIN_M + radius_m * np.stack([np.cos(angle_rad), np.sin(angle_rad)], axis=1)
    velocity_xy = np.stack([-np.sin(angle_rad), np.cos(angle_rad)], axis=1)
    return xy, velocity_xy


def _reference():
    angle_rad = np.linspace(0, 2 * np.pi, 2000, endpoint=False)
    xy, velocity_xy = _loop(angle_rad)
    return build_reference(xy, REFERENCE_HEADING_LOOKAHEAD_M), xy


def _assign(frame_xy, frame_velocity_xy, reference):
    arc_m, offset_m, heading_diff_deg = project_onto_reference(
        frame_xy, frame_velocity_xy, reference, MIN_HEADING_SPEED_MPS)
    return assign_segments(arc_m, offset_m, heading_diff_deg, HELDOUT_SEGMENT_ARC_M, BUFFER_M,
                         reference.loop_length_m, MAX_OFFSET_M, MAX_HEADING_DIFF_DEG)


def test_a_kept_whole_and_buffer_only_on_b_side_across_wrap():
    reference, _ = _reference()
    # Drive starts at 3/4 of the loop (inside A) and wraps through the reference start.
    arc_true_m = (0.75 * LOOP_LENGTH_M + np.linspace(0, LOOP_LENGTH_M - 1, 1200)) % LOOP_LENGTH_M
    frame_xy, frame_velocity_xy = _loop(arc_true_m / LOOP_RADIUS_M)
    labels = _assign(frame_xy, frame_velocity_xy, reference)

    def label_at(arc_probe_m):
        return labels[np.argmin(np.abs(arc_true_m - arc_probe_m))]

    # A keeps its whole interval, including right at both edges (A's end is the loop length = the wrap).
    assert label_at(HELDOUT_SEGMENT_ARC_M[0] + PROBE_EPSILON_M) == LABEL_HELDOUT and label_at(LOOP_LENGTH_M - PROBE_EPSILON_M) == LABEL_HELDOUT
    # Train side of the held-out start (arc 400): buffer inside the buffer, train segment beyond it.
    assert label_at(HELDOUT_SEGMENT_ARC_M[0] - BUFFER_M + PROBE_EPSILON_M) == LABEL_BUFFER
    assert label_at(HELDOUT_SEGMENT_ARC_M[0] - BUFFER_M - PROBE_EPSILON_M) == LABEL_TRAIN
    # Train side of the held-out end across the wrap (arc 0 follows the loop length): same rule.
    assert label_at(BUFFER_M - PROBE_EPSILON_M) == LABEL_BUFFER
    assert label_at(BUFFER_M + PROBE_EPSILON_M) == LABEL_TRAIN
    assert train_segment_intervals(HELDOUT_SEGMENT_ARC_M, BUFFER_M, LOOP_LENGTH_M) == [[BUFFER_M, HELDOUT_SEGMENT_ARC_M[0] - BUFFER_M]]


def test_off_segment_by_offset_and_by_heading():
    reference, _ = _reference()
    angle_rad = np.full(3, 200.0 / LOOP_RADIUS_M)
    frame_xy, frame_velocity_xy = _loop(angle_rad)
    frame_xy[1] = _loop(angle_rad[:1], LOOP_RADIUS_M + 3 * MAX_OFFSET_M)[0][0]  # too far from path
    frame_velocity_xy[2] *= -1  # driving the wrong way
    labels = _assign(frame_xy, frame_velocity_xy, reference)
    assert list(labels) == [LABEL_TRAIN, LABEL_OFF_SEGMENT, LABEL_OFF_SEGMENT]


def test_reference_stays_float64_at_large_offsets():
    reference, enu_xy = _reference()
    assert reference.xy_local_m.dtype == np.float64
    # Local frame is relative to the first sample: millimetre precision despite the 6e5 m offset.
    assert reference.xy_local_m[0].tolist() == [0.0, 0.0]
    assert abs(reference.xy_local_m[1, 0] - (enu_xy[1, 0] - enu_xy[0, 0])) < 1e-9


def test_moving_frame_on_a_stopped_reference_stretch_is_not_off_segment():
    # Reference drive stopped at arc ~200 m: duplicated samples there. Reference heading must come from the path
    # geometry (direction to the next distinct sample), not from the zero stopped velocity.
    angle_rad = np.linspace(0, 2 * np.pi, 2000, endpoint=False)
    stop_index = int(np.argmin(np.abs(angle_rad * LOOP_RADIUS_M - 200.0)))
    angle_rad = np.insert(angle_rad, stop_index, np.full(STOPPED_SAMPLE_COUNT, angle_rad[stop_index]))
    xy, _ = _loop(angle_rad)
    reference = build_reference(xy, REFERENCE_HEADING_LOOKAHEAD_M)
    frame_xy, frame_velocity_xy = _loop(np.array([200.0 / LOOP_RADIUS_M]))
    assert list(_assign(frame_xy, frame_velocity_xy, reference)) == [LABEL_TRAIN]


SPEEDS_MPS = np.array([4.0, 8.0, 8.0, 8.0, 12.0])
HORIZON_SECONDS = 8.4  # (2 s past + 6.4 s future) in the real config; any value works for the pure helper
SIGHT_SECONDS = 1.0


def test_buffer_metres_is_the_lower_bound():
    derived = buffer_metres_from_speeds(SPEEDS_MPS, HORIZON_SECONDS, SIGHT_SECONDS)
    assert derived["buffer_m"] == pytest.approx(HORIZON_SECONDS * np.percentile(SPEEDS_MPS, 95)
                                                + SIGHT_SECONDS * np.median(SPEEDS_MPS))


def test_cli_refuses_null_camera_sight_seconds(tmp_path):
    config_path = tmp_path / "segments.yaml"
    config_path.write_text("heldout_segment_arc_m: [1, 2]\n"
                           "camera_sight_seconds: null\nmax_segment_offset_m: 1\nmax_heading_diff_deg: 1\n"
                           "min_heading_speed_mps: 1\nreference_heading_lookahead_m: 1\nreference_drive: x\n")
    with pytest.raises(SystemExit, match="camera_sight_seconds"):
        main(["--segments-config", str(config_path)])
