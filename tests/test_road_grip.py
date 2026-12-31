"""Tests for scripts/sim/alpasim_patches/road_grip.patch (tyre-grip limit on AlpaSim's simulated car).

Run where AlpaSim is installed, with two environment variables:
  ALPASIM_PATCHED_CONTROLLER_SRC     directory holding the patched `alpasim_controller` package
  ALPASIM_UNPATCHED_VEHICLE_MODEL    `vehicle_model.py` of AlpaSim 8f5b894, without the patch
Skips when either is unset or AlpaSim is missing.

Command (N = BOREAS_CL_ROOT, W = an empty folder holding a copy of this file under tests/):
  . scripts/sim/host/env_alpasim.sh && cd W &&
  git -C N/alpasim show 8f5b894:src/controller/alpasim_controller/vehicle_model.py > vehicle_model_unpatched.py &&
  CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 ALPASIM_PATCHED_CONTROLLER_SRC=N/alpasim/src/controller \
  ALPASIM_UNPATCHED_VEHICLE_MODEL=W/vehicle_model_unpatched.py \
  N/venv_alpasim/bin/python -m pytest -q -p no:cacheprovider --basetemp=W/pytest_tmp tests/test_road_grip.py
"""

import importlib.util
import os
import sys

import numpy as np
import pytest

PATCHED_SRC = os.environ.get("ALPASIM_PATCHED_CONTROLLER_SRC")
UNPATCHED_FILE = os.environ.get("ALPASIM_UNPATCHED_VEHICLE_MODEL")
if not (PATCHED_SRC and UNPATCHED_FILE):
    pytest.skip("patched/unpatched AlpaSim paths not set", allow_module_level=True)
pytest.importorskip("alpasim_utils")
sys.path.insert(0, PATCHED_SRC)

from alpasim_controller import vehicle_model as patched  # noqa: E402
from alpasim_controller.mpc_controller import ControllerConfig, ControllerInput  # noqa: E402
from alpasim_controller.system import create_system  # noqa: E402
from alpasim_grpc.v0 import common_pb2  # noqa: E402
from alpasim_utils.geometry import Pose, Trajectory  # noqa: E402

GRAVITY_MPS2 = 9.80665  # standard gravity
# test inputs, not scenario strengths: a snow-like grip and one far above anything the car can use
SLIPPERY_GRIP = 0.2
UNLIMITED_GRIP = 100.0
CONTROL_STEP_S = 0.1  # the simulation's control step
FULL_BRAKE_MPS2 = -9.0  # AlpaSim's hardest braking
BRAKING_SPEED_MPS = 20.0
CURVE_SPEED_MPS = 15.0
CURVE_STEERING_RAD = 0.12
CURVE_STEPS = 20
RELATIVE_FORCE_TOLERANCE = 1e-6
SUBSTEP_S = 0.01  # one integration substep, so the reported accelerations cover the whole advance
BRAKE_SHARE_OF_GRIP = 0.6  # partial braking: leaves side force in the friction circle
SLIDE_LATERAL_SPEED_MPS = 3.0  # sideways speed that puts both axles far beyond their limit
SLIDE_SUBSTEPS = 100


def load_unpatched():
    """Import the original vehicle model from its file, under its own module name."""
    spec = importlib.util.spec_from_file_location("unpatched_vehicle_model", UNPATCHED_FILE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def make_car(speed_mps, **options):
    """A car driving straight at the given speed."""
    return patched.VehicleModel(np.array([speed_mps, 0.0]), 0.0, **options)


def test_no_grip_setting_changes_nothing():
    """Unset grip gives bit-identical states to the original code; a bad grip is refused."""
    assert os.path.realpath(patched.__file__).startswith(os.path.realpath(PATCHED_SRC))
    unpatched = load_unpatched()
    random_generator = np.random.default_rng(0)
    for speed_mps in (0.0, 0.1, 3.0, 25.0):
        car = make_car(speed_mps)
        original = unpatched.VehicleModel(np.array([speed_mps, 0.0]), 0.0)
        for _ in range(50):
            control = random_generator.uniform([-0.4, -9.0], [0.4, 3.0])
            car.advance(control, CONTROL_STEP_S)
            original.advance(control, CONTROL_STEP_S)
            np.testing.assert_array_equal(car.state, original.state)
            np.testing.assert_array_equal(car.accelerations, original.accelerations)
    assert ControllerConfig().road_grip is None
    for bad_grip in (0.0, -0.3, float("nan")):
        with pytest.raises(ValueError):
            ControllerConfig(road_grip=bad_grip)


def test_full_braking_distance_matches_the_grip():
    """Stopping distance is v^2 / (2 grip g), longer by at most the actuator's v * time constant."""
    car = make_car(BRAKING_SPEED_MPS, road_grip=SLIPPERY_GRIP)
    while car.state[3] > 0:
        car.advance(np.array([0.0, FULL_BRAKE_MPS2]), CONTROL_STEP_S)
        assert -car.accelerations[0] <= SLIPPERY_GRIP * GRAVITY_MPS2 * (1 + RELATIVE_FORCE_TOLERANCE)
    ideal_m = BRAKING_SPEED_MPS**2 / (2 * SLIPPERY_GRIP * GRAVITY_MPS2)
    lag_m = BRAKING_SPEED_MPS * car.parameters.acceleration_time_constant
    assert ideal_m <= car.state[0] <= ideal_m + lag_m


def test_sharp_curve_slides_wide_only_when_slippery(tmp_path):
    """A slippery curve is wider and within grip; the controller's prediction ignores grip."""
    control = np.array([CURVE_STEERING_RAD, 0.0])
    cars = {grip: make_car(CURVE_SPEED_MPS, road_grip=grip) for grip in (None, UNLIMITED_GRIP, SLIPPERY_GRIP)}
    for _ in range(CURVE_STEPS):
        for car in cars.values():
            car.advance(control, CONTROL_STEP_S)
        # lateral force / mass at the centre of gravity must stay within grip * g
        slippery = cars[SLIPPERY_GRIP]
        lateral_mps2 = slippery.accelerations[1] + slippery.state[3] * slippery.state[5]
        assert abs(lateral_mps2) <= SLIPPERY_GRIP * GRAVITY_MPS2 * (1 + RELATIVE_FORCE_TOLERANCE)
    np.testing.assert_array_equal(cars[UNLIMITED_GRIP].state, cars[None].state)
    # left turn: the sliding car turns less and ends further outside (smaller y)
    assert cars[SLIPPERY_GRIP].state[2] < 0.5 * cars[None].state[2]
    assert cars[SLIPPERY_GRIP].state[1] < 0.5 * cars[None].state[1]

    # same controller input, grip set or not: same command; only the simulated car gets the grip
    initial_state = common_pb2.StateAtTime()
    initial_state.pose.quat.w = 1.0
    initial_state.state.linear_velocity.x = CURVE_SPEED_MPS
    reference_times_us = np.arange(0, 4_000_000, 100_000, dtype=np.uint64)
    reference = Trajectory.from_poses(
        timestamps=reference_times_us,
        poses=[
            Pose(np.array([CURVE_SPEED_MPS * time_us * 1e-6, 0, 0], np.float32), np.array([0, 0, 0, 1], np.float32))
            for time_us in reference_times_us.tolist()
        ],
    )
    commands, grips = [], []
    for grip in (None, SLIPPERY_GRIP):
        system = create_system(str(tmp_path / f"log_{grip}.csv"), initial_state, ControllerConfig(road_grip=grip))
        grips.append(system._vehicle_model.road_grip)
        controller_input = ControllerInput(cars[None].state.copy(), reference, 0)
        commands.append(system._controller_factory().compute_control(controller_input).control)
    assert grips == [None, SLIPPERY_GRIP]
    np.testing.assert_array_equal(commands[0], commands[1])


def test_braking_in_a_curve_keeps_each_axle_inside_its_friction_circle():
    """A braking, sideways-sliding car pushes with each axle's own limit and never beyond it."""
    car = make_car(CURVE_SPEED_MPS, road_grip=SLIPPERY_GRIP)
    brake_mps2 = -BRAKE_SHARE_OF_GRIP * SLIPPERY_GRIP * GRAVITY_MPS2
    car.coerce_dynamic_state(CURVE_SPEED_MPS, SLIDE_LATERAL_SPEED_MPS, 0.0, brake_mps2)
    params = car.parameters
    rear_arm_m = params.l_rig_to_cg
    front_arm_m = params.wheelbase - rear_arm_m
    for substep_index in range(SLIDE_SUBSTEPS):
        car.advance(np.array([CURVE_STEERING_RAD, brake_mps2]), SUBSTEP_S)
        longitudinal_mps2, vy_rate, yaw_acceleration = car.accelerations
        lateral_mps2 = vy_rate + car.state[3] * car.state[5]
        # axle side forces recovered from the motion (force and yaw-moment balance)
        front_force = (rear_arm_m * params.mass * lateral_mps2 + params.inertia * yaw_acceleration) / params.wheelbase
        rear_force = (front_arm_m * params.mass * lateral_mps2 - params.inertia * yaw_acceleration) / params.wheelbase
        circle = np.sqrt(SLIPPERY_GRIP**2 - (longitudinal_mps2 / GRAVITY_MPS2) ** 2)
        front_limit = params.mass * GRAVITY_MPS2 * rear_arm_m / params.wheelbase * circle
        rear_limit = params.mass * GRAVITY_MPS2 * front_arm_m / params.wheelbase * circle
        assert abs(front_force) <= front_limit * (1 + RELATIVE_FORCE_TOLERANCE)
        assert abs(rear_force) <= rear_limit * (1 + RELATIVE_FORCE_TOLERANCE)
        if substep_index == 0:  # sliding hard: both axles are at, not just under, their limits
            np.testing.assert_allclose(
                [abs(front_force), abs(rear_force)], [front_limit, rear_limit], rtol=RELATIVE_FORCE_TOLERANCE
            )
