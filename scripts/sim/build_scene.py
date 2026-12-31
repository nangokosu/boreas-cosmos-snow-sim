"""Build all simulator scenes of one 20 s clip, on one GPU machine.

download -> convert -> labels -> car detection -> tracks -> reconstruction without and with cars -> export of both
scenes -> donor car bake -> the hazard scenes. A step gets a done marker only after its output was checked; a rerun
skips finished steps and redoes the rest from empty output folders. Stops at the first failure with the log path.

    python scripts/sim/build_scene.py --recording R --start-us T --name NAME --root N [--work-dir W] \
        [--stop-after STEP] [--dry-run]

Under the work folder W (default N): boreas_raw/ (raw files, shared by the clips) and builds/NAME/ with clip.json,
timings.csv, done/, logs/, the intermediate folders and scenes/<scene>/NAME_<scene>_<clip>.usdz; a hazard scene has a
hazard.json beside it, or only hazard.json {"skipped": reason} when it makes no sense. The command line builds
validation clips only: the closed-loop eval builds test clips by calling build_scene() with its caller name.
"""

import argparse
import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

import boreas_to_ncore
import pick_clips
import plant_car

CODE_DIR = Path(__file__).resolve().parents[2]
HOST_DIR = CODE_DIR / "scripts" / "sim" / "host"
RAW_FOLDER = "boreas_raw"
NAME_PATTERN = re.compile(r"[A-Za-z0-9_-]+")
# Runs a step's main(argv, caller=...) in that step's own Python environment, so no command line carries the caller.
CALL_MAIN = ("import importlib,sys; importlib.import_module(sys.argv[1]).main(sys.argv[3:], caller=sys.argv[2] or None)")
# NuRec configs and label step, as in the queues that built the first scenes (2026-12-26)
VARIANTS = {"no_cars": ("remove", "apps/AV/NV/3dgut_static.yaml"),
            "with_cars": ("tracks", "apps/AV/NV/3dgut_dynamic_unstructured_lidar.yaml")}
LABEL_FILE_COUNT = 4
HAZARD_SOURCE = "with_cars"
# plant_car.py's refusals of a hazard that makes no sense on this clip: that scene is skipped, any other error stops
SKIP_PREFIXES = ("ValueError: unavoidable", "ValueError: the car leaves the recorded path")
NO_CAR_REASON = "no movable car in the clip: the scene has no layer the donor car can be baked into"
GPU_POLL_S = 1  # how often a busy GPU is looked at again
BYTES_PER_GIB = 1024 ** 3


@dataclass
class Step:
    """One resumable step: outputs are removed before it (re)runs, check() raises when the result is bad."""

    name: str
    outputs: list
    check: object
    command: list | None = None
    environment: dict = field(default_factory=dict)
    action: object = None  # called with the log path instead of running command
    precheck: object = None  # raises before anything is touched when the step must not start (GPU steps)


def run_command(command, log_path: Path, environment: dict) -> None:
    """Run command from the code folder with its output in the log."""
    with log_path.open("w") as log_file:
        subprocess.run(command, cwd=CODE_DIR, env={**os.environ, **environment}, stdin=subprocess.DEVNULL,
                       stdout=log_file, stderr=subprocess.STDOUT, check=True)


def compute_pids() -> list:
    """Process ids computing on the GPU, this program's own steps being over when it asks."""
    query = ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"]
    return subprocess.run(query, capture_output=True, text=True, check=True).stdout.split()


def require_free_gpu_and_disk(root: Path, min_free_gib, gpu_wait_s) -> None:
    """Nothing else may be computing on the GPU, and the work disk must have room.

    A process of ours that just ended stays on the GPU for a moment, so a busy GPU is looked at for gpu_wait_s.
    """
    deadline = time.monotonic() + gpu_wait_s
    while (pids := compute_pids()) and time.monotonic() <= deadline:
        time.sleep(GPU_POLL_S)
    if pids:
        raise RuntimeError(f"the GPU is in use by process {', '.join(pids)}; run again when it is free")
    free_gib = shutil.disk_usage(root).free / BYTES_PER_GIB
    if free_gib < min_free_gib:
        raise RuntimeError(f"only {free_gib:.1f} GiB free under {root}, {min_free_gib} needed")


def run_steps(steps, build_dir: Path, root: Path, stop_after=None, runner=run_command) -> None:
    """Run the unfinished steps in order; once one runs, the later steps count as unfinished too."""
    markers = [build_dir / "done" / f"{step.name}.json" for step in steps]
    timings_path = build_dir / "timings.csv"
    (build_dir / "done").mkdir(parents=True, exist_ok=True)
    (build_dir / "logs").mkdir(exist_ok=True)
    if not timings_path.exists():
        timings_path.write_text("step,status,seconds,free_gib_before,free_gib_after\n")
    redo = False
    for step_index, step in enumerate(steps):
        if markers[step_index].exists() and not redo:
            print(f"done already: {step.name}")
        else:
            redo = True
            for marker in markers[step_index:]:
                marker.unlink(missing_ok=True)
            run_one(step, build_dir, root, timings_path, runner)
            markers[step_index].write_text(json.dumps({"step": step.name}))
        if step.name == stop_after:
            return


def run_one(step: Step, build_dir: Path, root: Path, timings_path: Path, runner) -> None:
    """Empty the step's outputs, run it, check it and record its wall time and the disk space."""
    if step.precheck:
        try:
            step.precheck()
        except Exception as error:
            raise SystemExit(f"step {step.name} not started: {error}") from error
    for output in step.outputs:
        if not output.resolve().is_relative_to(root.resolve()):
            raise ValueError(f"{output} is outside {root}")
        if output.is_dir():
            shutil.rmtree(output)
        else:
            output.unlink(missing_ok=True)
    log_path = build_dir / "logs" / f"{step.name}.log"
    free_before = shutil.disk_usage(root).free / BYTES_PER_GIB
    print(f"running: {step.name} (log {log_path})", flush=True)
    start_s, status = time.monotonic(), "failed"
    try:
        if step.action:
            step.action(log_path)
        else:
            runner(step.command, log_path, step.environment)
        step.check()
        status = "done"
    except Exception as error:
        raise SystemExit(f"step {step.name} failed: {error}; log {log_path}") from error
    finally:
        free_after = shutil.disk_usage(root).free / BYTES_PER_GIB
        with timings_path.open("a") as timings_file:
            timings_file.write(f"{step.name},{status},{time.monotonic() - start_s:.1f},"
                               f"{free_before:.2f},{free_after:.2f}\n")


def require_files(*paths) -> None:
    """Each path is a readable, non-empty file."""
    for path in paths:
        with path.open("rb") as handle:
            if not handle.read(1):
                raise OSError(f"{path} is empty")


def require_usdz(path: Path) -> None:
    """A scene is a readable zip archive."""
    with zipfile.ZipFile(path) as scene:
        if not scene.namelist():
            raise OSError(f"{path} holds nothing")


def record_skip(scene: Path, reason, **details) -> None:
    """hazard.json in the folder of a scene that is deliberately not built."""
    print(f"skipped: {scene.parent.name}: {reason}", flush=True)
    scene.parent.mkdir(parents=True, exist_ok=True)
    (scene.parent / "hazard.json").write_text(json.dumps({"skipped": reason, **details}, indent=2))


def require_scene_or_skip(scene: Path) -> None:
    """The scene is readable, or its hazard.json says why there is none."""
    record = scene.parent / "hazard.json"
    if not (record.exists() and "skipped" in json.loads(record.read_text())):
        require_usdz(scene)


class Builder:
    """The steps of one clip: where everything lives and how each tool is called."""

    def __init__(self, recording, start_us, name, root: Path, work_dir: Path, caller, configs: dict, runner):
        self.recording, self.start_us, self.name, self.caller, self.configs = recording, start_us, name, caller, configs
        self.runner = runner
        self.root, self.clip = root, f"{recording}_{start_us}"
        self.boreas = work_dir / RAW_FOLDER
        self.build = work_dir / "builds" / name
        self.scenes = self.build / "scenes"
        self.renderer_tmp = root / "renderer" / "tmp"
        self.segments_json = CODE_DIR / "data" / "processed" / "segments.json"

    def python(self, venv, *arguments) -> list:
        """A command in one of the Python environments under root."""
        return [str(self.root / venv / "bin" / "python"), "-B", *map(str, arguments)]

    def module(self, venv, module, *arguments) -> list:
        """module.main(arguments, caller=this caller) in one of the environments."""
        return self.python(venv, "-c", CALL_MAIN, module, self.caller or "", *arguments)

    def code_environment(self) -> dict:
        """The import path of the steps' Python code, and the root folder for the shell scripts."""
        paths = (CODE_DIR / "src", CODE_DIR / "scripts" / "sim", HOST_DIR)
        return {"PYTHONPATH": ":".join(map(str, paths)), "BOREAS_CL_ROOT": str(self.root),
                "TRITON_HOME": str(self.root / "cache")}

    def step(self, name, outputs, check, command=None, environment=None, action=None, uses_gpu=False) -> Step:
        """A Step with the code environment."""
        def precheck():
            settings = self.configs["closed_loop"]
            require_free_gpu_and_disk(self.root, settings["scene_building"]["min_free_gib"],
                                      settings["closed_loop_eval"]["gpu_idle_wait_s"])

        return Step(name, outputs, check, command, {**self.code_environment(), **(environment or {})}, action,
                    precheck if uses_gpu else None)

    def run_name(self, suffix) -> str:
        """A folder name under runs/ and renderer/tmp/, which all work folders share."""
        return f"build_{self.name}_{self.clip}_{suffix}"

    def scene_path(self, scene_name) -> Path:
        """The .usdz of one scene of this clip."""
        return self.scenes / scene_name / f"{self.name}_{scene_name}_{self.clip}.usdz"

    def ncore_dir(self, variant) -> Path:
        """The folder NuRec sees as /mnt/nre-data for this conversion ("" = as recorded)."""
        return self.build / ("ncore" + (f"_{variant}" if variant else ""))

    def download(self) -> Step:
        """Raw files of the clip, fetched after the role check (host/fetch_clip.py)."""
        drive = self.boreas / f"boreas-{self.recording}"

        def check():
            require_files(drive / "applanix" / "camera_poses.csv")
            for folder in ("camera", "lidar"):
                if not any((drive / folder).iterdir()):
                    raise OSError(f"{drive / folder} is empty")

        # no outputs: the drive folder is shared by its clips, and the fetch resumes by file size
        return self.step("download", [], check, self.module(
            "venv_ncore", "fetch_clip", "--recording", self.recording, "--start-us", self.start_us, "--output-dir",
            self.boreas))

    def record_handover_speed(self) -> Step:
        """clip.json gets the human's speed at the handover: hazards with a planted car need a moving human."""

        def action(log_path):
            import numpy as np

            from boreas_cosmos_diffusion import boreas_io
            from boreas_cosmos_diffusion.data_prep import SEQUENCE_PREFIX

            track = boreas_io.load_camera_track(self.boreas, SEQUENCE_PREFIX + self.recording)
            handover_us = self.start_us + int(self.configs["closed_loop"]["clip_rule"]["handover_s"]
                                              * pick_clips.MICROSECONDS_PER_SECOND)
            speed_mps = float(np.interp(float(handover_us - self.start_us),
                                        (track.timestamps_us - self.start_us).astype(float),
                                        np.linalg.norm(track.velocities_enu[:, :2], axis=1)))
            record = json.loads((self.build / "clip.json").read_text())
            partial_path = self.build / "clip.json.tmp"  # a kill mid-write must not leave invalid JSON
            partial_path.write_text(json.dumps({**record, "handover_speed_mps": speed_mps}, indent=2))
            os.replace(partial_path, self.build / "clip.json")
            log_path.write_text(f"speed at the handover: {speed_mps} m/s\n")

        return self.step("handover_speed", [], lambda: self.handover_speed_mps(), action=action)

    def handover_speed_mps(self) -> float:
        """As recorded in clip.json."""
        return json.loads((self.build / "clip.json").read_text())["handover_speed_mps"]

    def convert(self, variant) -> Step:
        """NCore dataset of the clip: as recorded, or with the movable things removed / replaced by tracked boxes."""
        output = self.ncore_dir(variant) / self.clip
        arguments = ["--recording", self.recording, "--start-us", self.start_us, "--boreas-root", self.boreas,
                     "--output-dir", output, "--segments-json", self.segments_json]
        if variant:
            mode = VARIANTS[variant][0]
            arguments += ["--vehicles", mode, "--labels-dir", self.ncore_dir("") / self.clip]
            if mode == "tracks":
                arguments += ["--tracks", self.build / "tracks" / "tracks.json"]

        def check():
            require_files(output / f"{self.clip}.json", *sorted(output.glob(f"{self.clip}.ncore4*.zarr.itar")))
            if not list(output.glob("*.zarr.itar")):
                raise OSError(f"{output} has no store")

        return self.step(f"{variant}_convert" if variant else "convert", [output], check,
                         self.module("venv_ncore", "boreas_to_ncore", *arguments))

    def labels(self, variant) -> Step:
        """NuRec tools' label files beside a conversion's manifest."""
        ncore_dir = self.ncore_dir(variant)
        label_name = f"{variant}_labels" if variant else "labels"
        temporary = self.renderer_tmp / self.run_name(label_name)
        command = ["bash", str(HOST_DIR / "renderer.sh"), "ncore-aux-data", "--dataset-path",
                   f"/mnt/nre-data/{self.clip}/{self.clip}.json", "--output-dir", f"/tmp/{temporary.name}",
                   "--camera-id", boreas_to_ncore.CAMERA_ID, "--store-meta", "--no-seg-logits", "--lidar-seg-camvis"]

        def action(log_path):
            temporary.mkdir(parents=True)
            self.runner(command, log_path, {**self.code_environment(), "SCENES": str(ncore_dir),
                                            "ROOTFS": str(self.root / "nurec_tools" / "rootfs"),
                                            "ENTRY": "/app/apps/nurec_tools"})
            for label_file in temporary.rglob("*.aux.*"):
                label_file.rename(ncore_dir / self.clip / label_file.name)

        def check():
            found = sorted((ncore_dir / self.clip).glob("*.aux.*"))
            if len(found) != LABEL_FILE_COUNT:
                raise OSError(f"expected {LABEL_FILE_COUNT} label files in {ncore_dir / self.clip}, got {len(found)}")
            require_files(*found)

        return self.step(label_name, [temporary, *(ncore_dir / self.clip).glob("*.aux.*")], check, action=action,
                         uses_gpu=True)

    def detect(self) -> Step:
        """CenterPoint boxes on the clip's lidar (GPU)."""
        output = self.build / "detections" / "detections.npz"
        settings = self.configs["closed_loop"]["car_detection"]
        weights = self.root / "cache" / "centerpoint" / settings["weights_revision"] / "model.safetensors"

        def check():
            import numpy as np

            with np.load(output) as table:
                if not len(table["processed_scan_times_us"]):
                    raise OSError(f"{output} holds no scan")

        return self.step("detect", [output], check, self.module(
            "venv_detect", "detect_vehicles", "--recording", self.recording, "--start-us", self.start_us,
            "--boreas-root", self.boreas, "--segments-json", self.segments_json, "--weights", weights,
            "--output", output), uses_gpu=True)

    def tracks(self) -> Step:
        """Camera-confirmed car tracks and an overlay video."""
        output_dir = self.build / "tracks"
        return self.step("tracks", [output_dir], lambda: json.loads((output_dir / "tracks.json").read_text()),
                         self.module("venv_ncore", "vehicle_tracks", "--detections",
                                     self.build / "detections" / "detections.npz", "--ncore-manifest",
                                     self.ncore_dir("") / self.clip / f"{self.clip}.json", "--labels-dir",
                                     self.ncore_dir("") / self.clip, "--output", output_dir / "tracks.json",
                                     "--overlay", output_dir / "tracks.mp4"))

    def reconstruct(self, variant) -> Step:
        """NuRec training (GPU)."""
        run_name = self.run_name(variant)
        run_dir, temporary = self.root / "runs" / run_name, self.renderer_tmp / run_name

        def check():
            exit_line = (run_dir / "exit.txt").read_text()
            if not exit_line.startswith("RECON_EXIT 0 "):
                raise OSError(f"{exit_line.strip()}; see {run_dir / 'train.log'}")
            found = list(temporary.rglob("last.usdz"))
            if len(found) != 1:
                raise OSError(f"expected one last.usdz under {temporary}, got {len(found)}")

        return self.step(f"{variant}_recon", [run_dir, temporary], check,
                         ["bash", str(HOST_DIR / "recon.sh"), self.clip, run_name,
                          "dataset.valid_pixels_frame_mask_params.classes=[without_vehicles]"],
                         {"RECON_NCORE_DIR": str(self.ncore_dir(variant)), "RECON_VALID_METHOD": "EGO_FRAMEMASKS",
                          "RECON_CONFIG": VARIANTS[variant][1]}, uses_gpu=True)

    def export(self, variant) -> Step:
        """The scene folder AlpaSim loads."""
        scene = self.scene_path(variant)

        def action(log_path):
            (source,) = (self.renderer_tmp / self.run_name(variant)).rglob("last.usdz")
            scene.parent.mkdir(parents=True)
            scene.hardlink_to(source)
            log_path.write_text(f"{source} -> {scene}\n")

        return self.step(f"{variant}_export", [scene.parent], lambda: require_usdz(scene), action=action)

    def has_movable_car(self) -> bool:
        """Whether the hazard source scene holds a car with gaussians of its own. Without one, NuRec leaves the
        rigid-car layer out of the scene, and the donor car can only be baked into that layer."""
        with zipfile.ZipFile(self.scene_path(HAZARD_SOURCE)) as scene:
            (sequence,) = json.loads(scene.read(plant_car.TRACKS_NAME)).values()
        return any(plant_car.MOVABLE_FLAG in flags for flags in sequence["tracks_data"]["tracks_flags"])

    def bake_donor_car(self) -> list:
        """The once-per-scene bake of the donor car into the hazard source scene (plant_car.py DONOR_STEPS step 2)."""
        scene = self.scene_path("donor_baked")
        temporary = self.renderer_tmp / self.run_name("donor")
        source = self.scene_path(HAZARD_SOURCE)
        command = ["bash", str(HOST_DIR / "renderer.sh"), "compile-asset-edits", "--artifact-path",
                   f"/mnt/nre-data/{source.parent.name}/{source.name}", "--asset-edits-yaml",
                   f"/tmp/{temporary.name}/asset_edits.yaml", "--output", f"/tmp/{temporary.name}/{source.name}"]

        def action(log_path):
            if not self.has_movable_car():
                log_path.write_text(NO_CAR_REASON + "\n")
                return record_skip(scene, NO_CAR_REASON)
            donor = self.root / "donor_car" / "donor.ply"
            expected = self.configs["closed_loop"]["hazards"]["donor_car"]["sha256"]
            found = hashlib.sha256(donor.read_bytes()).hexdigest() if donor.is_file() else None
            if found != expected:
                problem = "is missing" if found is None else f"has sha256 {found}, the config's donor car has {expected}"
                raise ValueError(
                    f"{donor} {problem}. The donor car is not published; cut your own: "
                    f"if {donor.parent} exists, move it aside first (it is never overwritten), then run "
                    f"{self.root}/venv_alpasim/bin/python scripts/sim/plant_car.py SOURCE_SCENE.usdz {donor.parent} "
                    f"--export-donor TRACK_ID (a car of a with_cars scene, see hazards.donor_car); set "
                    f"hazards.donor_car.sha256 in configs/closed_loop.yaml to `sha256sum {donor}`, put "
                    "`sha256sum configs/closed_loop.yaml` under closed_loop.yaml in configs/frozen_settings.json, "
                    "and commit both")
            shutil.copytree(donor.parent, temporary)
            self.runner(command, log_path, {**self.code_environment(), "SCENES": str(self.scenes)})
            scene.parent.mkdir(parents=True)
            (temporary / source.name).rename(scene)

        return [self.step("donor_bake", [temporary, scene.parent], lambda: require_scene_or_skip(scene),
                          action=action, uses_gpu=True)]

    def hazards(self) -> list:
        """One step per hazard scene: each level of both hazards, and a stopped car on a snow-slippery road."""
        settings = self.configs["closed_loop"]["hazards"]
        levels, slippery_level = settings["needed_braking_mps2"], settings["slippery_needed_braking_mps2"]
        cases = [(f"{hazard}_{level:g}", hazard, level, None)
                 for hazard in ("stopped_car", "braking_car") for level in levels]
        cases.append((f"stopped_car_slippery_{slippery_level:g}", "stopped_car", slippery_level, "snow"))
        return [self.hazard(*case) for case in cases]

    def hazard(self, scene_name, hazard, level, road_grip) -> Step:
        """plant_car.py on the baked scene, or a recorded reason why this scene is skipped."""
        scene = self.scene_path(scene_name)
        rule = self.configs["closed_loop"]["clip_rule"]
        command = self.python("venv_alpasim", CODE_DIR / "scripts" / "sim" / "plant_car.py",
                              self.scene_path("donor_baked"), scene, "--hazard", hazard, "--level", level,
                              *(["--road-grip", road_grip] if road_grip else []), "--policy-start-s",
                              rule["handover_s"], "--ego-length-m", rule["ego_length_m"], "--ego-x-offset-m",
                              rule["ego_x_offset_m"])

        def skip(reason):
            record_skip(scene, reason, hazard=hazard, level_mps2=level)

        def action(log_path):
            donor_scene = self.scene_path("donor_baked")
            if not donor_scene.exists():
                # the bake's own reason; a scene lost after its marker has no record and fails here
                reason = json.loads((donor_scene.parent / "hazard.json").read_text())["skipped"]
                log_path.write_text(reason + "\n")
                return skip(reason)
            limit_mps = self.configs["data_prep"]["visual_check"]["stopped_max_speed_mps"]
            if self.handover_speed_mps() < limit_mps:
                reason = f"the human stands at the handover ({self.handover_speed_mps()} m/s < {limit_mps} m/s)"
                log_path.write_text(reason + "\n")
                return skip(reason)
            try:
                self.runner(command, log_path, self.code_environment())
            except subprocess.CalledProcessError:
                last_line = (log_path.read_text().strip().splitlines() or [""])[-1]
                if not last_line.startswith(SKIP_PREFIXES):
                    raise
                skip(last_line)

        return self.step(scene_name, [scene.parent], lambda: require_scene_or_skip(scene), command, action=action)

    def steps(self) -> list:
        """All steps in order."""
        steps = [self.download(), self.record_handover_speed(), self.convert(""), self.labels(""), self.detect(),
                 self.tracks()]
        for variant in VARIANTS:
            steps += [self.convert(variant), self.labels(variant), self.reconstruct(variant), self.export(variant)]
        return steps + self.bake_donor_car() + self.hazards()


def resolve_folders(root, work_dir=None) -> tuple:
    """(root, work folder) as absolute paths; the work folder defaults to the root and must lie under it."""
    root = Path(root).resolve()
    work_dir = Path(work_dir).resolve() if work_dir else root
    if not work_dir.is_relative_to(root):
        raise ValueError(f"the work folder {work_dir} must lie under the root {root}")
    return root, work_dir


def fetch_poses(recording, root: Path, caller=None, work_dir: Path = None) -> Path:
    """Fetch one recording's camera poses and calibration only, so clips can be picked before any is downloaded.

    Args:
        caller: as for build_scene(): a test drive needs boreas_to_ncore.CLOSED_LOOP_EVAL_CALLER.

    Returns:
        The raw-file folder that build_scene uses under this work folder (pick_clips' boreas_root).
    """
    configs = pick_clips.load_configs(CODE_DIR / "configs")
    boreas_to_ncore.require_drive(recording, configs["splits"], caller)  # before anything is written or fetched
    boreas_root = resolve_folders(root, work_dir)[1] / RAW_FOLDER
    sys.path.append(str(HOST_DIR))
    import fetch_clip  # deferred: it needs pyboreas

    fetch_clip.fetch_poses(recording, boreas_root)
    return boreas_root


def build_scene(recording, start_us, name, root: Path, caller=None, work_dir: Path = None, stop_after=None,
                dry_run=False, run_command=run_command) -> Path:
    """Build (or finish building) all scenes of one clip and return its build folder.

    Args:
        caller: None for a command line; the closed-loop eval passes boreas_to_ncore.CLOSED_LOOP_EVAL_CALLER, the only
            name that may build a test clip.
    """
    configs = pick_clips.load_configs(CODE_DIR / "configs")
    boreas_to_ncore.require_drive(recording, configs["splits"], caller)  # before anything is written or fetched
    if not NAME_PATTERN.fullmatch(name):
        raise ValueError(f"the name must match {NAME_PATTERN.pattern}: {name!r}")
    root, work_dir = resolve_folders(root, work_dir)
    builder = Builder(recording, start_us, name, root, work_dir, caller, configs, run_command)
    steps = builder.steps()
    if stop_after and stop_after not in [step.name for step in steps]:
        raise ValueError(f"no step {stop_after!r}: {[step.name for step in steps]}")
    if dry_run:
        print(f"caller: {caller}; build folder: {builder.build}")
        for step in steps:
            print(f"{step.name}: {shlex.join(step.command) if step.command else '(see build_scene.py)'}")
        return builder.build

    clip = {"recording": recording, "start_us": start_us, "name": name}
    record_path = builder.build / "clip.json"
    if record_path.exists():
        saved = json.loads(record_path.read_text())
        if {key: saved[key] for key in clip} != clip:
            raise ValueError(f"{builder.build} holds another clip: {saved}")
    else:
        builder.build.mkdir(parents=True, exist_ok=True)
        record_path.write_text(json.dumps(clip, indent=2))
    run_steps(steps, builder.build, root, stop_after, run_command)
    return builder.build


def main(argv=None) -> None:
    """CLI: validation clips only (no option carries a caller name)."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--recording", required=True)
    parser.add_argument("--start-us", type=int, required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--root", type=Path, required=True, help="the folder with the renderer and environments")
    parser.add_argument("--work-dir", type=Path, help="folder under root for raw files and builds (default: root)")
    parser.add_argument("--stop-after", help="name of the last step to run")
    parser.add_argument("--dry-run", action="store_true", help="print the steps, run nothing")
    args = parser.parse_args(argv)
    build_scene(args.recording, args.start_us, args.name, args.root, work_dir=args.work_dir,
                stop_after=args.stop_after, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
