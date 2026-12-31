"""Fetch the camera frames, lidar scans, poses and calibration of one Boreas clip from the public bucket.

    python fetch_clip.py --recording R --start-us T --output-dir D

The role check runs twice: by drive before any request, then on the poses before any camera or lidar file. Resumable:
a file with the right size is kept. Anonymous requests with a generic User-Agent.
"""

import argparse
import http.client
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import boreas_to_ncore
import pick_clips

from boreas_cosmos_diffusion import boreas_io
from boreas_cosmos_diffusion.data_prep import SEQUENCE_PREFIX

BUCKET = "https://boreas.s3.amazonaws.com/"
HEADERS = {"User-Agent": "boreas-cosmos-diffusion/0.1"}
TIMEOUT_S = 60
ATTEMPTS = 5
BACKOFF_BASE_S = 2  # waits of 1, 2, 4, 8 s: the bucket (HTTP 429) is given time, never more identity
PARALLEL_FETCHES = 8
CODE_DIR = Path(__file__).resolve().parents[3]


def get(url):
    """An anonymous request to the public bucket."""
    return urllib.request.urlopen(urllib.request.Request(url, headers=HEADERS), timeout=TIMEOUT_S)


def read(url, expected_size=None) -> bytes:
    """The body of a request, retried ever more slowly; a body of the wrong size counts as a failure."""
    for attempt_index in range(ATTEMPTS):
        try:
            data = get(url).read()
            if expected_size not in (None, len(data)):
                raise OSError(f"{url}: {len(data)} of {expected_size} bytes")
            return data
        except (OSError, http.client.HTTPException):  # HTTPError is an OSError; IncompleteRead is not
            if attempt_index == ATTEMPTS - 1:
                raise
            time.sleep(BACKOFF_BASE_S ** attempt_index)


def listing(prefix, after="", last_us=None):
    """(key, size) under a prefix, from `after` on; stops one page past last_us."""
    token = None
    while True:
        query = {"list-type": "2", "prefix": prefix, "start-after": after,
                 **({"continuation-token": token} if token else {})}
        tree = ET.fromstring(read(BUCKET + "?" + urllib.parse.urlencode(query)))
        namespace = {"s": tree.tag[1:].split("}")[0]}
        page = [(item.find("s:Key", namespace).text, int(item.find("s:Size", namespace).text))
                for item in tree.findall("s:Contents", namespace)]
        yield from page
        token = tree.findtext("s:NextContinuationToken", namespaces=namespace)
        if not token or (last_us and page and int(Path(page[-1][0]).stem) > last_us):
            return


def fetch(entry, output_dir: Path) -> int:
    """Download one (key, size) unless it is already complete; the bytes fetched."""
    key, size = entry
    target = output_dir / key
    if target.exists() and target.stat().st_size == size:
        return 0
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(read(BUCKET + urllib.parse.quote(key), size))
    return size


def fetch_all(entries, output_dir: Path) -> None:
    """Fetch the entries in parallel and report the bytes."""
    with ThreadPoolExecutor(PARALLEL_FETCHES) as pool:
        fetched = sum(pool.map(lambda entry: fetch(entry, output_dir), entries))
    print(f"fetched {fetched} bytes, {len(entries)} files wanted", flush=True)


def fetch_poses(recording, output_dir: Path) -> None:
    """Camera poses and calibration only. The caller has done the role check (build_scene.fetch_poses)."""
    root = SEQUENCE_PREFIX + recording + "/"
    fetch_all([entry for part in ("applanix/camera_poses.csv", "calib/") for entry in listing(root + part) if entry[1]],
              output_dir)


def main(argv=None, caller=None) -> None:  # None: a command line, never allowed a test drive
    """CLI: fetch one clip into output_dir/boreas-<recording>/."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--recording", required=True)
    parser.add_argument("--start-us", type=int, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    configs = pick_clips.load_configs(CODE_DIR / "configs")
    boreas_to_ncore.require_drive(args.recording, configs["splits"], caller)

    rule = pick_clips.full_rule(configs)
    margin_us = int(rule["recording_margin_s"] * pick_clips.MICROSECONDS_PER_SECOND)
    first_us = args.start_us - margin_us
    last_us = args.start_us + int(rule["clip_duration_s"] * pick_clips.MICROSECONDS_PER_SECOND) + margin_us
    root = SEQUENCE_PREFIX + args.recording + "/"
    fetch_all([entry for folder in ("applanix/", "calib/") for entry in listing(root + folder) if entry[1]],
              args.output_dir)
    boreas_to_ncore.check_clip(
        args.recording, boreas_io.load_camera_track(args.output_dir, SEQUENCE_PREFIX + args.recording), first_us,
        last_us, configs["splits"], configs["segments"], CODE_DIR / "data" / "processed" / "segments.json", caller)
    for folder in ("camera/", "lidar/"):
        found = [entry for entry in listing(root + folder, f"{root}{folder}{first_us}", last_us)
                 if first_us <= int(Path(entry[0]).stem) <= last_us]
        print(f"{folder} {len(found)} files, {sum(size for _, size in found)} bytes", flush=True)
        fetch_all(found, args.output_dir)


if __name__ == "__main__":
    main()
