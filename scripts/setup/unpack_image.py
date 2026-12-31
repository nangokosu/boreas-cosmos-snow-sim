"""Unpack a public nvcr.io image into a plain folder, without Docker. Usage: unpack_image.py REPO TAG DEST

DEST/blobs holds the verified layers (removed at the end), DEST/rootfs the files, DEST/config.json the image settings.
"""
import hashlib, http.client, json, shutil, subprocess, sys, tarfile, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPOSITORY, TAG, DEST = sys.argv[1], sys.argv[2], Path(sys.argv[3]).resolve()
AGENT = {"User-Agent": "boreas-cosmos-diffusion/0.1"}
ACCEPT = ",".join(["application/vnd.oci.image.index.v1+json", "application/vnd.docker.distribution.manifest.list.v2+json",
                   "application/vnd.oci.image.manifest.v1+json", "application/vnd.docker.distribution.manifest.v2+json"])
CHUNK_BYTES = 1 << 20
DOWNLOAD_ATTEMPTS = 5
RETRY_WAIT_SECONDS = 5  # first wait, doubled after each failure, so a rate limit (HTTP 429) is slowed down
WHITEOUT, OPAQUE = ".wh.", ".wh..wh..opq"
ROOTFS, BLOBS = DEST / "rootfs", DEST / "blobs"


def token():
    """An anonymous pull token for the repository."""
    url = f"https://nvcr.io/proxy_auth?scope=repository:{REPOSITORY}:pull"
    return json.load(urllib.request.urlopen(urllib.request.Request(url, headers=AGENT)))["token"]


def fetch(path):
    """One registry request, with a fresh token."""
    # Unredirected header: the auth token must not follow the redirect to the storage host.
    request = urllib.request.Request(f"https://nvcr.io/v2/{REPOSITORY}/{path}", headers={**AGENT, "Accept": ACCEPT})
    request.add_unredirected_header("Authorization", f"Bearer {token()}")
    return urllib.request.urlopen(request, timeout=60)


def download(descriptor):
    """Save one blob under its digest; a finished file is reused, a failed or wrong download is retried."""
    target = BLOBS / descriptor["digest"].replace(":", "_")
    if target.exists() and target.stat().st_size == descriptor["size"]:
        return target
    partial = target.with_suffix(".part")
    for attempt_number in range(DOWNLOAD_ATTEMPTS):
        digest = hashlib.sha256()
        try:
            with fetch(f"blobs/{descriptor['digest']}") as response, partial.open("wb") as output:
                while chunk := response.read(CHUNK_BYTES):
                    digest.update(chunk)
                    output.write(chunk)
            # a connection closed early can end the read without an exception; only this check shows it
            if f"sha256:{digest.hexdigest()}" != descriptor["digest"]:
                raise ValueError(f"wrong checksum for {descriptor['digest']}")
            break
        # stalled, dropped, incomplete or wrong download
        except (OSError, ValueError, http.client.HTTPException) as error:
            print("retry after", error, flush=True)
            if attempt_number == DOWNLOAD_ATTEMPTS - 1:
                raise
            time.sleep(RETRY_WAIT_SECONDS * 2 ** attempt_number)
    partial.rename(target)
    return target


def remove(path):
    """Delete a file, link or folder of the image, if it is there."""
    if path.is_symlink() or path.is_file():
        path.unlink()
    elif path.is_dir():
        shutil.rmtree(path)


def extract(blob):
    """Apply one layer: first its deletion markers, then its files. Only ROOTFS is writable, so no link can escape it."""
    with tarfile.open(blob, "r|*") as layer:
        markers = [Path(member.name) for member in layer if Path(member.name).name.startswith(WHITEOUT)]
    for marker in markers:
        folder = ROOTFS / marker.parent
        if not folder.resolve().is_relative_to(ROOTFS):
            raise ValueError(f"marker outside the image: {marker}")
        for path in (list(folder.iterdir()) if folder.is_dir() else []) if marker.name == OPAQUE \
                else [folder / marker.name[len(WHITEOUT):]]:
            remove(path)
    subprocess.run(["bwrap", "--ro-bind", "/", "/", "--dev", "/dev", "--bind", ROOTFS, ROOTFS, "tar", "-xzf", blob,
                    "-C", ROOTFS, "--no-same-owner", "--delay-directory-restore", "--exclude=.wh.*", "--exclude=dev/*"],
                   check=True)


BLOBS.mkdir(parents=True, exist_ok=True)
manifest = json.load(fetch(f"manifests/{TAG}"))
if "manifests" in manifest:
    digest = next(entry["digest"] for entry in manifest["manifests"] if entry["platform"]["architecture"] == "amd64")
    manifest = json.load(fetch(f"manifests/{digest}"))
shutil.copy(download(manifest["config"]), DEST / "config.json")
with ThreadPoolExecutor(4) as pool:
    # An image may list one layer twice; two threads must not write the same file.
    unique = {layer["digest"]: layer for layer in manifest["layers"]}
    files = dict(zip(unique, pool.map(download, unique.values())))
blobs = [files[layer["digest"]] for layer in manifest["layers"]]
print("downloaded", len(blobs), "layers", flush=True)
if ROOTFS.exists():
    raise SystemExit("rootfs exists: remove it first")
ROOTFS.mkdir()
for layer_number, blob in enumerate(blobs, start=1):
    extract(blob)
    print("layer", layer_number, "of", len(blobs), flush=True)
shutil.rmtree(BLOBS)
print("done")
