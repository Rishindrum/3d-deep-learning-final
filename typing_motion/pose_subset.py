"""Prepare selected motion-capture records without downloading the full archive."""

from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import re
import tempfile
import time
from urllib.parse import quote
from zipfile import ZipFile

import requests

from .data import LAYOUT, LOG, MOTION, RECORD, dump, inventory, prepare_record

TAIL_BYTES = 65536
CHUNK_BYTES = 8 * 1024**2


def read_range(url, start, stop, size):
    """Require exactly the requested byte range, with stop exclusive."""
    headers = {"Range": f"bytes={start}-{stop - 1}"}
    expected = (start, stop - 1, size)
    for attempt in range(4):
        try:
            with requests.get(
                url, params={"range_pose": start}, headers=headers, timeout=(12, 30), stream=True
            ) as response:
                response.raise_for_status()
                match = re.fullmatch(
                    r"bytes (\d+)-(\d+)/(\d+)", response.headers.get("Content-Range", "")
                )
                if (
                    response.status_code != 206
                    or not match
                    or tuple(map(int, match.groups())) != expected
                ):
                    raise OSError(f"Unexpected response for bytes {start}-{stop - 1}")
                data = response.content
                if len(data) != stop - start:
                    raise OSError(f"Incomplete response for bytes {start}-{stop - 1}")
                return data
        except (requests.RequestException, OSError):
            if attempt == 3:
                raise
            time.sleep(1 + attempt)


def prepare_subset(data, out, *, split="validation"):
    data.mkdir(exist_ok=True, parents=True)
    for folder in ("observations", "references"):
        (out / folder).mkdir(exist_ok=True, parents=True)

    with requests.get(RECORD, timeout=20) as response:
        response.raise_for_status()
        entries = {f["key"]: f for f in response.json()["files"]}
    for name in (LAYOUT, LOG):
        local = data / name
        entry = entries[name]
        if not local.exists():
            with requests.get(f"{RECORD}/files/{quote(name)}/content", timeout=20) as response:
                response.raise_for_status()
                raw = response.content
            if (
                len(raw) != entry["size"]
                or "md5:" + hashlib.md5(raw).hexdigest() != entry["checksum"]
            ):
                raise ValueError(f"Checksum mismatch for {name}")
            local.write_bytes(raw)
        with local.open("rb") as fp:
            check = "md5:" + hashlib.file_digest(fp, "md5").hexdigest()
        if check != entry["checksum"]:
            raise ValueError(f"Checksum mismatch for cached {local}")

    size = entries[MOTION]["size"]
    endpoint = f"{RECORD}/files/{quote(MOTION)}/content"
    tail_start = size - TAIL_BYTES
    tail = read_range(endpoint, tail_start, size, size)
    with ZipFile(io.BytesIO(tail)) as archive, ZipFile(data / LOG) as logs:
        manifest = inventory(archive, logs)
        if manifest["unmatched_files"]:
            raise ValueError("Motion and log archive inventories do not match")
        selected = manifest["splits"]["train"][:3] + manifest["splits"][split]
        files = {p: archive.getinfo(manifest["motion"][p][0]) for p in selected}
        # zipfile adjusts offsets relative to the supplied tail buffer.
        boundaries = sorted(info.header_offset for info in archive.infolist())
        following = dict(zip(boundaries, boundaries[1:] + [0], strict=True))
    manifest["prepared_people"] = selected
    manifest["release_checksums"] = {key: entries[key]["checksum"] for key in (LAYOUT, LOG, MOTION)}

    def prepare_one(p):
        info = files[p]
        first = info.header_offset + tail_start
        end = following[info.header_offset] + tail_start
        # The temporary file has holes for members we never open. zipfile checks the
        # CRC while read_motion consumes the complete selected member.
        with tempfile.TemporaryFile(dir=out) as stream:
            stream.truncate(size)
            stream.seek(first)
            for start in range(first, end, CHUNK_BYTES):
                stream.write(read_range(endpoint, start, min(start + CHUNK_BYTES, end), size))
            stream.seek(tail_start)
            stream.write(tail)
            stream.flush()
            with ZipFile(stream) as motion, ZipFile(data / LOG) as logs:
                with (
                    motion.open(info.filename) as motion_rows,
                    logs.open(manifest["logs"][p][0]) as log_rows,
                ):
                    audit = prepare_record(motion_rows, log_rows, out, p)
        dump(out / f"audit-{p}.json", audit)
        print(f"Prepared {p}", flush=True)

    def prepare_missing(participant):
        expected = (out / "observations" / f"{participant}.npz", out / "references" / f"{participant}.npz", out / f"audit-{participant}.json")
        if not all(path.is_file() for path in expected):
            prepare_one(participant)

    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(prepare_missing, selected))
    dump(out / "manifest.json", manifest)
