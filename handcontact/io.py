"""Small, atomic, resumable experiment artifacts. The config uses the JSON subset of YAML."""

import argparse
import gzip
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from importlib.metadata import version
from pathlib import Path

from .adapters import ROOT, read


def options(description, methods=False):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/milestone_1.yaml")
    if methods:
        parser.add_argument("--methods", default="all", help="all or a comma-separated list")
    args = parser.parse_args()
    config = read(args.config)
    out = ROOT / config["output"]
    out.mkdir(parents=True, exist_ok=True)
    return config, out, args


def encode(row):
    return json.dumps(
        row, default=lambda x: x.tolist(), sort_keys=True, separators=(",", ":"), allow_nan=False
    )


def save(path, data):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        try:
            if path.suffix == ".gz":
                with gzip.GzipFile(
                    filename="", fileobj=f, mode="wb", mtime=0, compresslevel=4
                ) as z:
                    for row in data:
                        z.write((encode(row) + "\n").encode())
            else:
                f.write((json.dumps(data, indent=2, allow_nan=False) + "\n").encode())
            f.flush()
            os.fsync(f.fileno())
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
    tmp.replace(path)


def rows(path):
    with gzip.open(path, "rt") as f:
        yield from map(json.loads, f)


def digest(paths, config):
    h = hashlib.sha256(encode(config).encode())
    for path in sorted(paths):
        h.update(path.name.encode())
        h.update(path.read_bytes())
    return h.hexdigest()


def metadata(config):
    package = ROOT / "handcontact"
    scripts = ROOT / "scripts"
    source = list(package.glob("*.py")) + list(scripts.glob("*.py"))
    return dict(
        config=config,
        python=sys.version,
        commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        source_sha256=digest(source, config),
        dependencies={
            name: version(name)
            for name in ("torch", "numpy", "scipy", "opencv-python-headless", "plotly")
        },
    )


def data_digest(config):
    inputs = [ROOT / "handcontact" / f"{name}.py" for name in ("geometry", "adapters", "synthetic")]
    inputs.extend((ROOT / "outputs/hamer").glob("*/baseline_hand.json"))
    inputs.append(ROOT / "outputs/hamer/camera.json")
    return digest(inputs, config)


def dataset(config, out):
    manifest = read(out / "dataset.json")
    if manifest["input_sha256"] != data_digest(config):
        raise ValueError("Config or templates changed. Regenerate the benchmark.")
    obs = rows(out / "observations.jsonl.gz")
    truth = rows(out / "references.jsonl.gz")
    pairs = list(zip(obs, truth, strict=True))
    if len(pairs) != manifest["count"] or any(a["id"] != b["id"] for a, b in pairs):
        raise ValueError("Incomplete or mismatched benchmark files")
    return pairs
