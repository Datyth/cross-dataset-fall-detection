"""OmniFall video index, official labels and cross-subject splits."""
from __future__ import annotations

import csv
import json
import re
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
STAGED = ("caucafall", "gmdcsa24", "le2i")
DATASETS = STAGED + ("oops",)
LABEL_FILE = {"caucafall": "caucafall", "gmdcsa24": "GMDCSA24", "le2i": "le2i", "oops": "OOPS"}
FALL = 1  # OmniFall class id; 2 = fallen, 5 = lie_down, 6 = lying are all negatives


def video_id(dataset, path):
    return f"{dataset}__{re.sub(r'[^A-Za-z0-9]+', '-', path).strip('-')}"


def segments(root, dataset):
    """OmniFall path -> list of (label, start_s, end_s, subject, cam)."""
    table = defaultdict(list)
    with open(root / "labels" / f"{LABEL_FILE[dataset]}.csv") as f:
        for r in csv.DictReader(f):
            table[r["path"]].append((int(r["label"]), float(r["start"]), float(r["end"]),
                                     int(r["subject"]), int(r["cam"])))
    return dict(table)


def cs_split(root, dataset):
    """Official CS lists. OOPS repeats rows inside a part (harmless); a path in two parts would be leakage."""
    folder = root / "splits" / "cs" / ("OOPS" if dataset == "oops" else dataset)
    result = {}
    for part in ("train", "val", "test"):
        with open(folder / f"{part}.csv") as f:
            for r in csv.DictReader(f):
                if result.get(r["path"], part) != part:
                    raise ValueError(f"{dataset}: {r['path']} in two splits")
                result[r["path"]] = part
    return result


def _sources(dataset, raw, root):
    """OmniFall path -> local video file (or clip playlist for the mirrored datasets)."""
    if dataset in ("caucafall", "le2i"):
        return {json.loads(p.read_text())["source_recording"]: p for p in (raw / dataset / "recordings").glob("*.json")}
    if dataset == "gmdcsa24":
        found = {}
        for p in (raw / dataset / "extracted").rglob("*.mp4"):
            subject = re.fullmatch(r"Subject (\d+)", p.parent.parent.name)
            if subject:
                found[f"Subject_{subject[1]}/{p.parent.name}/{p.stem}"] = p
        return found
    return {f"falls/{p.stem}": p for p in (root / "videos" / "oops" / "falls").glob("*.mp4")}


def video_index(root, raw, datasets=DATASETS, require=True):
    rows = []
    for dataset in datasets:
        labels, split, sources = segments(root, dataset), cs_split(root, dataset), _sources(dataset, raw, root)
        missing = sorted(set(split) - set(sources))
        if missing and require:
            raise FileNotFoundError(f"{dataset}: {len(missing)} videos missing, e.g. {missing[:3]}")
        for path in sorted(split):
            if path not in sources:
                continue
            if path not in labels:
                raise ValueError(f"{dataset}: no labels for {path}")
            _, _, _, subject, cam = labels[path][0]
            rows.append({"dataset": dataset, "path": path, "video_id": video_id(dataset, path),
                         "source": str(sources[path]), "split": split[path], "cam": cam,
                         "subject": subject, "segments": labels[path]})
    return rows
