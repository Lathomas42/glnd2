"""Per-file orientation, tags and notes for a folder, kept in one JSON file
next to the data (like glnd2_rois.json) so the lab sees the same notes."""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field

INFO_FILENAME = "glnd2_fileinfo.json"


@dataclass
class FileInfo:
    rotation: int = 0  # degrees clockwise: 0, 90, 180 or 270
    flip: bool = False  # mirrored left-right, after rotating
    tags: list[str] = field(default_factory=list)
    note: str = ""

    def is_empty(self) -> bool:
        return self == FileInfo()


def info_path(folder: str) -> str:
    return os.path.join(folder, INFO_FILENAME)


def load_info(folder: str) -> dict[str, FileInfo]:
    """{nd2 file name: FileInfo}. Unknown keys (from newer versions) are ignored."""
    path = info_path(folder)
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        data = json.load(f)
    known = FileInfo.__dataclass_fields__
    return {name: FileInfo(**{k: v for k, v in d.items() if k in known}) for name, d in data.items()}


def save_info(folder: str, info: dict[str, FileInfo]) -> None:
    data = {name: asdict(fi) for name, fi in sorted(info.items()) if not fi.is_empty()}
    path = info_path(folder)
    if not data:
        if os.path.exists(path):
            os.remove(path)
        return
    with open(path, "w") as f:
        json.dump(data, f, indent=2)
