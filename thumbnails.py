"""File-list thumbnails.

Each file's thumbnail is a small 16-bit copy of its channels (not a rendered
picture), cached per user, so it can be redrawn on the CPU with whatever LUTs
the file would get: the list then previews what browsing or exporting would
show. Uncompressed single-plane files are read lazily, so a thumbnail touches
only ~1/16 of the file; others get theirs when first opened.
"""
from __future__ import annotations

import hashlib
import os
import sys
from dataclasses import dataclass

import numpy as np
import nd2
from PySide6.QtCore import QThread, Signal
from PySide6.QtGui import QImage

import nd2_loader

THUMB_MAX = 192  # longest side, in pixels
_OVERSAMPLE = 4  # read every THUMB step/4 pixels, then average 4x4 blocks


@dataclass
class Thumbnail:
    names: list[str]  # raw channel names
    data: np.ndarray  # (C, h, w) uint16
    channels: list[nd2_loader.ChannelData]  # stats for auto-contrast; no pixel arrays


def _cache_dir() -> str:
    if sys.platform == "win32":
        base = os.environ.get("LOCALAPPDATA") or os.path.expanduser("~")
    elif sys.platform == "darwin":
        base = os.path.expanduser("~/Library/Caches")
    else:
        base = os.environ.get("XDG_CACHE_HOME") or os.path.expanduser("~/.cache")
    return os.path.join(base, "glnd2", "thumbnails")


def _cache_path(path: str) -> str | None:
    """Cache file for the current version of `path` (keyed by its location,
    size and modification time), or None if it can't be stat'ed."""
    try:
        st = os.stat(path)
    except OSError:
        return None
    key = f"{os.path.abspath(path)}|{st.st_size}|{st.st_mtime_ns}"
    return os.path.join(_cache_dir(), hashlib.sha1(key.encode()).hexdigest() + ".npz")


def _make(names: list[str], data: np.ndarray) -> Thumbnail:
    channels = []
    for name, plane in zip(names, data):
        stats, hist = nd2_loader._compute_stats(plane)
        channels.append(nd2_loader.ChannelData(name, nd2_loader.display_name_for_channel(name), None, stats, hist))
    return Thumbnail(list(names), data, channels)


def load_cached(path: str) -> Thumbnail | None:
    cache = _cache_path(path)
    if cache is None or not os.path.exists(cache):
        return None
    try:
        with np.load(cache) as z:
            return _make([str(n) for n in z["names"]], z["data"])
    except Exception:
        return None


def _save_cached(path: str, thumb: Thumbnail):
    cache = _cache_path(path)
    if cache is None:
        return
    try:
        os.makedirs(os.path.dirname(cache), exist_ok=True)
        tmp = cache + ".tmp.npz"
        np.savez(tmp, names=np.array(thumb.names), data=thumb.data)
        os.replace(tmp, cache)
    except OSError:
        pass  # caching is best-effort


def _reduce(cyx) -> np.ndarray:
    """(C, Y, X) array (or lazy view) -> (C, h, w) uint16 with the longest
    side <= THUMB_MAX: subsample, then average blocks to smooth noise."""
    longest = max(cyx.shape[1:])
    step = max(1, longest // (THUMB_MAX * _OVERSAMPLE))
    sub = np.asarray(cyx[:, ::step, ::step])
    k = max(1, -(-max(sub.shape[1:]) // THUMB_MAX))
    c, h, w = sub.shape
    h, w = max(h // k, 1) * k, max(w // k, 1) * k
    sub = sub[:, :h, :w]
    if k > 1:
        sub = sub.reshape(c, h // k, k, w // k, k).mean(axis=(2, 4))
    return sub.astype(np.uint16)


def from_image(img: nd2_loader.Nd2Image) -> Thumbnail | None:
    """Thumbnail of a loaded image (its pixel arrays must still be present);
    cached for next time."""
    if any(ch.array is None for ch in img.channels):
        return None
    longest = max(img.width, img.height)
    step = max(1, longest // (THUMB_MAX * _OVERSAMPLE))
    sub = np.stack([ch.array[::step, ::step] for ch in img.channels])
    thumb = _make([ch.name for ch in img.channels], _reduce(sub))
    _save_cached(img.path, thumb)
    return thumb


def from_file(path: str) -> Thumbnail | None:
    """Thumbnail straight from the file, if it can be read lazily (an
    uncompressed single image); None means "make it when the file is opened"."""
    with nd2.ND2File(path) as f:
        sizes = dict(f.sizes)
        if getattr(f.attributes, "compressionType", None) or set(sizes) - {"C", "Y", "X"}:
            return None
        frame = f.read_frame(0)
        if "C" not in sizes:
            frame = frame[np.newaxis]
        if frame.ndim != 3 or frame.dtype != np.uint16:
            return None
        names = [c.channel.name for c in (f.metadata.channels or [])] if f.metadata else []
        if len(names) != frame.shape[0]:
            names = [f"Ch{i + 1}" for i in range(frame.shape[0])]
        thumb = _make(names, _reduce(frame))
    _save_cached(path, thumb)
    return thumb


def render(thumb: Thumbnail, states, rotation: int = 0, flip: bool = False) -> QImage:
    """Composite `thumb` with per-channel `states` (gl_widget.ChannelState,
    in channel order), as the GPU shader does, oriented like the viewer."""
    acc = np.zeros(thumb.data.shape[1:] + (3,), np.float32)
    for plane, st in zip(thumb.data, states):
        if not st.enabled:
            continue
        span = max(st.white - st.black, 1e-6)
        x = np.clip((plane.astype(np.float32) - st.black) / span, 0.0, 1.0)
        if st.gamma != 1.0:
            x **= 1.0 / max(st.gamma, 0.01)
        acc += x[..., None] * np.asarray(st.color, np.float32)
    rgb = (np.clip(acc, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
    rgb = np.rot90(rgb, k=-(rotation // 90))
    if flip:
        rgb = rgb[:, ::-1]
    rgb = np.ascontiguousarray(rgb)
    h, w = rgb.shape[:2]
    return QImage(rgb.data, w, h, 3 * w, QImage.Format_RGB888).copy()


class ThumbnailThread(QThread):
    """Makes thumbnails for a list of files in the background, cached ones
    first so the list fills in quickly."""
    ready = Signal(str, object)  # path, Thumbnail

    def __init__(self, paths: list[str]):
        super().__init__()
        self.paths = paths

    def run(self):
        pending = []
        for path in self.paths:
            if self.isInterruptionRequested():
                return
            thumb = load_cached(path)
            if thumb is not None:
                self.ready.emit(path, thumb)
            else:
                pending.append(path)
        for path in pending:
            if self.isInterruptionRequested():
                return
            try:
                thumb = from_file(path)
            except Exception:
                thumb = None  # unreadable now; opening it will report why
            if thumb is not None:
                self.ready.emit(path, thumb)
