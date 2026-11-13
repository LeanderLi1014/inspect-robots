"""Record an Isaac Sim window to an MP4 file while another script drives it.

The capture goes through XComposite, so the window content is read from its
off-screen pixmap: overlapping windows (editor, browser, chat) never leak into
the video and the Isaac window does not have to stay in front.

Typical use is to start it next to the LLM driver, which ``run_visual_llm.py``
does for you via ``--record``. Manually:

    python3 scripts/record_isaac_window.py --out logs/llm_run.mp4

It blocks until the simulated window appears, then records at ``--fps`` until
Ctrl-C (SIGINT/SIGTERM) or until the window closes, and finally encodes the
captured JPEG frames to ``--out`` with ffmpeg.
"""

from __future__ import annotations

import argparse
import ctypes
import ctypes.util
import shutil
import signal
import subprocess
import tempfile
import time
from pathlib import Path

from PIL import Image

_X11 = ctypes.CDLL(ctypes.util.find_library("X11"))
_XCOMPOSITE = ctypes.CDLL(ctypes.util.find_library("Xcomposite"))


class _XWindowAttributes(ctypes.Structure):
    _fields_ = [
        ("x", ctypes.c_int),
        ("y", ctypes.c_int),
        ("width", ctypes.c_int),
        ("height", ctypes.c_int),
        ("border_width", ctypes.c_int),
        ("depth", ctypes.c_int),
        ("visual", ctypes.c_void_p),
        ("root", ctypes.c_ulong),
        ("class_", ctypes.c_int),
        ("bit_gravity", ctypes.c_int),
        ("win_gravity", ctypes.c_int),
        ("backing_store", ctypes.c_int),
        ("backing_planes", ctypes.c_ulong),
        ("backing_pixel", ctypes.c_ulong),
        ("save_under", ctypes.c_int),
        ("colormap", ctypes.c_ulong),
        ("map_installed", ctypes.c_int),
        ("map_state", ctypes.c_int),
        ("all_event_masks", ctypes.c_long),
        ("your_event_mask", ctypes.c_long),
        ("do_not_propagate_mask", ctypes.c_long),
        ("override_redirect", ctypes.c_int),
        ("screen", ctypes.c_void_p),
    ]


class _XImage(ctypes.Structure):
    _fields_ = [
        ("width", ctypes.c_int),
        ("height", ctypes.c_int),
        ("xoffset", ctypes.c_int),
        ("format", ctypes.c_int),
        ("data", ctypes.c_void_p),
        ("byte_order", ctypes.c_int),
        ("bitmap_unit", ctypes.c_int),
        ("bitmap_bit_order", ctypes.c_int),
        ("bitmap_pad", ctypes.c_int),
        ("depth", ctypes.c_int),
        ("bytes_per_line", ctypes.c_int),
        ("bits_per_pixel", ctypes.c_int),
        ("red_mask", ctypes.c_ulong),
        ("green_mask", ctypes.c_ulong),
        ("blue_mask", ctypes.c_ulong),
        ("obdata", ctypes.c_void_p),
    ]


class _XClassHint(ctypes.Structure):
    # Held as raw pointers, not c_char_p: reading a c_char_p field yields a
    # *copy* of the bytes, and XFree on that copy corrupts the heap.
    _fields_ = [("res_name", ctypes.c_void_p), ("res_class", ctypes.c_void_p)]


# 64-bit pointers/window ids must not be truncated to C int, so every call used
# below gets an explicit signature.
_X11.XOpenDisplay.restype = ctypes.c_void_p
_X11.XOpenDisplay.argtypes = [ctypes.c_char_p]
_X11.XDefaultRootWindow.restype = ctypes.c_ulong
_X11.XDefaultRootWindow.argtypes = [ctypes.c_void_p]
_X11.XQueryTree.restype = ctypes.c_int
_X11.XQueryTree.argtypes = [
    ctypes.c_void_p,
    ctypes.c_ulong,
    ctypes.POINTER(ctypes.c_ulong),
    ctypes.POINTER(ctypes.c_ulong),
    ctypes.POINTER(ctypes.POINTER(ctypes.c_ulong)),
    ctypes.POINTER(ctypes.c_uint),
]
_X11.XGetClassHint.restype = ctypes.c_int
_X11.XGetClassHint.argtypes = [ctypes.c_void_p, ctypes.c_ulong, ctypes.POINTER(_XClassHint)]
_X11.XGetWindowAttributes.restype = ctypes.c_int
_X11.XGetWindowAttributes.argtypes = [
    ctypes.c_void_p,
    ctypes.c_ulong,
    ctypes.POINTER(_XWindowAttributes),
]
_X11.XGetImage.restype = ctypes.POINTER(_XImage)
_X11.XGetImage.argtypes = [
    ctypes.c_void_p,
    ctypes.c_ulong,
    ctypes.c_int,
    ctypes.c_int,
    ctypes.c_uint,
    ctypes.c_uint,
    ctypes.c_ulong,
    ctypes.c_int,
]
_X11.XFreePixmap.argtypes = [ctypes.c_void_p, ctypes.c_ulong]
_X11.XDestroyImage.argtypes = [ctypes.POINTER(_XImage)]
_X11.XSync.argtypes = [ctypes.c_void_p, ctypes.c_int]
_XCOMPOSITE.XCompositeNameWindowPixmap.restype = ctypes.c_ulong
_XCOMPOSITE.XCompositeNameWindowPixmap.argtypes = [ctypes.c_void_p, ctypes.c_ulong]

# Xlib's default error handler aborts the process, and naming the pixmap of a
# window that is still being mapped raises BadMatch. Swallow those errors and
# detect them with XSync so an early frame is skipped instead of killing us.
_X_ERROR = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p)


@_X_ERROR
def _ignore_x_error(display: ctypes.c_void_p, event: ctypes.c_void_p) -> int:
    del display, event
    _x_errors.append(1)
    return 0


_x_errors: list[int] = []
_X11.XSetErrorHandler.restype = ctypes.c_void_p
_X11.XSetErrorHandler.argtypes = [_X_ERROR]
_X11.XSetErrorHandler(_ignore_x_error)


def _open_display(name: str) -> ctypes.c_void_p:
    """Open an X display and return its handle."""
    handle = _X11.XOpenDisplay(name.encode())
    if not handle:
        raise RuntimeError(f"cannot open X display {name!r}")
    return ctypes.c_void_p(handle)


def _children_of(display: ctypes.c_void_p, window: int) -> list[int]:
    """Return the direct children of ``window`` in the X window tree."""
    root = ctypes.c_ulong()
    parent = ctypes.c_ulong()
    children = ctypes.POINTER(ctypes.c_ulong)()
    count = ctypes.c_uint()
    _X11.XQueryTree(
        display,
        ctypes.c_ulong(window),
        ctypes.byref(root),
        ctypes.byref(parent),
        ctypes.byref(children),
        ctypes.byref(count),
    )
    ids = [children[i] for i in range(count.value)]
    if children:
        _X11.XFree(children)
    return ids


def _window_class(display: ctypes.c_void_p, window: int) -> str:
    """Return the WM_CLASS of ``window`` (empty string when unset)."""
    hint = _XClassHint()
    if not _X11.XGetClassHint(display, ctypes.c_ulong(window), ctypes.byref(hint)):
        return ""
    try:
        name = ctypes.string_at(hint.res_class).decode(errors="replace") if hint.res_class else ""
    finally:
        if hint.res_name:
            _X11.XFree(ctypes.c_void_p(hint.res_name))
        if hint.res_class:
            _X11.XFree(ctypes.c_void_p(hint.res_class))
    return name


def find_window(display: ctypes.c_void_p, match: str) -> int | None:
    """Return the newest window whose WM_CLASS contains ``match``.

    Isaac Sim window ids grow monotonically, so taking the largest match records
    the instance this run just opened rather than a viewer left open earlier.
    """
    root = _X11.XDefaultRootWindow(display)
    queue = [root]
    found: list[int] = []
    while queue:
        window = queue.pop(0)
        if match.lower() in _window_class(display, window).lower():
            found.append(window)
        queue.extend(_children_of(display, window))
    return max(found) if found else None


def grab(display: ctypes.c_void_p, window: int) -> Image.Image | None:
    """Capture the current content of ``window`` as an RGB image.

    Returns ``None`` when the window is not viewable yet (still being mapped) or
    when X refuses the request, so callers can simply skip that frame.
    """
    attributes = _XWindowAttributes()
    if not _X11.XGetWindowAttributes(display, ctypes.c_ulong(window), ctypes.byref(attributes)):
        return None
    width, height = attributes.width, attributes.height
    # viewable == 2; an unmapped window has no composited pixmap to read.
    if width <= 0 or height <= 0 or attributes.map_state != 2:
        return None

    errors_before = len(_x_errors)
    pixmap = _XCOMPOSITE.XCompositeNameWindowPixmap(display, ctypes.c_ulong(window))
    _X11.XSync(display, 0)
    if not pixmap or len(_x_errors) > errors_before:
        return None
    _X11.XGetImage.restype = ctypes.POINTER(_XImage)
    image = _X11.XGetImage(
        display,
        ctypes.c_ulong(pixmap),
        0,
        0,
        width,
        height,
        ctypes.c_ulong(0xFFFFFFFFFFFFFFFF & (2**32 - 1)),
        2,  # ZPixmap
    )
    _X11.XFreePixmap(display, ctypes.c_ulong(pixmap))
    if not image:
        return None

    header = image.contents
    buffer = ctypes.string_at(header.data, header.bytes_per_line * height)
    _X11.XDestroyImage(image)
    # The X server hands back BGRX little-endian pixels for a 24-bit visual.
    return Image.frombuffer("RGB", (width, height), buffer, "raw", "BGRX", header.bytes_per_line, 1)


def encode(frames_dir: Path, out_path: Path, fps: int) -> bool:
    """Encode ``frame_%06d.jpg`` files into an H.264 MP4."""
    first = frames_dir / "frame_000000.jpg"
    if not first.exists():
        print("no frames captured, nothing to encode", flush=True)
        return False
    out_path.parent.mkdir(parents=True, exist_ok=True)
    result = subprocess.run(
        [
            "ffmpeg",
            "-loglevel",
            "error",
            "-y",
            "-framerate",
            str(fps),
            "-i",
            str(frames_dir / "frame_%06d.jpg"),
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-crf",
            "23",
            str(out_path),
        ],
        check=False,
    )
    if result.returncode != 0:
        print("ffmpeg failed; the JPEG frames are kept in", frames_dir, flush=True)
        return False
    print(f"video saved to {out_path}", flush=True)
    return True


def main() -> int:
    """Record the Isaac window until interrupted, then write the MP4."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="logs/isaac_run.mp4", help="output MP4 path")
    parser.add_argument("--fps", type=int, default=10, help="capture frames per second")
    parser.add_argument("--display", default=":1", help="X display to capture")
    parser.add_argument("--window", default="Isaac Lab", help="substring of the window WM_CLASS")
    parser.add_argument("--wait", type=float, default=300.0, help="seconds to wait for the window")
    parser.add_argument(
        "--keep-frames",
        action="store_true",
        help="keep the JPEG frames after encoding",
    )
    args = parser.parse_args()

    if shutil.which("ffmpeg") is None:
        print("ffmpeg is not installed, cannot encode the video", flush=True)
        return 1

    display = _open_display(args.display)
    deadline = time.monotonic() + args.wait
    window = find_window(display, args.window)
    while window is None and time.monotonic() < deadline:
        time.sleep(0.5)
        window = find_window(display, args.window)
    if window is None:
        print(f"no window matching {args.window!r} appeared within {args.wait:.0f}s", flush=True)
        return 1
    print(f"recording window {hex(window)} at {args.fps} fps -> {args.out}", flush=True)

    stop = False

    def _request_stop(signum: int, frame: object) -> None:
        nonlocal stop
        del signum, frame
        stop = True

    signal.signal(signal.SIGINT, _request_stop)
    signal.signal(signal.SIGTERM, _request_stop)

    frames_dir = Path(tempfile.mkdtemp(prefix="isaac_frames_"))
    interval = 1.0 / max(args.fps, 1)
    index = 0
    misses = 0
    try:
        while not stop:
            started = time.monotonic()
            image = grab(display, window)
            if image is None:
                # Usually the window is still being mapped or resized; give up
                # only after a long run of failures (the window is really gone).
                misses += 1
                if misses > args.fps * 15:
                    print("window disappeared, stopping", flush=True)
                    break
                time.sleep(interval)
                continue
            misses = 0
            image.save(frames_dir / f"frame_{index:06d}.jpg", quality=88)
            index += 1
            if index % (args.fps * 5) == 0:
                print(f"  {index} frames captured", flush=True)
            time.sleep(max(0.0, interval - (time.monotonic() - started)))
    finally:
        print(f"captured {index} frames", flush=True)
        ok = encode(frames_dir, Path(args.out), args.fps) if index else False
        if ok and not args.keep_frames:
            shutil.rmtree(frames_dir, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
