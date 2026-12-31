"""Render a silent MP4 and a still from the physically evaluated, recorded shots."""

import shutil
import subprocess
from contextlib import closing
from pathlib import Path

from ..runtime.artifacts import discard_partial
from ..runtime.hashing import file_sha256
from ..runtime.records import managed_run, run_identity
from .film import CHAPTERS, Film
from .motion import SPOTS
from .recording import load_recording
from .scene import MULTI_FINGER
from .view import View


def _encode(film, output, fps, ffmpeg):
    def frames():
        for chapter, duration in getattr(film, "chapters", CHAPTERS):
            print(f"Rendering {chapter}", flush=True)
            count = duration * fps
            for i in range(count):
                yield film.frame(chapter, i / (count - 1))

    encode_frames(output, fps, ffmpeg, frames(), (film.w, film.h))


def encode_frames(output, fps, ffmpeg, frames, size):
    """Stream RGB frames into a single video without retaining the full film."""
    path = output / "partial.mp4"
    encoder = [
        ffmpeg,
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-n",
        "-filter_threads",
        "1",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{size[0]}x{size[1]}",
        "-framerate",
        str(fps),
        "-i",
        "pipe:0",
        "-an",
        "-c:v",
        "libx264",
        "-threads",
        "2",
        "-pix_fmt",
        "yuv420p",
        "-crf",
        "17",
        "-preset",
        "medium",
        "-movflags",
        "+faststart",
        str(path.resolve()),
    ]
    try:
        with subprocess.Popen(encoder, stdin=subprocess.PIPE) as process:
            try:
                with process.stdin:
                    for frame in frames:
                        if frame.size != size or frame.mode != "RGB":
                            raise ValueError("Expected matching RGB video frames")
                        process.stdin.write(frame.tobytes())
                code = process.wait(timeout=60)
                if code:
                    raise subprocess.CalledProcessError(code, encoder)
            finally:
                if process.poll() is None:
                    process.kill()
        path.replace(output / "replay.mp4")
    finally:
        discard_partial(path, label="replay")


def render(
    evaluation,
    output,
    source=None,
    *,
    spot="R-Elbow",
    width=1600,
    fps=30,
    language="zh",
    still_only=False,
):
    if type(width) is not int or not 640 <= width <= 3840 or width % 32:
        raise ValueError("Video width must be a multiple of 32 in [640, 3840]")
    if type(fps) is not int or not 1 <= fps <= 60:
        raise ValueError("Expected a frame rate in [1, 60]")
    if language not in ("en", "zh"):
        raise ValueError("Expected 'zh' or 'en'")
    names = [s.name for s in SPOTS]
    if spot not in names:
        raise ValueError(f"Choose a spot from {', '.join(names)}")
    ffmpeg = shutil.which("ffmpeg")
    if not still_only and not ffmpeg:
        raise FileNotFoundError("Install ffmpeg with libx264 or pass --still-only")
    data = load_recording(evaluation)
    prior = load_recording(evaluation, reference=True)
    height = width * 9 // 16
    root = Path(output)
    root.mkdir(parents=True, exist_ok=False)
    meta = {
        "kind": "basketball-render",
        "evaluation": str(evaluation),
        "spot": spot,
        "recordings": data.run["recordings"],
        "policy_sha256": data.run["policy_sha256"],
        "width": width,
        "height": height,
        "court": data.run.get("court", "original"),
        "net": "recorded flex, static in composites"
        if data.net is not None
        else "visual only",
        "simulations": "independent",
    }
    with managed_run(
        root, run_identity("basketball", "render", "g1-basketball"), metadata=meta
    ) as run:
        form = data.run.get("form", "two-hand")
        cupped = form in MULTI_FINGER
        film_type = Film
        if cupped:
            from .cupped_film import CuppedFilm

            film_type = CuppedFilm
        with closing(View(source, width, height, form=form, broadcast=cupped)) as view:
            film = film_type(
                view, data, prior, (width, height), names.index(spot), language
            )
            chapters = getattr(film, "chapters", CHAPTERS)
            film.frame(chapters[0][0], 0.731).save(root / "poster.png")
            run.update(poster="poster.png", language="zh" if film.cn else "en")
            if not still_only:
                _encode(film, root, fps, ffmpeg)
                run.update(
                    video="replay.mp4",
                    video_sha256=file_sha256(root / "replay.mp4"),
                    fps=fps,
                    chapters_seconds=dict(chapters),
                    frames=fps * sum(s for _, s in chapters),
                )
    return root
