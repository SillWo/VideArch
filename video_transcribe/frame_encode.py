"""Best effort one pass video encoding for already decoded video frames."""
from __future__ import annotations

import logging
import tempfile
from fractions import Fraction
from pathlib import Path
from typing import Any


_LOG = logging.getLogger(__name__)


class FrameEncoder:
    """Optionally encode supported frames as a compact video only MKV.

    Any unsupported input or encoder error disables the optimization. Callers
    can then use their normal compression path without changing frame selection.
    """

    def __init__(self, root: Path):
        self.root = Path(root)
        self.path: Path | None = None
        self.offset_seconds = 0.0
        self._graph: Any = None
        self._sink: Any = None
        self._container: Any = None
        self._stream: Any = None
        self._time_base: Any = None
        self._first_input_pts: int | None = None
        self._input_offset_seconds = 0.0
        self._last_input_pts: int | None = None
        self._first_output_pts: int | None = None
        self._last_output_end: float | None = None
        self._last_input_end_seconds: float | None = None
        self._closed = False
        self._disabled = False
        self.completed = False
        self._disable_logged = False

    def __enter__(self) -> "FrameEncoder":
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        try:
            self._close_encoder()
        except Exception:
            # Context cleanup must not replace an exception from the caller.
            pass
        finally:
            self._remove_output()

    def _disable(self, reason: BaseException | str = "encoder disabled") -> None:
        if not self._disabled and not self._disable_logged:
            detail = reason if isinstance(reason, str) else type(reason).__name__
            _LOG.debug("Frame encoding optimization disabled: %s", detail)
            self._disable_logged = True
        self._disabled = True
        self.completed = False
        try:
            self._close_encoder()
        except Exception:
            pass
        finally:
            self._remove_output()

    def _close_encoder(self) -> None:
        container, self._container = self._container, None
        try:
            if container is not None:
                container.close()
        finally:
            self._graph = None
            self._sink = None
            self._stream = None

    def _remove_output(self) -> None:
        if self.path is not None:
            try:
                self.path.unlink()
            except FileNotFoundError:
                pass
            except OSError as exc:
                _LOG.warning("Could not remove incomplete frame encoding artifact: %s", exc)
            self.path = None

    def _validate(self, frame: Any, origin: float) -> tuple[int, Any]:
        if getattr(frame, "format", None) is None or frame.format.name != "yuv420p":
            raise ValueError("unsupported pixel format")
        if getattr(frame, "interlaced_frame", False):
            raise ValueError("interlaced frame")
        if getattr(frame, "rotation", 0) not in (None, 0):
            raise ValueError("rotated frame")
        sample_aspect = getattr(frame, "sample_aspect_ratio", None)
        if sample_aspect not in (None, 0, 1, Fraction(1, 1)):
            raise ValueError("non-square pixels are unsupported")
        if frame.pts is None or frame.time_base is None:
            raise ValueError("frame needs PTS and time base")
        if not frame.width or not frame.height:
            raise ValueError("invalid dimensions")
        if self._stream is not None and (frame.width, frame.height) != self._dimensions:
            raise ValueError("frame dimensions changed")
        if self._time_base is not None and frame.time_base != self._time_base:
            raise ValueError("frame time base changed")
        if self._last_input_pts is not None and frame.pts <= self._last_input_pts:
            raise ValueError("frame PTS is not ascending")
        if self._last_input_pts is not None:
            gap = (frame.pts - self._last_input_pts) * frame.time_base
            if gap > 10:
                raise ValueError("frame timestamp gap exceeds ten seconds")
        duration = getattr(frame, "duration", None)
        if duration is not None:
            if duration < 0:
                raise ValueError("negative frame duration")
            if duration * frame.time_base > 10:
                raise ValueError("frame duration exceeds ten seconds")
        relative = float(frame.pts * frame.time_base) - float(origin)
        if self._first_input_pts is None and (relative < -0.001 or abs(origin) > 0.001):
            raise ValueError("first frame or recording origin is unsupported")
        return int(frame.pts), frame.time_base

    def _start(self, frame: Any, time_base: Any) -> None:
        import av

        width, height = frame.width, frame.height
        if width < 2 or height < 2:
            raise ValueError("frame dimensions are smaller than 2 pixels")
        scale = min(1.0, 960.0 / max(width, height))
        out_width = min(width - width % 2, max(2, int(width * scale / 2 + 0.5) * 2))
        out_height = min(height - height % 2, max(2, int(height * scale / 2 + 0.5) * 2))
        graph = av.filter.Graph()
        source = graph.add_buffer(template=frame)
        fps = graph.add("fps", args="fps=8")
        scaled = graph.add("scale", args=f"{out_width}:{out_height}")
        sink = graph.add("buffersink")
        source.link_to(fps)
        fps.link_to(scaled)
        scaled.link_to(sink)
        graph.configure()

        self.root.mkdir(parents=True, exist_ok=True)
        handle = tempfile.NamedTemporaryFile(
            prefix=".frame-encode-", suffix=".mkv", dir=self.root, delete=False
        )
        handle.close()
        self.path = Path(handle.name)
        container = av.open(str(self.path), mode="w", format="matroska")
        self._container = container
        stream = container.add_stream("libx264", rate=8)
        stream.width = out_width
        stream.height = out_height
        stream.pix_fmt = "yuv420p"
        stream.options = {"preset": "medium", "crf": "36"}
        stream.codec_context.thread_type = "FRAME"
        self._graph, self._sink = graph, sink
        self._stream = stream
        self._time_base = time_base
        self._dimensions = (frame.width, frame.height)

    def _write_filtered(self) -> None:
        while True:
            try:
                frame = self._sink.pull()
            except (BlockingIOError, EOFError):
                return
            if frame.pts is None:
                raise ValueError("filtered frame has no PTS")
            if self._first_output_pts is None:
                self._first_output_pts = frame.pts
                self.offset_seconds = self._input_offset_seconds
            output_duration = getattr(frame, "duration", None) or 1
            self._last_output_end = (
                float(frame.pts - self._first_output_pts) + float(output_duration)
            ) / 8.0
            frame.pts -= self._first_output_pts
            frame.time_base = Fraction(1, 8)
            for packet in self._stream.encode(frame):
                self._container.mux(packet)

    def feed(self, frame: Any, origin: float) -> None:
        if self._closed or self._disabled:
            return
        try:
            try:
                pts, time_base = self._validate(frame, origin)
            except ValueError as exc:
                self._disable(f"input validation: {exc}")
                return
            if self._stream is None:
                self._start(frame, time_base)
            self._graph.push(frame)
            if self._first_input_pts is None:
                self._first_input_pts = pts
                self._input_offset_seconds = max(0.0, float(pts * time_base) - float(origin))
            self._last_input_pts = pts
            duration = getattr(frame, "duration", None)
            self._last_input_end_seconds = float(pts * time_base) + (
                float(duration * time_base) if duration else 0.0
            )
            self._write_filtered()
        except Exception as exc:
            self._disable(exc)

    def finish(self) -> Path | None:
        if self._closed:
            return self.path if self.completed else None
        self._closed = True
        if self._disabled or self._stream is None:
            return None
        try:
            self._graph.push(None)
            self._write_filtered()
            for packet in self._stream.encode(None):
                self._container.mux(packet)
            # Capture the validated path before close clears encoder handles.
            output_path = self.path
            self._close_encoder()
            if (
                self._last_output_end is None
                or output_path is None
                or not output_path.is_file()
                or output_path.stat().st_size == 0
            ):
                raise ValueError("encoder produced no output")
            if self._last_input_end_seconds is not None and self._last_output_end is not None:
                expected_end = self._last_input_end_seconds - float(
                    self._first_input_pts * self._time_base
                )
                actual_end = self._last_output_end
                if abs(actual_end - expected_end) > 0.25:
                    raise ValueError("encoded timeline does not match input duration")
            self.completed = True
            return output_path
        except Exception as exc:
            self._disable(exc)
            return None
