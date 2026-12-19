"""Bounded in-process MP4 encoding and atomic publication of completed files."""
from __future__ import annotations

from fractions import Fraction
import json
import math
import os
from pathlib import Path
import queue
import threading
import uuid

FRAME_QUEUE_DEPTH = 2


def encoder_reserve_bytes(width, height):
    # RGB queue + in-flight conversion, bounded encoder lookahead and scratch.
    return width * height * 48 + 64 * 1024 ** 2


class OutputFile:
    def __init__(self, directory, name, counter):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        while True:
            self.path = self.directory / f"{name}_{counter:05d}_.mp4"
            self.reservation = self.path.with_suffix(".mp4.reserve")
            try:
                with self.reservation.open("x", encoding="ascii") as handle:
                    handle.write(str(os.getpid()))
            except FileExistsError:
                counter += 1
                continue
            if not self.path.exists():
                break
            self.reservation.unlink()
            counter += 1
        self.temporary = self.directory / f".{self.path.stem}-{uuid.uuid4().hex}.part.mp4"
        self.published = False

    def publish(self):
        # Exclusive claim also protects files created by other save nodes while
        # this node was encoding. Never overwrite an existing user video.
        with self.path.open("xb"):
            pass
        try:
            os.replace(self.temporary, self.path)
        except BaseException:
            if self.path.is_file() and self.path.stat().st_size == 0:
                self.path.unlink()
            raise
        self.published = True

    def close(self):
        self.reservation.unlink(missing_ok=True)
        self.temporary.unlink(missing_ok=True)


def _encode_video(path, frames, width, height, count, fps, audio, guard, progress, metadata=None, telemetry=None, video_batches=1):
    import av
    import numpy as np
    from contextlib import nullcontext
    def phase(label, key=None, announce=False):
        return telemetry.phase("编码", label, key, announce) if telemetry else nullcontext()

    rate = Fraction(str(fps)).limit_denominator(1000000)
    if not math.isfinite(float(rate)) or rate <= 0:
        raise ValueError("帧率必须大于 0")
    # Open as MP4 explicitly; the unpublished path has a temporary suffix.
    with av.open(str(path), "w", format="mp4", options={"movflags": "use_metadata_tags+faststart"}) as output:
        for key, value in (metadata or {}).items():
            output.metadata[key] = json.dumps(value, ensure_ascii=False)
        video = output.add_stream("libx264", rate=rate)
        video.width, video.height = int(width), int(height)
        video.pix_fmt = "yuv420p"
        video.codec_context.thread_count = 2
        video.options = {"crf": "18", "rc-lookahead": "8", "sync-lookahead": "0"}
        # Match the native SDR sRGB -> BT.709 conversion/tagging.
        video.codec_context.colorspace = 1
        video.codec_context.color_primaries = 1
        video.codec_context.color_trc = 13  # IEC61966-2-1 / sRGB, native CreateVideo default.
        video.codec_context.color_range = 1
        audio_stream = None
        if audio is not None:
            traces = audio["waveform"]
            batches = len(traces)
            if not batches:
                raise ValueError("音频缺少有效波形")
            waveform = traces[0]
            sample_rate = int(audio["sample_rate"])
            layouts = {1:"mono",2:"stereo",3:"2.1",4:"quad",5:"5.0",6:"5.1",7:"6.1",8:"7.1"}
            channels = int(waveform.shape[0])
            if sample_rate <= 0 or channels not in layouts:
                raise ValueError("原音频的采样率或声道数不受 AAC 支持")
            audio_stream = output.add_stream("aac", rate=sample_rate, layout=layouts[channels])
            # One continuous soundtrack stays continuous. With one track per
            # video batch, align each start to the cumulative frame clock.
            per_video = batches > 1 and batches == video_batches
            samples_per_track = int(waveform.shape[-1])
            total_samples = math.ceil(sample_rate * count / rate)
            audio_end = total_samples if per_video else min(batches * samples_per_track, total_samples)
            track_index = 0
            track_start = 0
            def track_boundary(index):
                if per_video:
                    return math.ceil(sample_rate * count * index / (rate * video_batches))
                return index * samples_per_track
            track_end = track_boundary(1)
            audio_position = 0
        written = 0
        for image in frames:
            guard.checkpoint(width * height * 6, "编码保存")
            with phase(f"第 {written + 1}/{count} 帧：RGB 转 YUV、H.264 编码并写盘", "视频编码"):
                image = np.ascontiguousarray(image)
                frame = av.VideoFrame.from_ndarray(image, format="rgb24")
                frame.pts, frame.time_base = written, 1 / rate
                frame = frame.reformat(format="yuv420p", dst_colorspace=1)
                output.mux(video.encode(frame))
            written += 1
            del image, frame
            # Interleave original audio in small chunks; don't make an
            # additional full-length float32 audio copy during encoding.
            if audio_stream is not None:
                limit = min(audio_end, math.ceil(sample_rate * written / rate))
                while audio_position < limit:
                    guard.checkpoint(1024 * channels * 4, "封装原音频")
                    while audio_position >= track_end and track_index + 1 < batches:
                        track_index += 1
                        track_start, track_end = track_end, track_boundary(track_index + 1)
                    offset = audio_position - track_start
                    right = min(audio_end, track_end, audio_position + 1024)
                    with phase("原音频 AAC 编码与封装", "原音频封装"):
                        waveform = traces[track_index]
                        if offset < samples_per_track:
                            right = min(right, track_start + samples_per_track)
                            part = waveform[:, offset:right - track_start]
                        else:
                            # Short tracks leave silence before the next video, never slide its audio earlier.
                            part = waveform.new_zeros((channels, right - audio_position))
                        chunk = part.float().to(device="cpu").contiguous().numpy()
                        del part
                        sound = av.AudioFrame.from_ndarray(chunk, format="fltp", layout=layouts[channels])
                        sound.sample_rate, sound.pts, sound.time_base = sample_rate, audio_position, Fraction(1, sample_rate)
                        output.mux(audio_stream.encode(sound))
                    audio_position = right
                    del chunk, sound
            progress(written, count)
        if written != count:
            raise RuntimeError(f"VSR 实际输出 {written} 帧，预期 {count} 帧，未发布不完整视频")
        guard.checkpoint(width * height * 6, "完成视频封装")
        with phase("刷新编码缓冲与音视频尾包", "封装收尾", True):
            output.mux(video.encode(None))
            if audio_stream is not None:
                output.mux(audio_stream.encode(None))
        with phase("关闭 MP4 容器、整理 faststart 索引并落盘", "容器关闭与索引", True):
            output.close()
    return written


def write_video(path, frames, width, height, count, fps, audio, guard, progress, metadata=None, telemetry=None, video_batches=1):
    """Decode/quantize on the calling thread; encode CPU arrays in one worker.

    Backpressure caps the RGB queue at two frames. Video/model execution and
    ComfyUI progress callbacks stay on the calling thread. The encoder only
    receives CPU video arrays; no parallel frame-order-changing decode occurs.
    """
    from .stream_decode import rgb8
    from contextlib import nullcontext

    pending = queue.Queue(maxsize=FRAME_QUEUE_DEPTH)
    stopped, finished = threading.Event(), threading.Event()
    sentinel = object()
    error, result = [], []
    state_lock = threading.Lock()
    written = 0
    reported = 0

    def notify_progress(value, _total):
        nonlocal written
        with state_lock:
            written = value

    def poll():
        nonlocal reported
        guard.interrupt()
        with state_lock:
            value = written
        if value > reported:
            progress(value, count)
            reported = value
        if error:
            raise error[0]
        if telemetry:
            telemetry.queue_depth(pending.qsize())

    def arrays():
        while True:
            if stopped.is_set():
                raise InterruptedError("VSR 流式编码已取消")
            try:
                value = pending.get(timeout=.05)
            except queue.Empty:
                continue
            if value is sentinel:
                return
            try:
                yield value
            finally:
                del value

    def worker():
        try:
            import torch
            with torch.inference_mode():
                result.append(_encode_video(path, arrays(), width, height, count, fps, audio,
                                            guard, notify_progress, metadata, telemetry, video_batches=video_batches))
        except BaseException as exc:
            error.append(exc)
        finally:
            finished.set()

    def put(value):
        while True:
            poll()
            if finished.is_set():
                raise RuntimeError("VSR 编码线程提前结束，未发布视频")
            try:
                pending.put(value, timeout=.05)
                if telemetry:
                    telemetry.queue_depth(pending.qsize())
                return
            except queue.Full:
                continue

    encoder = threading.Thread(target=worker, name="XiantuVSR-encoder", daemon=True)
    guard.checkpoint(encoder_reserve_bytes(width, height), "准备双帧流水线")
    encoder.start()
    try:
        for pixels in frames:
            guard.checkpoint(width * height * 6, "帧传输")
            phase = telemetry.phase("解码", "量化与传输一帧到 CPU", "量化与传输", False) if telemetry else nullcontext()
            with phase:
                # Pack strided CHW-backed RGB on the CPU encoder thread rather
                # than holding up the next GPU decode on the calling thread.
                image = rgb8(pixels, contiguous=False)
            del pixels
            phase = telemetry.phase("解码", "等待编码队列空位", "队列等待", False) if telemetry else nullcontext()
            with phase:
                put(image)
            del image
        put(sentinel)
        while not finished.wait(.05):
            poll()
        poll()
        return result[0]
    except BaseException:
        stopped.set()
        raise
    finally:
        stopped.set()
        # Do not leave a worker writing a file the caller is about to clean up.
        while encoder.is_alive():
            encoder.join(.05)
        while True:
            try:
                pending.get_nowait()
            except queue.Empty:
                break
