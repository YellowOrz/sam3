"""Indexed, bit-equivalent JPEG input for automatic video segmentation."""

import argparse
import fcntl
import hashlib
import json
import math
import os
import struct
import subprocess
import tempfile
from pathlib import Path

MAGIC = b"HOIFPK1\x00"
FOOTER = struct.Struct("<QQI8s")
RECIPE_VERSION = "hoifpk1-cv2-q95-v1"
MAX_METADATA = 64 * 1024


def read_index(fd):
    """Validate the file layout before trusting offsets or allocating the index."""
    size = os.fstat(fd).st_size
    if size < len(MAGIC) + 16 + FOOTER.size or os.pread(fd, len(MAGIC), 0) != MAGIC:
        raise ValueError("invalid frame pack header")
    footer_at = size - FOOTER.size
    count, index_at, meta_len, magic = FOOTER.unpack(os.pread(fd, FOOTER.size, footer_at))
    index_size = (count + 1) * 8
    if (magic != MAGIC or not count or not 0 < meta_len <= MAX_METADATA
            or not len(MAGIC) < index_at or count > index_at - len(MAGIC)
            or index_at + index_size + meta_len != footer_at):
        raise ValueError("invalid frame pack footer")
    offsets = struct.unpack(f"<{count + 1}Q", os.pread(fd, index_size, index_at))
    if (offsets[0] != len(MAGIC) or offsets[-1] != index_at
            or any(a >= b for a, b in zip(offsets, offsets[1:]))):
        raise ValueError("invalid frame pack offsets")
    meta = json.loads(os.pread(fd, meta_len, index_at + index_size).decode("utf-8"))
    if (not isinstance(meta, dict) or type(meta.get("frame_count")) is not int
            or meta["frame_count"] != count
            or any(type(meta.get(k)) is not int or meta[k] < 1 for k in ("width", "height"))
            or type(meta.get("fps")) not in (int, float)
            or not math.isfinite(meta["fps"]) or meta["fps"] <= 0
            or not isinstance(meta.get("encoder_fp"), str) or not meta["encoder_fp"]
            or meta.get("recipe_version") != RECIPE_VERSION):
        raise ValueError("invalid frame pack metadata")
    span = meta.get("source_frame_range")
    if (not isinstance(span, list) or len(span) != 2
            or any(type(i) is not int for i in span)
            or span[0] < 0 or span[1] - span[0] + 1 != count):
        raise ValueError("invalid frame pack source range")
    return offsets, meta


def validate_frame_range(frame_range):
    if (not isinstance(frame_range, (list, tuple)) or len(frame_range) != 2
            or any(type(frame) is not int for frame in frame_range)
            or not 0 <= frame_range[0] <= frame_range[1]):
        raise ValueError("invalid inclusive frame range")


class FramePackReader:
    def __init__(self, path, frame_slice=None, *, frame_range=None):
        self.path = Path(path)
        self._stream = self.path.open("rb")
        try:
            self._offsets, self.metadata = read_index(self._stream.fileno())
            if frame_range is not None:
                validate_frame_range(frame_range)
                first, last = self.metadata["source_frame_range"]
                if frame_slice is not None or not first <= frame_range[0] <= frame_range[1] <= last:
                    raise ValueError("requested frame range is outside the frame pack")
                frame_slice = (frame_range[0] - first, frame_range[1] - first + 1)
            self.start, self.end = (0, len(self._offsets) - 1) if frame_slice is None else frame_slice
            if not 0 <= self.start < self.end < len(self._offsets):
                raise ValueError("invalid frame pack slice")
        except BaseException:
            self.close()
            raise

    def __len__(self):
        return self.end - self.start

    def __getitem__(self, index):
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        index += self.start
        offset, end = self._offsets[index : index + 2]
        jpeg = os.pread(self._stream.fileno(), end - offset, offset)
        if len(jpeg) != end - offset:
            raise ValueError("truncated frame pack JPEG")
        return jpeg

    def slice(self, start, end):
        if not 0 <= start < end <= len(self):
            raise ValueError("invalid frame pack slice")
        view = object.__new__(type(self))
        view.path = self.path
        view._stream = os.fdopen(os.dup(self._stream.fileno()), "rb")
        view._offsets, view.metadata = self._offsets, self.metadata
        view.start, view.end = self.start + start, self.start + end
        return view

    def close(self):
        self._stream.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


def encoder_fingerprint():
    import cv2

    build_hash = hashlib.sha256(cv2.getBuildInformation().encode("utf-8")).hexdigest()
    return f"{RECIPE_VERSION}:{cv2.__version__}:{build_hash}"


def _write_pack(video, path, frame_range, encoder_fp, max_bytes, min_free):
    import cv2

    capture = cv2.VideoCapture(str(video))
    try:
        if not capture.isOpened():
            raise ValueError(f"cannot open video: {video}")
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError("invalid source video FPS")
        offsets = [len(MAGIC)]
        with path.open("wb") as stream:
            stream.write(MAGIC)
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                if len(offsets) == 1:
                    height, width = frame.shape[:2]
                ok, jpeg = cv2.imencode(".jpg", frame)
                if not ok:
                    raise ValueError("cannot encode frame pack JPEG")
                if max_bytes is not None and offsets[-1] + jpeg.nbytes + 8 * (len(offsets) + 1) > max_bytes:
                    raise OSError("frame pack exceeds cache quota")
                if min_free:
                    disk = os.statvfs(path.parent)
                    if disk.f_bavail * disk.f_frsize - jpeg.nbytes < min_free:
                        raise OSError("insufficient disk space for frame pack")
                stream.write(jpeg)
                offsets.append(stream.tell())
            count = len(offsets) - 1
            if not count or frame_range is not None and count != frame_range[1] - frame_range[0] + 1:
                raise ValueError("frame pack decoded an unexpected number of frames")
            meta = json.dumps(dict(width=width, height=height, frame_count=count, fps=fps,
                                   source_frame_range=list(frame_range or (0, count - 1)),
                                   encoder_fp=encoder_fp, recipe_version=RECIPE_VERSION),
                              allow_nan=False, separators=(",", ":")).encode("utf-8")
            stream.write(struct.pack(f"<{count + 1}Q", *offsets))
            stream.write(meta)
            stream.write(FOOTER.pack(count, offsets[-1], len(meta), MAGIC))
            if max_bytes is not None and stream.tell() > max_bytes:
                raise OSError("frame pack exceeds cache quota")
            stream.flush()
            os.fsync(stream.fileno())
    finally:
        capture.release()


def build_frame_pack(video, output, *, frame_range=None, max_bytes=None, min_free=0):
    if frame_range is not None:
        validate_frame_range(frame_range)
        first, last = frame_range
        frame_range = (first, last)
    video, output = Path(video), Path(output)
    if video.resolve() == output.resolve():
        raise ValueError("frame pack output must differ from its source")
    output.parent.mkdir(parents=True, exist_ok=True)
    encoder_fp = encoder_fingerprint()
    with output.with_suffix(output.suffix + ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if output.exists():
            with FramePackReader(output) as reader:
                if (reader.metadata["encoder_fp"] != encoder_fp
                        or frame_range is not None
                        and reader.metadata["source_frame_range"] != list(frame_range)):
                    raise ValueError("existing frame pack does not match the encoder or range")
                return output
        with tempfile.TemporaryDirectory(prefix=".fpack-", dir=output.parent) as directory:
            staging = Path(directory)
            source = video
            if frame_range is not None:
                source = staging / "clip.mkv"
                subprocess.run(
                    ["ffmpeg", "-v", "error", "-nostdin", "-noautorotate", "-threads", "1",
                     "-filter_threads", "1", "-i", str(video), "-map", "0:v:0",
                     "-vf", f"trim=start_frame={first}:end_frame={last + 1},setpts=PTS-STARTPTS",
                     "-frames:v", str(last - first + 1), "-c:v", "ffv1", "-an", str(source)],
                    check=True,
                )
            pack = staging / "frames.fpack"
            _write_pack(source, pack, frame_range, encoder_fp, max_bytes, min_free)
            os.replace(pack, output)
            directory_fd = os.open(output.parent, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(directory_fd)
            finally:
                os.close(directory_fd)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("fingerprint")
    build = commands.add_parser("build")
    build.add_argument("video")
    build.add_argument("output")
    build.add_argument("--frame-range", type=int, nargs=2)
    build.add_argument("--max-bytes", type=int)
    build.add_argument("--min-free", type=int, default=0)
    args = parser.parse_args()
    if args.command == "fingerprint":
        print(encoder_fingerprint())
    else:
        build_frame_pack(args.video, args.output, frame_range=args.frame_range,
                         max_bytes=args.max_bytes, min_free=args.min_free)


if __name__ == "__main__":
    main()
