"""CPU golden checks for frame encoding, bounded frame loading and tracker memory."""

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shutil
import subprocess
import sys

import cv2
import numpy as np
import pytest
import torch

from sam3 import frame_pack, video_backend, video_outputs


def fixture_pack(path, count):
    """Build small, valid frame packs for callers whose tests mock inference."""
    source = path.with_suffix(".mkv")
    writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*"FFV1"), 30, (10, 8))
    assert writer.isOpened()
    try:
        for index in range(count):
            writer.write(np.full((8, 10, 3), index % 256, dtype=np.uint8))
    finally:
        writer.release()
    return frame_pack.build_frame_pack(source, path)


def ffmpeg(*args):
    subprocess.run(["ffmpeg", "-v", "error", "-nostdin", *map(str, args)], check=True)


@pytest.mark.parametrize("kind", ["h264", "rotated", "vfr"])
def test_jpeg_gold_bytes_and_pixels(tmp_path, kind):
    if not shutil.which("ffmpeg"):
        pytest.skip("ffmpeg is required for the JPEG golden tests")
    normal = tmp_path / "normal.mp4"
    filters = ["-vf", r"select=not(eq(mod(n\,4)\,1))", "-fps_mode", "vfr"] if kind == "vfr" else []
    ffmpeg("-filter_threads", "1", "-f", "lavfi", "-i", "testsrc2=size=64x48:rate=12:duration=2",
           *filters, "-c:v", "libx264", "-threads", "1", normal)
    source = normal
    if kind == "rotated":
        source = tmp_path / "rotated.mp4"
        ffmpeg("-display_rotation:v:0", "90", "-i", normal, "-c", "copy", source)
        rotation = subprocess.check_output(
            ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
             "stream_side_data=rotation", "-of", "csv=p=0", str(source)], text=True,
        )
        assert abs(int(rotation.strip().strip(","))) == 90
    for span in (None, (2, 8)):
        base = tmp_path / ("whole" if span is None else "span")
        base.mkdir()
        legacy = source
        if span:
            legacy = base / "clip.mkv"
            ffmpeg("-noautorotate", "-threads", "1", "-filter_threads", "1", "-i", source,
                   "-map", "0:v:0", "-vf", "trim=start_frame=2:end_frame=9,setpts=PTS-STARTPTS",
                   "-c:v", "ffv1", "-an", legacy)
        frames = base / "frames"
        count = video_outputs.extract_frames(legacy, frames)
        path = base / "out.fpack"
        subprocess.run([sys.executable, "-m", "sam3.frame_pack", "build", str(source), str(path),
                        *([] if span is None else ["--frame-range", "2", "8"])], check=True)
        with frame_pack.FramePackReader(path) as reader:
            assert len(reader) == count
            assert reader.metadata["source_frame_range"] == list(span or (0, count - 1))
            assert reader.metadata["encoder_fp"] == frame_pack.encoder_fingerprint()
            probe = video_outputs.probe_video(legacy)
            assert (reader.metadata["height"], reader.metadata["width"]) == (probe.height, probe.width)
            for idx in range(count):
                old = frames / f"{idx:05d}.jpg"
                assert reader[idx] == old.read_bytes()
                assert np.array_equal(video_outputs.load_frame_bgr(reader, idx), cv2.imread(str(old)))
            with reader.slice(1, 4) as view:
                assert len(view) == 3 and [view[i] for i in range(3)] == [reader[i] for i in (1, 2, 3)]
    corrupt = tmp_path / "bad.fpack"
    corrupt.write_bytes(path.read_bytes()[:-1] + b"x")
    with pytest.raises(ValueError, match="footer"):
        frame_pack.FramePackReader(corrupt)


def test_builder_single_flight_and_atomic_failure(tmp_path, monkeypatch):
    source = fixture_pack(tmp_path / "fixture.fpack", 3).with_suffix(".mkv")
    target = tmp_path / "single.fpack"
    real = frame_pack._write_pack
    writes = []

    def write(*args):
        writes.append(args)
        return real(*args)

    monkeypatch.setattr(frame_pack, "_write_pack", write)
    with ThreadPoolExecutor(6) as pool:
        assert list(pool.map(lambda _: frame_pack.build_frame_pack(source, target), range(6))) == [target] * 6
    assert len(writes) == 1
    with pytest.raises(OSError, match="quota"):
        frame_pack.build_frame_pack(source, tmp_path / "over.fpack", max_bytes=64)
    assert not (tmp_path / "over.fpack").exists()
    assert not list(tmp_path.glob(".fpack-*"))


@pytest.mark.parametrize('optimize_video', [False, True])
def test_whole_pack_serves_relative_geometry_and_metadata(tmp_path, monkeypatch, optimize_video):
    from test_video_backend import Predictor

    path = fixture_pack(tmp_path / 'source.fpack', 8)
    with frame_pack.FramePackReader(path) as whole:
        with frame_pack.FramePackReader(path, frame_range=[3, 5]) as view:
            assert (view.start, view.end, len(view)) == (3, 6, 3)
            assert [view[i] for i in range(3)] == [whole[i] for i in (3, 4, 5)]
    with pytest.raises(ValueError, match='outside'):
        frame_pack.FramePackReader(path, frame_range=[3, 8])
    monkeypatch.setattr(video_backend, 'build_frame_pack', lambda *a, **kw: pytest.fail('re-encoded RGB'))
    predictor = Predictor()
    output = tmp_path / 'masks'
    geometry = {1: {'boxes': [[.1, .1, .5, .5]], 'box_labels': [1]}}
    result = video_backend.segment_video(
        predictor, video=path.with_suffix('.mkv'), frame_pack=path, frame_range=[3, 5],
        prompts=['hand'], output_dirs=[output], geometry_prompts=[geometry], start_frame_index=1,
        render_preview=True, optimize_video=optimize_video,
    )
    session, anchor, *_ = predictor.requests
    assert session['frame_slice'] == (3, 6)
    assert anchor['frame_index'] == result['start_frame_index'] == 1
    metadata = json.loads((output / 'metadata.json').read_text())
    assert metadata['source_frame_range'] == [3, 5]
    assert metadata['frames_processed'] == metadata['source']['frame_count'] == 3
    assert metadata['source']['frame_start'] == 0
    assert video_outputs.probe_video(output / 'result.mp4').frame_count == 3


def test_lru_tensor_gold(tmp_path):
    from sam3.model.io_utils import AsyncImageFrameLoader, load_resource_as_video_frames

    path = fixture_pack(tmp_path / "rgb.fpack", 23)
    directory = tmp_path / "legacy"
    video_outputs.extract_frames(path.with_suffix(".mkv"), directory)
    bias = (.45, .51, .49)
    scale = (.23, .26, .38)
    baseline = AsyncImageFrameLoader(
        sorted(directory.glob("*.jpg")), 31, True,
        torch.tensor(bias, dtype=torch.float16)[:, None, None],
        torch.tensor(scale, dtype=torch.float16)[:, None, None], progress=False,
    )
    loader, height, width = load_resource_as_video_frames(
        str(path), 31, True, img_mean=bias, img_std=scale, frame_slice=(2, 22),
    )
    try:
        assert (len(loader), height, width) == (20, 8, 10)
        for i in range(20):
            assert torch.equal(loader[i], baseline[i + 2])
            assert len(loader.images) <= 16
        assert list(loader.images) == list(range(4, 20))
        hit = loader[4]
        assert loader[4] is hit
        loader[0]
        assert 4 in loader.images and 5 not in loader.images
    finally:
        baseline.close()
        loader.close()


def test_tracker_output_cache_can_be_disabled_without_changing_propagation(capsys, monkeypatch):
    from test_bidirectional_propagation import ANCHOR, CPUVideo, FRAME_COUNT

    monkeypatch.setattr(torch.Tensor, "pin_memory", lambda self: self)

    def propagate(cache):
        model = CPUVideo()
        state = model._init_state_from_images(
            torch.zeros(FRAME_COUNT, 3, 8, 8), 8, 8, False, False,
            cache_frame_outputs=cache,
        )
        model.add_prompt(state, ANCHOR, text_str="hand")
        masks = {}
        for reverse in (False, True):
            for frame, output in model.propagate_in_video(state, ANCHOR, reverse=reverse):
                masks[reverse, frame] = output["out_binary_masks"]
        assert bool(state["cached_frame_outputs"]) is cache
        assert state["cached_frame_scores"]
        return masks

    cached, streaming = propagate(True), propagate(False)
    assert cached.keys() == streaming.keys()
    assert all(np.array_equal(cached[key], streaming[key]) for key in cached)
    assert not capsys.readouterr().out
    tracker = Path(video_backend.__file__).parent / "model" / "sam3_tracker_base.py"
    assert 'print(past_out.get("eff_iou_score"' not in tracker.read_text()


def test_packbits_preserves_odd_shaped_masks():
    random = np.random.default_rng(3)
    masks = {i: random.integers(0, 2, (7, 13), dtype=np.uint8).astype(bool) for i in range(3)}
    packed = {i: np.packbits(mask) for i, mask in masks.items()}
    assert all(mask.nbytes == 12 for mask in packed.values())
    assert all(np.array_equal(masks[i], mask)
               for i, mask in video_outputs.unpack_masks(packed, (7, 13)).items())


@pytest.mark.parametrize("frames", [81, 1000, 5000])
@pytest.mark.parametrize("card", [80, 16])
def test_tracker_memory_plan(frames, card):
    gib = 1024**3
    result = video_backend.plan_video_memory(frames, 7, (card - 4) * gib, 48 * gib,
                                             width=1920, height=1080)
    host = card == 16 and frames == 5000
    assert result["state_storage"] == ("cpu" if host else "cuda")
    assert result["prompt_group_size"] == 3
    if host:
        with pytest.raises(video_backend.FrameMemoryBudgetError, match="RAM for one prompt"):
            video_backend.plan_video_memory(frames, 7, (card - 4) * gib, 2 * gib,
                                           width=1920, height=1080)


def test_headless_builds_one_pack_for_chunked_batch_and_preview(tmp_path):
    source = fixture_pack(tmp_path / "fixture.fpack", 5).with_suffix(".mkv")
    sessions = []

    class Predictor:
        def handle_request(self, request):
            kind = request["type"]
            if kind == "start_session":
                sessions.append((request["resource_path"], request["frame_slice"]))
                self.count = request["frame_slice"][1] - request["frame_slice"][0]
                assert not request["cache_frame_outputs"]
                assert not list(Path(request["resource_path"]).parent.rglob("*.jpg"))
                return {"session_id": "test"}
            if kind == "close_session":
                return {}
            assert kind == "add_text_prompts" and len(request["texts"]) == 2
            return {"outputs": self.output()}

        @staticmethod
        def output():
            return [
                {"out_obj_ids": np.array([i]), "out_binary_masks": np.ones((1, 8, 10), dtype=bool)}
                for i in range(2)
            ]

        def handle_stream_request(self, request):
            assert request["type"] == "propagate_in_video_batch"
            for index in range(self.count):
                yield {"frame_index": index, "outputs": self.output()}

    outputs = [tmp_path / "a", tmp_path / "b"]
    result = video_backend.segment_video(
        Predictor(), video=source, prompts=["hand", "cup"], output_dirs=outputs,
        frame_range=(1, 3), chunk_frames=2, render_preview=True,
    )
    assert result["frames"] == 3 and result["prompt_group_size"] == 2
    assert [span for _, span in sessions] == [(0, 2), (2, 3)]
    assert len({path for path, _ in sessions}) == 1
    assert not Path(sessions[0][0]).exists()
    for output in outputs:
        assert (output / "result.mp4").is_file()
        assert video_outputs.probe_video(output / "masks.mkv").frame_count == 3
