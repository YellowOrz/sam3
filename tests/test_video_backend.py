"""Public headless boundary; CPU fixtures, no checkpoints or model downloads."""

import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from PIL import Image

from sam3 import video_backend as backend, video_outputs
from sam3.frame_pack import FramePackReader
from test_frame_pack_and_memory import fixture_pack


class Predictor:
    def __init__(self, fail=False):
        self.requests = []
        self.fail = fail

    def handle_request(self, request):
        self.requests.append(request)
        if request["type"] == "start_session":
            return {"session_id": "test"}
        if request["type"] == "close_session":
            return {}
        return {"outputs": self.output()}

    def output(self):
        return {
            "out_obj_ids": np.array([7]),
            "out_binary_masks": np.ones((1, 8, 10), dtype=bool),
            "out_probs": np.array([0.9]),
            "out_tracker_probs": np.array([0.0]),
        }

    def handle_stream_request(self, request):
        self.requests.append(request)
        if self.fail:
            raise RuntimeError("failed stream")
        start = request["start_frame_index"]
        frames = (
            range(start, 3)
            if request["propagation_direction"] == "forward"
            else range(start - 1, -1, -1)
        )
        for frame in frames:
            yield {"frame_index": frame, "outputs": self.output()}


@pytest.mark.parametrize("render_preview", [False, True])
def test_headless_exports_scores_without_desktop_checkpoints_and_closes(
    tmp_path, monkeypatch, render_preview
):
    frames = tmp_path / "frames"
    frames.mkdir()
    for i in range(3):
        Image.new("RGB", (10, 8)).save(frames / f"{i:05d}.jpg")
    if not render_preview:

        def no_preview(*args, **kwargs):
            pytest.fail("mask-only export must not encode previews or reread RGB")

        monkeypatch.setattr(video_outputs, "H264Writer", no_preview)
        monkeypatch.setattr(video_outputs, "load_frame_bgr", no_preview)
    predictor = Predictor()
    seen = []
    backend._segment_clip(
        predictor,
        tmp_path / "video.mkv",
        video_outputs.VideoInfo(10, 8, 3, 30),
        frames,
        tmp_path / "out",
        "hand",
        0,
        None,
        seen.append,
        render_preview=render_preview,
    )
    kinds = [r["type"] for r in predictor.requests]
    assert kinds == [
        "start_session",
        "add_prompt",
        "propagate_in_video",
        "close_session",
    ]
    metadata = json.loads((tmp_path / "out/metadata.json").read_text())
    assert metadata["frames_processed"] == 3
    assert [f["objects"][0]["tracking"] for f in metadata["mask_scores"]["frames"]] == [
        0,
        0,
        0,
    ]
    assert seen[-1] == 3
    assert (tmp_path / "out/masks.mkv").stat().st_size > 0
    assert (tmp_path / "out/result.mp4").exists() is render_preview
    assert ("visualization_video" in metadata["outputs"]) is render_preview
    interactions = json.loads((tmp_path / "out/interactions.json").read_text())
    assert interactions["outputs"] == metadata["outputs"]


def test_headless_closes_on_failure_and_never_publishes_success(tmp_path):
    predictor = Predictor(fail=True)
    with pytest.raises(RuntimeError, match="failed stream"):
        backend._segment_clip(
            predictor,
            tmp_path / "v",
            video_outputs.VideoInfo(10, 8, 3, 30),
            tmp_path,
            tmp_path / "out",
            "hand",
            0,
            None,
            lambda _: None,
        )
    assert predictor.requests[-1]["type"] == "close_session"
    assert not (tmp_path / "out/metadata.json").exists()


@pytest.mark.parametrize("async_frames", [False, True])
def test_native_progress_is_passed_to_synchronous_and_async_image_loaders(
    tmp_path, monkeypatch, async_frames
):
    from sam3.model import io_utils

    calls = []

    def tqdm(iterable=None, **kw):
        calls.append(kw["disable"])
        return iterable

    monkeypatch.setattr(io_utils, "tqdm", tqdm)
    for i in range(2):
        Image.new("RGB", (10, 8)).save(tmp_path / f"{i:06d}.png")
    frames, h, w = io_utils.load_resource_as_video_frames(
        str(tmp_path), 4, True, async_loading_frames=async_frames, progress=False
    )
    if async_frames:
        frames.thread.join()
    assert calls == [True] and (h, w) == (8, 10)
    assert len(frames) == 2


def test_png_editor_uses_public_frame_path_provider(tmp_path, monkeypatch):
    import sam3.mask_editor as editor
    import torch
    from sam3.model.utils import sam2_utils

    paths = []

    def load(path, size):
        paths.append(path)
        return torch.zeros((3, 4, 4)), 4, 4

    monkeypatch.setattr(sam2_utils, "_load_img_as_tensor", load)
    identity = lambda t: t
    model = SimpleNamespace(
        device=torch.device("cpu"),
        image_size=4,
        image_mean=(0.5,) * 3,
        image_std=(0.5,) * 3,
        detector=SimpleNamespace(
            backbone=SimpleNamespace(
                forward_image=lambda image: {
                    "sam2_backbone_out": {"backbone_fpn": [image, image]}
                }
            )
        ),
        tracker=SimpleNamespace(
            sam_mask_decoder=SimpleNamespace(conv_s0=identity, conv_s1=identity)
        ),
    )
    state = SimpleNamespace(version="sam3", confirmed_points=[])
    adapter = backend.create_mask_editor(
        SimpleNamespace(model=model), state, frame_path=lambda f: tmp_path / f"{f}.png"
    )
    adapter.prepare_features(2)
    assert paths == [str(tmp_path / "2.png")]
    assert isinstance(adapter, editor.LoadedMaskPredictor)


def test_backend_does_not_import_desktop_scripts():
    root = Path(backend.__file__).parent
    for name in (
        "video_backend.py",
        "video_outputs.py",
        "video_io.py",
        "mask_editor.py",
    ):
        text = (root / name).read_text()
        assert "from scripts" not in text and "import scripts" not in text
        assert "tqdm.__init__" not in text


@pytest.mark.parametrize(
    "start, directions",
    [(0, ["forward"]), (1, ["forward", "backward"]), (2, ["backward"])],
)
def test_custom_start_covers_all_frames_in_one_session(tmp_path, start, directions):
    frames = tmp_path / "frames"
    frames.mkdir()
    for frame in range(3):
        Image.new("RGB", (10, 8)).save(frames / f"{frame:05d}.jpg")
    predictor = Predictor()
    progress = []
    backend._segment_clip(
        predictor,
        tmp_path / "video",
        video_outputs.VideoInfo(10, 8, 3, 30),
        frames,
        tmp_path / "out",
        "hand",
        0,
        None,
        progress.append,
        start_frame_index=start,
    )
    streams = [r for r in predictor.requests if r["type"] == "propagate_in_video"]
    assert [r["propagation_direction"] for r in streams] == directions
    assert all(
        r["start_frame_index"] == start and r["session_id"] == "test" for r in streams
    )
    assert (
        next(r for r in predictor.requests if r["type"] == "add_prompt")["frame_index"]
        == start
    )
    assert sum(r["type"] == "start_session" for r in predictor.requests) == 1
    assert progress == sorted(progress) and progress[-1] == 3
    metadata = json.loads((tmp_path / "out/metadata.json").read_text())
    assert metadata["propagation"]["start_frame_index"] == start
    assert [f["frame_index"] for f in metadata["mask_scores"]["frames"]] == [0, 1, 2]


@pytest.mark.parametrize("prompt_count", [1, 2])
def test_segment_group_restores_anchor_masks_and_only_original_scores(
    tmp_path, monkeypatch, prompt_count
):
    def output(query, objects, detection=None, tracking=None):
        masks = np.zeros((len(objects), 2, 4), dtype=bool)
        for mask, pixels in zip(masks, objects.values(), strict=True):
            mask.flat[list(pixels)] = True
        return {
            "out_obj_ids": np.array(list(objects)) + 100 * query,
            "out_binary_masks": masks,
            "out_probs": detection,
            "out_tracker_probs": tracking,
        }

    def for_prompts(make_output):
        outputs = [make_output(query) for query in range(prompt_count)]
        return outputs if prompt_count > 1 else outputs[0]

    class AnchorPredictor:
        def handle_request(self, request):
            assert request["frame_index"] == 1
            outputs = for_prompts(lambda query: output(
                query, {7: (0, 1, 2), 8: (2, 3), 9: (0,), 10: (4,), 11: (), 12: (1,), 13: (5,)},
                [0.75, None, 0.6, 0.7, 0.8, 0.9, 0.5], [None, 0.64, None, None, None, None, None],
            ))
            return {"outputs": outputs}

        def handle_stream_request(self, request):
            if request["propagation_direction"] == "forward":
                yield {"frame_index": 1, "outputs": for_prompts(lambda query: output(
                    query, {8: (), 9: (0,)}, [0.99, 0.5], [0.98, 0.55]
                ))}
                yield {"frame_index": 2, "outputs": for_prompts(lambda query: output(query, {}))}
            else:
                yield {"frame_index": 0, "outputs": for_prompts(lambda query: output(
                    query, {7: (1,) if query == 0 else (), 8: (3,), 10: (), 11: (4,), 12: (1,)}
                ))}

    written = []
    monkeypatch.setattr(
        video_outputs, "write_interactive_outputs", lambda state, **kw: written.append(state)
    )
    backend._segment_group(
        AnchorPredictor(), tmp_path / "video", video_outputs.VideoInfo(4, 2, 3, 30),
        tmp_path, [(str(i), tmp_path / str(i), None) for i in range(prompt_count)],
        0, lambda *_: None, start_frame_index=1, render_preview=False,
        phase=lambda *_: None, session_id="test",
    )
    left = written[0]
    assert set(left.cache[1]) == {7, 8, 9}
    left_masks = video_outputs.unpack_masks(left.cache[1], (2, 4))
    assert np.flatnonzero(left_masks[7]).tolist() == [1, 2]
    assert np.flatnonzero(left_masks[8]).tolist() == [3]
    assert np.flatnonzero(left_masks[9]).tolist() == [0]
    assert left.probability_cache[1] == {7: 0.75, 9: 0.5}
    assert left.tracking_probability_cache[1] == {8: 0.64, 9: 0.55}
    if prompt_count > 1:
        right = written[1]
        assert set(right.cache[1]) == {108, 109, 112}
        right_masks = video_outputs.unpack_masks(right.cache[1], (2, 4))
        assert np.flatnonzero(right_masks[108]).tolist() == [2, 3]
        assert right.probability_cache[1] == {109: 0.5, 112: 0.9}
        assert right.tracking_probability_cache[1] == {108: 0.64, 109: 0.55}


def test_single_frame_needs_no_stream(tmp_path):
    Image.new("RGB", (10, 8)).save(tmp_path / "00000.jpg")
    predictor = Predictor()
    backend._segment_clip(
        predictor,
        tmp_path / "video",
        video_outputs.VideoInfo(10, 8, 1, 30),
        tmp_path,
        tmp_path / "out",
        "hand",
        0,
        None,
        lambda _: None,
    )
    assert not any(r["type"] == "propagate_in_video" for r in predictor.requests)
    assert (
        json.loads((tmp_path / "out/metadata.json").read_text())["frames_processed"]
        == 1
    )


@pytest.mark.parametrize(
    "count, index, fraction, expected",
    [
        (101, 0, 0.5, 50),
        (100, 0, 0.5, 49),
        (101, 0, 0.58, 58),
        (101, 0, 0, 0),
        (101, 0, 1, 100),
        (3, 99, None, 2),
        (1, 0, 0.5, 0),
    ],
)
def test_public_backend_resolves_start_from_decoded_count(
    tmp_path, monkeypatch, count, index, fraction, expected
):
    from contextlib import nullcontext

    import torch

    calls = []
    monkeypatch.setattr(torch, "inference_mode", nullcontext)
    monkeypatch.setattr(torch, "autocast", lambda *a, **kw: nullcontext())
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: False)
    packed = fixture_pack(tmp_path / "input.fpack", count)
    monkeypatch.setattr(
        backend, "_segment_clip", lambda *a, **kw: calls.append(kw["start_frame_index"])
    )
    result = backend.segment_video(
        object(),
        video=tmp_path / "video", frame_pack=packed,
        prompts=["hand", "cup"],
        output_dirs=[tmp_path / "hand", tmp_path / "cup"],
        start_frame_index=index,
        start_fraction=fraction,
        optimize_video=False,
    )
    assert calls == [expected, expected]
    assert result["start_frame_index"] == expected and result["frames"] == count


@pytest.mark.parametrize(
    "kwargs",
    [
        {"start_frame_index": True},
        {"start_frame_index": -1},
        {"start_fraction": float("nan")},
        {"start_fraction": float("inf")},
        {"start_fraction": -0.1},
        {"start_fraction": 1.1},
        {"start_fraction": True},
        {"start_frame_index": 2, "start_fraction": 0.5},
        {"chunk_frames": 100, "start_frame_index": 2},
        {"chunk_frames": 100, "start_fraction": 0.5},
    ],
)
def test_invalid_custom_start_is_rejected_before_decoding(tmp_path, kwargs):
    with pytest.raises(ValueError, match="start"):
        backend.segment_video(
            object(),
            video=tmp_path / "video",
            prompts=["hand"],
            output_dirs=[tmp_path / "out"],
            **kwargs,
        )


@pytest.mark.parametrize("chunk_frames", [0, 2])
def test_public_mask_only_export_preserves_full_video_and_scores(
    tmp_path, monkeypatch, chunk_frames
):
    from contextlib import nullcontext

    import torch

    monkeypatch.setattr(torch, "inference_mode", nullcontext)
    monkeypatch.setattr(torch, "autocast", lambda *a, **kw: nullcontext())
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: False)
    packed = fixture_pack(tmp_path / "input.fpack", 5)

    def no_preview(*args, **kwargs):
        pytest.fail("automatic export must not encode previews or reread RGB")

    monkeypatch.setattr(video_outputs, "H264Writer", no_preview)
    monkeypatch.setattr(video_outputs, "load_frame_bgr", no_preview)

    class DecodedPredictor(Predictor):
        def handle_request(self, request):
            if request["type"] == "start_session":
                with FramePackReader(request["resource_path"], request.get("frame_slice")) as reader:
                    self.count = len(reader)
            return super().handle_request(request)

        def handle_stream_request(self, request):
            for frame in range(self.count):
                yield {"frame_index": frame, "outputs": self.output()}

    output = tmp_path / "out"
    backend.segment_video(
        DecodedPredictor(),
        video=tmp_path / "rgb.mkv", frame_pack=packed,
        prompts=["hand"],
        output_dirs=[output],
        chunk_frames=chunk_frames,
        render_preview=False,
    )
    assert {p.name for p in output.iterdir()} == {
        "masks.mkv",
        "metadata.json",
        "interactions.json",
    }
    metadata = json.loads((output / "metadata.json").read_text())
    assert metadata["status"] == "success" and metadata["frames_processed"] == 5
    assert "visualization_video" not in metadata["outputs"]
    scores = metadata["mask_scores"]["frames"]
    assert [f["frame_index"] for f in scores] == list(range(5))
    assert all(f["objects"][0]["tracking"] == 0 for f in scores)
    capture = cv2.VideoCapture(str(output / "masks.mkv"))
    try:
        for _ in range(5):
            ok, frame = capture.read()
            assert ok and np.all(frame == 1)
        assert not capture.read()[0]
    finally:
        capture.release()


@pytest.mark.parametrize("render_preview", [None, 0, 1, "false"])
def test_invalid_preview_flag_is_rejected_before_decoding(tmp_path, render_preview):
    with pytest.raises(ValueError, match="render_preview"):
        backend.segment_video(
            object(),
            video=tmp_path / "input",
            prompts=["hand"],
            output_dirs=[tmp_path / "out"],
            render_preview=render_preview,
        )


@pytest.mark.parametrize(
    "count,free,location,group,fail",
    [
        (3, 16 * 2**30, "cuda", 3, False),
        (3, 0, "cpu", 3, False),
        (100, 2**30, "cpu", 3, False),
        (3, 16 * 2**30, "cuda", 3, True),
    ],
)
def test_optimized_backend_bounds_frame_placement_and_keeps_one_loader(
    tmp_path, monkeypatch, count, free, location, group, fail
):
    from contextlib import nullcontext

    import torch

    class GroupPredictor(Predictor):
        model = SimpleNamespace(image_size=1008)

        def handle_request(self, request):
            response = super().handle_request(request)
            if request["type"] == "add_text_prompts":
                assert len(request["geometry_prompts"]) == len(request["texts"])
                response["outputs"] = [self.output() for _ in request["texts"]]
                self.group_size = len(request["texts"])
            return response

        def handle_stream_request(self, request):
            self.requests.append(request)
            if fail:
                raise RuntimeError("failed batched stream")
            start = request["start_frame_index"]
            indices = (
                range(start, count)
                if request["propagation_direction"] == "forward"
                else range(start - 1, -1, -1)
            )
            for frame in indices:
                outputs = self.output()
                if request["type"] == "propagate_in_video_batch":
                    outputs = [self.output() for _ in range(self.group_size)]
                yield {"frame_index": frame, "outputs": outputs}

    monkeypatch.setattr(torch, "autocast", lambda *a, **kw: nullcontext())
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (free, 16 * 2**30))
    packed = fixture_pack(tmp_path / "input.fpack", count)
    predictor = GroupPredictor()
    done, written = [], []
    monkeypatch.setattr(video_outputs, "write_interactive_outputs",
        lambda state, **kwargs: written.append((state.prompt, len(state.cache), state.propagation)))
    texts = ["left hand", "right hand", "cup", "table"]
    def segment():
        return backend.segment_video(
            predictor, video=tmp_path / "rgb.mkv", frame_pack=packed, prompts=texts,
            output_dirs=[tmp_path / text for text in texts], start_frame_index=1,
            geometry_prompts=[{1: {"boxes": [[0, 0, 1, 1]]}}, None, None, None],
            optimize_video=True, render_preview=False,
            progress=lambda current, total: done.append((current, total)),
        )

    if fail:
        with pytest.raises(RuntimeError, match="failed batched stream"):
            segment()
        assert not written
    else:
        result = segment()
        assert result["frame_storage"] == "cpu"
        assert (result["state_storage"], result["prompt_group_size"]) == (location, group)
        assert written == [
            (text, count, {"start_frame_index": 1, "direction": "both"}) for text in texts
        ]
        assert done[-1] == (4 * count, 4 * count)
    starts = [r for r in predictor.requests if r["type"] == "start_session"]
    assert len(starts) == 1 and starts[0]["offload_video_to_cpu"] is True
    assert starts[0]["offload_state_to_cpu"] is (location == "cpu")
    assert starts[0]["cache_frame_outputs"] is False
    assert predictor.requests[-1] == {
        "type": "close_session", "session_id": "test", "cancel_frame_loading": True,
    }


def test_async_background_and_foreground_decode_a_frame_once(monkeypatch):
    from collections import Counter
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    import torch
    from sam3.model import io_utils

    calls = Counter()
    loading, ready, asking = Event(), Event(), Event()

    def read(path, size):
        calls[path] += 1
        if path == "one":
            loading.set()
            assert ready.wait(3)
        return torch.zeros(3, size, size), size, size

    def request(loader):
        asking.set()
        return loader[1]

    monkeypatch.setattr(io_utils, "_load_img_as_tensor", read)
    mean = torch.zeros(3, 1, 1, dtype=torch.float16)
    loader = io_utils.AsyncImageFrameLoader(["zero", "one"], 4, True, mean, torch.ones_like(mean), progress=False)
    with ThreadPoolExecutor(max_workers=1) as pool:
        try:
            assert loading.wait(3)
            future = pool.submit(request, loader)
            assert asking.wait(3) and not future.done()
        finally:
            ready.set()
        assert future.result(timeout=3) is loader[1]
    loader.close()
    assert not loader.thread.is_alive()
    assert calls == {"zero": 1, "one": 1}


def test_session_closes_when_start_timing_callback_fails(tmp_path):
    predictor = Predictor()

    def phase(stage, *args):
        if stage == "sam3":
            raise RuntimeError("failed timing sink")

    with pytest.raises(RuntimeError, match="failed timing sink"):
        with backend._clip_session(predictor, tmp_path / "frames.fpack", phase):
            pytest.fail("session must not proceed with a failed timing sink")
    assert predictor.requests[-1] == {
        "type": "close_session", "session_id": "test", "cancel_frame_loading": True,
    }
