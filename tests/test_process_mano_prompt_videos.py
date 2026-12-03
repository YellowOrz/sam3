import json
import logging
from types import MethodType, SimpleNamespace

import cv2
import numpy as np
import pytest
import torch

from sam3.model.geometry_encoders import Prompt
from sam3.model.sam3_image import Sam3ImageOnVideoMultiGPU
from sam3.model.sam3_video_inference import (
    Sam3VideoInference,
    Sam3VideoInferenceWithInstanceInteractivity,
)
from sam3.model.sam3_video_predictor import Sam3VideoPredictor
from scripts import (
    process_dataset_videos as dataset,
    process_mano_prompt_videos as mano,
)


def sample_npz(path, **overrides):
    joints = np.zeros((3, 21, 3))
    joints[:, :, 0] = np.linspace(-0.2, 0.2, 21)
    joints[:, :, 1] = np.linspace(-0.1, 0.1, 21)
    vertices = np.zeros((3, 778, 3))
    vertices[:, :, 0] = np.linspace(-0.4, 0.4, 778)
    vertices[:, :, 1] = np.linspace(-0.3, 0.3, 778)
    data = dict(
        width=100,
        height=80,
        hand="left_hand",
        fps=10.0,
        frame_indices=np.array([2, 0, 1]),
        has_hand=np.array([True, True, False]),
        camera_translation=np.tile([0, 0, 1], (3, 1)),
        joints=joints,
        vertices=vertices,
    )
    data.update(overrides)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **data)
    return path


def test_clip_overseg_is_opt_in():
    assert arguments().clip_overseg is False
    assert arguments("--clip-overseg").clip_overseg is True


def arguments(*extra):
    return mano.build_parser().parse_args(
        [
            "--text-prompt",
            "left hand",
            "--hand-side",
            "left",
            "--focal-length",
            "100",
            *extra,
        ]
    )


INFO = dict(width=100, height=80, frame_count=3, fps=10.0)


@pytest.mark.parametrize("mode", ["points", "box", "both"])
@pytest.mark.parametrize("source", ["mesh", "joints"])
def test_modes_projection_alignment_and_missing_frames(tmp_path, mode, source):
    path = sample_npz(tmp_path / "sample.npz")
    prompts, overlay, metadata = mano.load_geometry(
        path, INFO, arguments("--prompt-mode", mode, "--box-source", source)
    )
    assert set(prompts) == {0, 2}
    assert set(overlay) == {0, 2}
    assert len(overlay[0]) == 1
    assert metadata["missing_frames"] == [1]
    assert metadata["unusable_prompt_frames"] == []
    expected_keys = (
        {"points", "boxes"}
        if mode == "both"
        else {"points" if mode == "points" else "boxes"}
    )
    assert set(prompts[0]) == expected_keys
    if mode != "box":
        # No second left-hand mirror; normalized projection uses translation once.
        np.testing.assert_allclose(prompts[0]["points"][0], [0.3, 0.375])
        assert len(prompts[0]["points"]) == 21
    if mode != "points":
        expected = (
            [0.06, 0.0875, 0.88, 0.825]
            if source == "mesh"
            else [0.28, 0.3625, 0.44, 0.275]
        )
        np.testing.assert_allclose(prompts[0]["boxes"][0], expected)
    sparse, sparse_overlay, _ = mano.load_geometry(
        path, INFO, arguments("--prompt-interval", "3")
    )
    assert set(sparse) == {0}
    assert set(sparse_overlay) == {0, 2}


def test_invalid_coordinates_clipping_and_schema(tmp_path):
    xy = mano.project_points(
        np.array([[0, 0, 0], [2, 0, 0], [0, 0, -2], [np.nan, 0, 0]]),
        np.array([0, 0, 1]),
        100,
        80,
        100,
    )
    np.testing.assert_allclose(xy, [[50, 40], [250, 40]])
    path = sample_npz(tmp_path / "sample.npz")
    prompts, _, _ = mano.load_geometry(path, INFO, arguments("--box-padding", "5"))
    np.testing.assert_allclose(prompts[0]["boxes"], [[0, 0, 1, 1]])
    for override, message in [
        ({"width": 101}, "dimensions"),
        ({"hand": "right_hand"}, "hand"),
        ({"frame_indices": np.array([0, 0, 1])}, "unique"),
        ({"joints": np.zeros((3, 20, 3))}, "shape"),
        ({"fps": 30}, "FPS"),
    ]:
        sample_npz(path, **override)
        with pytest.raises(ValueError, match=message):
            mano.load_geometry(path, INFO, arguments())


def test_cli_invalid_options_and_ambiguous_files(tmp_path):
    for extra in [
        ["--version", "sam3.1"],
        ["--prompt-interval", "0"],
        ["--box-padding", "nan"],
        ["--focal-length", "0"],
        ["--mano-name", "result.npz"],
        ["--mano-dir-name", "../MANO"],
        ["--mano-dir-name", ""],
        ["--mano-dir-name", "*"],
        ["--prompt-mode", "tracker"],
    ]:
        with pytest.raises(SystemExit):
            arguments(*extra)
    video = tmp_path / "color.mp4"
    with pytest.raises(FileNotFoundError):
        mano.find_mano(video, "left")
    first = sample_npz(tmp_path / "MANO_wilor/left_hand/result_mano.npz")
    second = sample_npz(tmp_path / "MANO_wilor/left_hand/result_mano_2.npz")
    assert mano.find_mano(video, "left") == [first, second]


@pytest.mark.parametrize("text", ["left hand", "", "   ", None])
def test_api_preloads_geometry_once_and_preserves_tracker_dispatch(text):
    host = SimpleNamespace(device=torch.device("cpu"), rank=0)
    host._prepare_geometry_prompts = MethodType(
        Sam3VideoInference._prepare_geometry_prompts, host
    )
    host.TEXT_ID_FOR_TEXT = 0
    host.TEXT_ID_FOR_VISUAL = 1
    empty = Prompt(box_embeddings=torch.zeros(0, 1, 4))
    state = {
        "num_frames": 3,
        "input_batch": SimpleNamespace(
            find_text_batch=["old"],
            find_inputs=[SimpleNamespace(text_ids=torch.zeros(1)) for _ in range(3)],
        ),
        "constants": {"empty_geometric_prompt": empty},
        "tracker_inference_states": ["old memory"],
        "tracker_metadata": {},
        "feature_cache": {},
        "cached_frame_outputs": {},
        "action_history": [],
    }
    for key in [
        "previous_stages_out",
        "per_frame_raw_point_input",
        "per_frame_raw_box_input",
        "per_frame_visual_prompt",
        "per_frame_geometric_prompt",
        "per_frame_cur_step",
    ]:
        state[key] = [None] * 3
    resets = []

    def reset(current):
        resets.append(True)
        Sam3VideoInference.reset_state(host, current)

    host.reset_state = reset

    def infer(current, frame_idx, reverse):
        assert current["text_prompt"] == (text.strip() or None if text else None)
        expected_id = (
            host.TEXT_ID_FOR_TEXT if text and text.strip() else host.TEXT_ID_FOR_VISUAL
        )
        assert all(
            stage.text_ids.item() == expected_id
            for stage in current["input_batch"].find_inputs
        )
        assert set(current["feature_cache"]) == {"per_frame_geometric_prompts"}
        current["tracker_inference_states"].append("new memory")
        return {"obj_id_to_mask": {}, "obj_id_to_score": {}}

    host._run_single_frame_inference = infer
    host._cache_frame_outputs = MethodType(Sam3VideoInference._cache_frame_outputs, host)
    host._postprocess_output = lambda current, out: {"ok": True}
    host.add_prompt = lambda **kwargs: Sam3VideoInference.add_prompt(host, **kwargs)
    predictor = SimpleNamespace(
        model=host,
        _get_session=lambda sid: {"state": state},
        _extend_expiration_time=lambda session: None,
    )
    host.detector = SimpleNamespace(backbone=SimpleNamespace())
    response = Sam3VideoPredictor.handle_request(
        predictor,
        {
            "type": "add_geometry_prompts",
            "session_id": "s",
            "frame_index": 0,
            "text": text,
            "geometry_prompts": {
                0: {"points": [[0.2, 0.3]], "boxes": [[0.1, 0.2, 0.4, 0.6]]},
                2: {"points": [[0.8, 0.7]]},
            },
        },
    )
    assert response["outputs"] == {"ok": True}
    assert len(resets) == 1
    assert state["tracker_inference_states"] == ["new memory"]
    assert state["_clean_anchor_frame"] == 0
    schedule = state["feature_cache"]["per_frame_geometric_prompts"]
    assert schedule[1] is empty
    assert all(value is None for value in state["per_frame_visual_prompt"])
    torch.testing.assert_close(
        schedule[0].box_embeddings[:, 0], torch.tensor([[0.3, 0.5, 0.4, 0.6]])
    )
    assert schedule[0].point_labels.item() == 1
    assert schedule[0].box_labels.item() == 1
    for bad in [
        {3: {"points": [[0, 0]]}},
        {0: {"points": [[float("nan"), 0]]}},
        {0: {"boxes": [[0.9, 0, 0.2, 0.3]]}},
    ]:
        with pytest.raises(ValueError):
            host.add_prompt(
                inference_state=state,
                frame_idx=0,
                text_str="left hand",
                geometry_prompts=bad,
            )
    assert len(resets) == 1  # Bad input must not erase a valid session.
    host.use_prev_mem_frame = False
    host.add_tracker_new_points = lambda *a, **kw: kw["obj_id"]
    assert (
        Sam3VideoInferenceWithInstanceInteractivity.add_prompt(
            host,
            state,
            0,
            points=[[0.2, 0.3]],
            point_labels=[1],
            obj_id=7,
        )
        == 7
    )


@pytest.mark.parametrize("reverse", [False, True])
def test_detector_prefetch_uses_destination_frame_geometry(reverse):
    host = SimpleNamespace(rank=0, world_size=1, gather_backbone_out=False)
    host._build_multigpu_buffer_next_chunk = MethodType(
        Sam3ImageOnVideoMultiGPU._build_multigpu_buffer_next_chunk, host
    )
    host._gather_tensor = lambda value: ([value], None)
    seen = []
    schedule = [object() for _ in range(3)]

    def grounding(**kwargs):
        frame = kwargs["find_input"]
        assert kwargs["geometric_prompt"] is schedule[frame]
        seen.append(frame)
        return {
            key: torch.tensor([frame])
            for key in ("pred_logits", "pred_boxes", "pred_boxes_xyxy", "pred_masks")
        }

    host.forward_grounding = grounding
    cache = {}
    order = [2, 1, 0] if reverse else [0, 1, 2]
    for index in order:
        out, _ = Sam3ImageOnVideoMultiGPU.forward_video_grounding_multigpu(
            host,
            {},
            list(range(3)),
            schedule[index],
            index,
            3,
            cache,
            track_in_reverse=reverse,
            per_frame_geometric_prompts=schedule,
        )
        assert out["pred_masks"].item() == index
    assert seen == order  # Each frame is computed only once, including prefetch.


def make_video(path):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (100, 80))
    assert writer.isOpened()
    for _ in range(3):
        writer.write(np.zeros((80, 100, 3), dtype=np.uint8))
    writer.release()


@pytest.mark.parametrize("dir_name", ["MANO_wilor", "MANO_custom"])
def test_list_only_and_missing_file_skip(tmp_path, capsys, dir_name):
    video = tmp_path / "color.mp4"
    make_video(video)
    output = tmp_path / "out"
    cli = [
        "--input-root",
        str(tmp_path),
        "--output-root",
        str(output),
        "--text-prompt",
        "left hand",
        "--hand-side",
        "left",
        "--list-only",
    ]
    assert arguments().mano_dir_name == "MANO_wilor"
    if dir_name != "MANO_wilor":
        cli += ["--mano-dir-name", dir_name]
    assert mano.main(cli) == 0
    sample_npz(tmp_path / dir_name / "left_hand/result_mano.npz")
    assert mano.main(cli) == 0
    assert "result_mano.npz" in capsys.readouterr().out
    sample_npz(tmp_path / dir_name / "left_hand/result_mano_2.npz")
    assert mano.main(cli) == 0
    listing = capsys.readouterr().out
    assert "result_mano.npz" in listing and "result_mano_2.npz" in listing
    assert not output.exists()


@pytest.mark.parametrize("text", ["left hand", "", "   "])
def test_batch_records_missing_npz_and_continues(tmp_path, monkeypatch, caplog, text):
    import sam3

    root = tmp_path / "data"
    for name in ("a_missing", "b_valid"):
        directory = root / name
        directory.mkdir(parents=True)
        make_video(directory / "color.mp4")
    sample_npz(root / "b_valid/MANO_wilor/left_hand/result_mano_1.npz")
    checkpoint = tmp_path / "sam3.pt"
    checkpoint.touch()
    output = tmp_path / "output"
    calls = []
    monkeypatch.setattr(dataset, "require_cuda", lambda *args: True)
    monkeypatch.setattr(
        sam3,
        "build_sam3_predictor",
        lambda **kwargs: SimpleNamespace(shutdown=lambda: None),
    )

    def process(*args, **kwargs):
        calls.append(args[1])
        assert args[4] == text.strip()
        assert set(kwargs["geometry_prompts"]) == {0, 2}
        return "success"

    monkeypatch.setattr(dataset, "process_video", process)
    with caplog.at_level(logging.INFO, logger="sam3_mano_processor"):
        assert (
            mano.main(
                [
                    "--input-root",
                    str(root),
                    "--output-root",
                    str(output),
                    "--checkpoint",
                    str(checkpoint),
                    "--text-prompt",
                    text,
                    "--hand-side",
                    "left",
                ]
            )
            == 0
        )
    assert "Finished: 1 succeeded, 1 skipped, 0 failed" in caplog.text
    records = json.loads((output / "batch_summary.json").read_text())["results"]
    assert [record["status"] for record in records] == ["skipped", "success"]
    assert "no MANO NPZ" in records[0]["reason"]
    assert not (output / "a_missing").exists()
    assert calls == [root / "b_valid/color.mp4"]


@pytest.mark.parametrize("direction", ["forward", "backward"])
@pytest.mark.parametrize("text", ["left hand", ""])
def test_output_videos_overlay_and_configuration_skip(tmp_path, direction, text):
    video = tmp_path / "color.mp4"
    make_video(video)
    output = tmp_path / "out"

    class Predictor:
        requests = []

        def handle_request(self, request):
            self.requests.append(request)
            return {"session_id": "s"}

        def handle_stream_request(self, request):
            indices = range(3) if direction == "forward" else range(2, -1, -1)
            for index in indices:
                yield {"frame_index": index, "outputs": dataset.empty_outputs()}

    predictor = Predictor()
    geometry = {0: {"points": [[0.5, 0.75]], "boxes": [[0.1, 0.4, 0.8, 0.5]]}}
    metadata = {"mano": {"mode": "both"}}

    def run(extra):
        return dataset.process_video(
            predictor,
            video,
            output,
            tmp_path,
            text,
            "sam3",
            None,
            False,
            direction,
            extra_metadata=extra,
            geometry_prompts=geometry,
        )

    assert run(metadata) == "success"
    request = next(r for r in predictor.requests if r["type"] == "add_geometry_prompts")
    assert request["text"] == text
    assert request["geometry_prompts"] == geometry
    assert request["frame_index"] == (0 if direction == "forward" else 2)
    assert dataset.probe_video(output / "masks.mkv")["frame_count"] == 3
    cap = cv2.VideoCapture(str(output / "result.mp4"))
    ok, frame = cap.read()
    cap.release()
    assert ok and frame[60, 50, 1] > 100  # Prompt dot visible, masks remain empty.
    data = json.loads((output / "metadata.json").read_text())
    assert data["mano"] == metadata["mano"] and data["status"] == "success"
    assert run(metadata) == "skipped"
    assert run({"mano": {"mode": "points"}}) == "success"


def test_multiple_npz_merge_and_box_mode_overlay(tmp_path):
    first = sample_npz(tmp_path / "a.npz")
    joints = np.zeros((3, 21, 3))
    joints[:, :, 0] = np.linspace(0.0, 0.4, 21)
    vertices = np.zeros((3, 778, 3))
    vertices[:, :, 0] = np.linspace(0.0, 0.5, 778)
    vertices[:, :, 1] = np.linspace(-0.2, 0.2, 778)
    second = sample_npz(tmp_path / "b.npz", joints=joints, vertices=vertices)
    prompts, overlay, metadata = mano.load_geometries(
        [first, second], INFO, arguments("--prompt-mode", "box")
    )
    assert len(prompts[0]["boxes"]) == 2
    assert "points" not in prompts[0]
    assert len(overlay[0]) == 2
    assert metadata["files"][0]["path"].endswith("a.npz")
    sample_npz(tmp_path / "bad.npz", hand="right_hand")
    with pytest.raises(ValueError, match="hand"):
        mano.load_geometries(
            [first, tmp_path / "bad.npz"], INFO, arguments("--prompt-mode", "box")
        )
    image = np.zeros((80, 100, 3), dtype=np.uint8)
    from scripts.common.video_utils import draw_geometry

    draw_geometry(image, {"hands": overlay[0], "boxes": prompts[0]["boxes"]})
    assert image[..., 1].max() > 0


def test_union_detector_mask_empty_and_threshold():
    empty = Sam3VideoInference._union_detector_mask(
        None, {"mask": torch.zeros(0, 2, 2)}, 4, 4
    )
    assert empty.shape == (4, 4) and not empty.any()
    logits = torch.tensor([[[-1.0, 2.0], [-1.0, -1.0]]])
    union = Sam3VideoInference._union_detector_mask(None, {"mask": logits}, 2, 2)
    assert union[0, 1] and not union[0, 0]


@pytest.mark.parametrize("text", ["right hand", ""])
@pytest.mark.parametrize("reverse", [False, True])
def test_detector_only_skips_tracker_from_prompt_through_propagation(text, reverse):
    # No tracker is installed: touching its projection, decoder or memory must fail.
    model = Sam3VideoInferenceWithInstanceInteractivity.__new__(
        Sam3VideoInferenceWithInstanceInteractivity
    )
    torch.nn.Module.__init__(model)
    model._device = torch.device("cpu")
    model.rank = 0
    model.det_nms_thresh = 0.1
    model.score_threshold_detection = 0.5
    model.hotstart_delay = 15
    model.masklet_confirmation_consecutive_det_thresh = 3
    model._compile_model = lambda: pytest.fail("tracker compilation was called")
    seen = []

    def detect(**kwargs):
        seen.append(kwargs)
        assert kwargs["return_tracker_backbone_feats"] is False
        return {
            "pred_logits": torch.full((1, 2, 1), 3.0),
            "pred_boxes_xyxy": torch.zeros(1, 2, 4),
            "pred_masks": torch.tensor(
                [[[[1.0, -1.0], [-1.0, -1.0]], [[-1.0, -1.0], [-1.0, 1.0]]]]
            ),
        }, {}

    model.detector = SimpleNamespace(
        backbone=SimpleNamespace(forward_text=lambda *a, **kw: {}),
        forward_video_grounding_multigpu=detect,
    )
    empty = Prompt(box_embeddings=torch.zeros(0, 1, 4))
    state = {
        "num_frames": 3,
        "orig_height": 2,
        "orig_width": 2,
        "input_batch": SimpleNamespace(
            find_text_batch=["old"],
            find_inputs=[SimpleNamespace(text_ids=torch.zeros(1)) for _ in range(3)],
            img_batch=[None] * 3,
        ),
        "constants": {"empty_geometric_prompt": empty},
        "tracker_inference_states": [],
        "tracker_metadata": {},
        "feature_cache": {},
        "cached_frame_outputs": {},
        "action_history": [],
    }
    for key in (
        "previous_stages_out",
        "per_frame_raw_point_input",
        "per_frame_raw_box_input",
        "per_frame_visual_prompt",
        "per_frame_geometric_prompt",
        "per_frame_cur_step",
    ):
        state[key] = [None] * 3
    predictor = SimpleNamespace(
        model=model,
        _get_session=lambda sid: {"state": state},
        _extend_expiration_time=lambda session: None,
    )
    start = 2 if reverse else 0
    response = Sam3VideoPredictor.handle_request(
        predictor,
        {
            "type": "add_geometry_prompts",
            "session_id": "s",
            "frame_index": start,
            "text": text,
            "detector_only": True,
            "geometry_prompts": {t: {"boxes": [[0, 0, 1, 1]]} for t in (0, 2)},
        },
    )
    expected = np.eye(2, dtype=bool)
    np.testing.assert_array_equal(
        response["outputs"]["out_binary_masks"], expected[None]
    )
    frames = list(model.propagate_in_video(state, start, 3, reverse))
    assert [t for t, _ in frames] == ([2, 1, 0] if reverse else [0, 1, 2])
    for t, out in frames:
        present = bool(text) or t != 1
        np.testing.assert_array_equal(
            out["out_detector_mask"], expected if present else np.zeros_like(expected)
        )
        assert out["out_obj_ids"].tolist() == ([0] if present else [])
        assert len(out["out_binary_masks"]) == int(present)
    assert len(seen) == 4  # Immediate prompt frame and all three video frames.
    assert state["tracker_inference_states"] == [] and state["tracker_metadata"] == {}
    assert not any(isinstance(key, int) for key in state["feature_cache"])
    model.reset_state(state)
    assert state["detector_only"] is False


def test_save_detector_writes_binary_and_reuses_prompt_frame(tmp_path):
    video = tmp_path / "color.mp4"
    make_video(video)
    output = tmp_path / "out"
    detector = np.zeros((80, 100), dtype=bool)
    detector[10:20, 10:20] = True

    class Predictor:
        def handle_request(self, request):
            return {
                "session_id": "s",
                "outputs": {"out_detector_mask": detector},
            }

        def handle_stream_request(self, request):
            indices = range(3)
            for index in indices:
                yield {
                    "frame_index": index,
                    "outputs": {
                        **dataset.empty_outputs(),
                        "out_detector_mask": detector if index != 1 else None,
                    },
                }

    assert (
        dataset.process_video(
            Predictor(),
            video,
            output,
            tmp_path,
            "left hand",
            "sam3",
            None,
            False,
            "forward",
            extra_metadata={"mano": {"mode": "both"}},
            geometry_prompts={0: {"points": [[0.5, 0.5]]}},
            save_detector=True,
        )
        == "success"
    )
    assert dataset.probe_video(output / "detector_masks.mkv")["frame_count"] == 3
    assert dataset.probe_video(output / "detector_result.mp4")["frame_count"] == 3
    capture = cv2.VideoCapture(str(output / "detector_masks.mkv"))
    ok, frame = capture.read()
    capture.release()
    assert ok
    label = frame[:, :, 0] if frame.ndim == 3 else frame
    assert set(np.unique(label)) <= {0, 1}
    assert label[15, 15] == 1
    metadata = json.loads((output / "metadata.json").read_text())
    assert metadata["outputs"]["detector_masks_video"] == "detector_masks.mkv"
    assert metadata["outputs"]["detector_visualization_video"] == "detector_result.mp4"
    assert (
        dataset.process_video(
            Predictor(),
            video,
            output,
            tmp_path,
            "left hand",
            "sam3",
            None,
            False,
            "forward",
            extra_metadata={"mano": {"mode": "both"}},
            geometry_prompts={0: {"points": [[0.5, 0.5]]}},
            save_detector=True,
        )
        == "skipped"
    )


@pytest.mark.parametrize("mode", ["points", "box", "both"])
@pytest.mark.parametrize("source", ["mesh", "joints"])
def test_edge_start_scores_all_frames_and_adds_only_anchor_prompt(
    tmp_path, mode, source
):
    # Frame 1 has the same raw box as 2, but 2 is translated toward the right edge.
    # Frame 0 has a larger box. Frame indices in the NPZ are deliberately unsorted.
    joints = np.zeros((3, 21, 3))
    vertices = np.zeros((3, 778, 3))
    for array in (joints, vertices):
        for row, radius in enumerate((0.05, 0.3, 0.05)):
            array[row, :, 0] = np.linspace(-radius, radius, array.shape[1])
            array[row, :, 1] = np.linspace(-radius, radius, array.shape[1])
    path = sample_npz(
        tmp_path / "sample.npz",
        joints=joints,
        vertices=vertices,
        has_hand=np.ones(3, dtype=bool),
        camera_translation=np.array([[0.3, 0, 1], [0, 0, 1], [0, 0, 1]]),
    )
    prompts, _, metadata = mano.load_geometries(
        [path],
        INFO,
        arguments(
            "--start-from-mano-edge",
            "--prompt-mode",
            mode,
            "--box-source",
            source,
            "--prompt-interval",
            "3",
            "--box-padding",
            "5",
        ),
    )
    assert metadata["start_frame_index"] == 1
    assert metadata["start_edge_distance"] == 35.0
    assert set(prompts) == {0, 1}
    assert ("boxes" in prompts[1]) == (mode != "points")
    assert ("points" in prompts[1]) == (mode != "box")
    assert "edge_distances" not in metadata
    assert metadata["geometry_frames"] == [0, 1]


def test_edge_start_uses_pixels_signed_raw_boxes_and_earliest_tie(tmp_path):
    # Both raw boxes touch/exceed the horizontal edge after padding, which must
    # not affect the selection. Unsorted tied rows must still pick frame 0.
    first = sample_npz(tmp_path / "first.npz")
    _, _, metadata = mano.load_geometries(
        [first], INFO, arguments("--start-from-mano-edge", "--box-padding", "5")
    )
    assert metadata["start_frame_index"] == 0
    assert metadata["start_edge_distance"] == pytest.approx(10.0)
    outside = sample_npz(
        tmp_path / "outside.npz",
        camera_translation=np.tile([0.2, 0, 1], (3, 1)),
    )
    _, _, metadata = mano.load_geometries(
        [outside], INFO, arguments("--start-from-mano-edge")
    )
    assert metadata["start_edge_distance"] == pytest.approx(-10.0)


def test_edge_start_multiple_boxes_uses_minimum_and_respects_max_frames(tmp_path):
    first = sample_npz(tmp_path / "first.npz")
    second = sample_npz(
        tmp_path / "second.npz",
        camera_translation=np.array([[0, 0, 1], [0.2, 0, 1], [0, 0, 1]]),
    )
    _, _, metadata = mano.load_geometries(
        [first, second], INFO, arguments("--start-from-mano-edge")
    )
    assert metadata["start_frame_index"] == 2
    assert metadata["start_edge_distance"] == pytest.approx(10.0)
    _, _, metadata = mano.load_geometries(
        [first, second], INFO, arguments("--start-from-mano-edge", "--max-frames", "2")
    )
    assert metadata["start_frame_index"] == 0
    assert metadata["start_edge_distance"] == pytest.approx(-10.0)


def test_edge_start_without_valid_box_warns_and_falls_back(tmp_path, caplog):
    path = sample_npz(tmp_path / "empty.npz", has_hand=np.zeros(3, dtype=bool))
    with caplog.at_level(logging.WARNING):
        prompts, _, metadata = mano.load_geometries(
            [path], INFO, arguments("--start-from-mano-edge")
        )
    assert prompts == {}
    assert metadata["start_frame_index"] == 0
    assert metadata["start_edge_distance"] is None
    assert "No valid MANO box" in caplog.text
    assert arguments().start_from_mano_edge is False


@pytest.mark.parametrize("prompt_type", ["text", "learned", "geometry"])
def test_both_process_initializes_once_at_middle_and_reuses_complete_result(
    tmp_path, prompt_type
):
    video = tmp_path / "color.mp4"
    make_video(video)
    output = tmp_path / "out"

    class Predictor:
        def __init__(self):
            self.requests = []

        def handle_request(self, request):
            self.requests.append(request)
            return {"session_id": "s", "outputs": dataset.empty_outputs()}

        def handle_stream_request(self, request):
            self.requests.append(request)
            indices = (1, 2) if request["propagation_direction"] == "forward" else (0,)
            for index in indices:
                yield {"frame_index": index, "outputs": dataset.empty_outputs()}

    predictor = Predictor()
    options = (
        {"geometry_prompts": {1: {"points": [[0.5, 0.5]]}}}
        if prompt_type == "geometry"
        else {"prompt_request_type": prompt_type}
    )

    def run():
        return dataset.process_video(
            predictor,
            video,
            output,
            tmp_path,
            "hand",
            "sam3",
            None,
            False,
            "both",
            **options,
        )

    assert run() == "success"
    assert [r["type"] for r in predictor.requests] == [
        "start_session",
        {
            "text": "add_prompt",
            "learned": "add_learned_prompt",
            "geometry": "add_geometry_prompts",
        }[prompt_type],
        "propagate_in_video",
        "propagate_in_video",
        "close_session",
    ]
    assert predictor.requests[1]["frame_index"] == 1
    assert all(r["session_id"] == "s" for r in predictor.requests[1:])
    data = json.loads((output / "metadata.json").read_text())
    assert data["start_frame_index"] == 1
    assert data["propagation_direction"] == "both"
    assert dataset.probe_video(output / "masks.mkv")["frame_count"] == 3
    assert run() == "skipped"
    data["start_frame_index"] = 0
    (output / "metadata.json").write_text(json.dumps(data))
    assert run() == "success"


def test_edge_start_non_square_image_uses_pixel_not_normalized_distance(tmp_path):
    vertices = np.zeros((3, 778, 3))
    # Frame 0: nearest edge is 10 px vertically; frame 2: 12 px horizontally.
    # Normalized min distances would rank them in the opposite order.
    for row, (rx, ry) in enumerate(((0.38, 0.2), (0.3, 0.3), (0.3, 0.3))):
        vertices[row, :, 0] = np.linspace(-rx, rx, 778)
        vertices[row, :, 1] = np.linspace(-ry, ry, 778)
    path = sample_npz(tmp_path / "sample.npz", vertices=vertices)
    _, _, metadata = mano.load_geometries(
        [path], INFO, arguments("--start-from-mano-edge")
    )
    assert metadata["start_frame_index"] == 2
    assert metadata["start_edge_distance"] == pytest.approx(12)


def test_edge_start_cli_overrides_direction_and_passes_selected_anchor(
    tmp_path, monkeypatch
):
    make_video(tmp_path / "color.mp4")
    sample_npz(tmp_path / "MANO_wilor/left_hand/sample.npz")
    checkpoint = tmp_path / "sam3.pt"
    checkpoint.touch()
    output = tmp_path / "output"
    calls = []

    def process(*args, **kwargs):
        calls.append((args, kwargs))
        assert args[2] == output
        assert args[8] == "both"
        assert kwargs["start_frame_index"] == 0
        assert kwargs["extra_metadata"]["mano"]["start_from_mano_edge"] is True
        return "success"

    monkeypatch.setattr(dataset, "process_video", process)
    assert (
        mano.main(
            [
                "--input-root",
                str(tmp_path),
                "--output-root",
                str(output),
                "--checkpoint",
                str(checkpoint),
                "--text-prompt",
                "left hand",
                "--hand-side",
                "left",
                "--focal-length",
                "100",
                "--direction",
                "backward",
                "--start-from-mano-edge",
            ]
        )
        == 0
    )
    assert len(calls) == 1
    records = json.loads((output / "batch_summary.json").read_text())["results"]
    assert records[0]["direction"] == "both"
