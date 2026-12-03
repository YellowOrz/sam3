"""Exercise the real propagation and checkpoint paths with CPU tracker state."""

import weakref
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from sam3.model import sam3_video_inference as video_inference
from sam3.model.sam3_base_predictor import Sam3BasePredictor
from sam3.model.sam3_tracker_base import Sam3TrackerBase
from sam3.model.sam3_video_inference import Sam3VideoInferenceWithInstanceInteractivity


ANCHOR = 3
FRAME_COUNT = 7


class CPUVideo(Sam3VideoInferenceWithInstanceInteractivity):
    device = torch.device("cpu")

    def __init__(self, anchor=ANCHOR, anchor_objects=2, rank=0, world_size=1):
        torch.nn.Module.__init__(self)
        self.rank = rank
        self.world_size = world_size
        self.image_size = 8
        self.progress = False
        self.hotstart_delay = 0
        self.masklet_confirmation_enable = False
        self.masklet_confirmation_consecutive_det_thresh = 1
        self.anchor = anchor
        self.anchor_objects = anchor_objects
        self.steps = []
        self.reverse_inputs = []
        self.use_stateless_refinement = False
        self.fill_hole_area = 0
        self.tracker = SimpleNamespace(
            _apply_object_wise_non_overlapping_constraints=lambda masks, *_a, **_kw: (
                masks
            ),
            propagate_in_video_preflight=lambda *a, **kw: None,
        )

    def _compile_model(self):
        pass

    def initialize(self, **kwargs):
        state = self._init_state_from_images(
            torch.zeros(FRAME_COUNT, 3, 8, 8), 8, 8, False, False
        )
        self.add_prompt(state, self.anchor, text_str="hand", **kwargs)
        return state

    @staticmethod
    def memory(frame_idx):
        return {
            "maskmem_features": torch.tensor([frame_idx]),
            "obj_ptr": torch.tensor([frame_idx * 2]),
        }

    def _det_track_one_frame(
        self,
        *,
        frame_idx,
        reverse,
        tracker_states_local,
        tracker_metadata_prev,
        feature_cache,
        **kwargs,
    ):
        self.steps.append((frame_idx, reverse))
        initializing = not tracker_metadata_prev
        prev = tracker_metadata_prev or self._initialize_metadata()
        metadata = self._create_planning_metadata(prev)
        metadata["obj_id_to_last_occluded"].update(prev["obj_id_to_last_occluded"])
        rank0 = prev.get("rank0_metadata")
        if rank0 is not None:
            metadata["rank0_metadata"] = rank0

        if reverse and frame_idx == self.anchor - 1:
            tracker_inputs = [
                (
                    list(tracker["obj_ids"]),
                    {
                        kind: {
                            frame: (int(mem["maskmem_features"]), int(mem["obj_ptr"]))
                            for frame, mem in frames.items()
                        }
                        for kind, frames in tracker["output_dict"].items()
                    },
                )
                for tracker in tracker_states_local
            ]
            self.reverse_inputs.append({
                "tracker_inputs": tracker_inputs,
                "last_occluded": {
                    obj_id: int(frame)
                    for obj_id, frame in prev["obj_id_to_last_occluded"].items()
                },
                "removed": set(rank0["removed_obj_ids"]) if rank0 else set(),
                "keep_alive": dict(rank0["trk_keep_alive"]) if rank0 else {},
                "obj_ids": list(prev["obj_ids_all_gpu"]),
                "anchor_scores": [
                    prev["obj_id_to_score"][obj_id]
                    for obj_id in range(self.anchor_objects)
                ],
            })

        def add_object():
            obj_id = metadata["max_obj_id"] + 1
            metadata["max_obj_id"] = obj_id
            metadata["obj_ids_per_gpu"][0] = np.append(
                metadata["obj_ids_per_gpu"][0], obj_id
            )
            metadata["obj_id_to_score"][obj_id] = 0.8
            if rank0 is not None:
                rank0["trk_keep_alive"][obj_id] = 3
            if self.rank == 0:
                tracker_states_local.append(
                    {
                        "obj_ids": [obj_id],
                        "output_dict": {
                            "cond_frame_outputs": {frame_idx: self.memory(frame_idx)},
                            "non_cond_frame_outputs": {},
                        },
                        "cached_features": feature_cache,
                    }
                )

        if initializing:
            for _ in range(self.anchor_objects):
                add_object()
        else:
            for tracker in tracker_states_local:
                outputs = tracker["output_dict"]
                outputs["non_cond_frame_outputs"][frame_idx] = self.memory(frame_idx)
                if (
                    not reverse
                    and frame_idx == self.anchor + 1
                    and self.anchor in outputs["cond_frame_outputs"]
                ):
                    anchor_memory = outputs["cond_frame_outputs"][self.anchor]
                    anchor_memory["obj_ptr"].add_(99)
                    outputs["cond_frame_outputs"][frame_idx] = self.memory(frame_idx)

        if not reverse and frame_idx == self.anchor + 1:
            add_object()
            for obj_id in prev["obj_ids_all_gpu"]:
                metadata["obj_id_to_last_occluded"][obj_id] = torch.tensor([frame_idx])
                if rank0 is not None:
                    rank0["trk_keep_alive"][obj_id] -= 1
            if rank0 is not None:
                rank0["suppressed_obj_ids"][frame_idx].add(1)
            removed = 1
        elif reverse and frame_idx == self.anchor - 2:
            add_object()
            removed = 0
        else:
            removed = None

        if removed is not None and removed < self.anchor_objects:
            metadata["obj_id_to_score"][removed] = -1e4
            ids = metadata["obj_ids_per_gpu"][0]
            metadata["obj_ids_per_gpu"][0] = ids[ids != removed]
            tracker_states_local[:] = [
                tracker
                for tracker in tracker_states_local
                if removed not in tracker["obj_ids"]
            ]
            if rank0 is not None:
                rank0["removed_obj_ids"].add(removed)

        metadata["obj_ids_all_gpu"] = np.concatenate(metadata["obj_ids_per_gpu"])
        metadata["num_obj_per_gpu"][0] = len(metadata["obj_ids_per_gpu"][0])
        masks = {}
        if self.rank == 0:
            for obj_id in metadata["obj_ids_all_gpu"]:
                mask = torch.zeros(1, 8, 8, dtype=torch.bool)
                mask[:, obj_id, :2] = True
                masks[obj_id] = mask
                metadata["obj_id_to_tracker_score_frame_wise"][frame_idx][obj_id] = 0.7
        return (
            masks, metadata["obj_id_to_score"], tracker_states_local, metadata, {}, None, {}
        )


@pytest.fixture(autouse=True)
def cpu_tensor_indexing(monkeypatch):
    monkeypatch.setattr(torch.Tensor, "pin_memory", lambda self: self)


@pytest.mark.parametrize("anchor_objects", [0, 2])
def test_reverse_restores_same_tracker_input_as_a_fresh_session(
    anchor_objects, monkeypatch
):
    model = CPUVideo(anchor_objects=anchor_objects)
    model.hotstart_delay = 2
    state = model.initialize()
    features = state["feature_cache"]
    features["text"] = object()
    features["per_frame_geometric_prompts"] = object()
    features["shared_visual_features"] = object()
    shared_features = features.copy()
    forward = dict(model.propagate_in_video(state, ANCHOR))
    anchor = state["_bidirectional_anchor"]
    saved_trackers, _ = anchor["tracker_state"]
    assert len(saved_trackers) == anchor_objects
    for tracker in saved_trackers:
        assert tracker["cached_features"] is None
        assert list(tracker["output_dict"]["cond_frame_outputs"]) == [ANCHOR]
        memory = tracker["output_dict"]["cond_frame_outputs"][ANCHOR]
        assert memory["obj_ptr"].tensor.device.type == "cpu"
        assert int(memory["obj_ptr"].tensor) == ANCHOR * 2
        assert not tracker["output_dict"]["non_cond_frame_outputs"]
    first_max = state["tracker_metadata"]["max_obj_id"]
    assert first_max == anchor_objects
    old_tensor = weakref.ref(
        state["tracker_inference_states"][-1]["output_dict"]["cond_frame_outputs"][
            ANCHOR + 1
        ]["obj_ptr"]
    )
    restore = video_inference._restore_state_from_cpu

    def verify_release(*args):
        assert state["tracker_inference_states"] == []
        assert old_tensor() is None
        return restore(*args)

    monkeypatch.setattr(video_inference, "_restore_state_from_cpu", verify_release)
    reverse = dict(model.propagate_in_video(state, reverse=True))
    fresh = CPUVideo(anchor_objects=anchor_objects)
    fresh.hotstart_delay = model.hotstart_delay
    fresh_state = fresh.initialize()
    standalone = dict(fresh.propagate_in_video(fresh_state, reverse=True))
    assert model.reverse_inputs == fresh.reverse_inputs
    assert list(reverse) == list(standalone) == [2, 1, 0]
    assert ANCHOR + 1 in forward
    assert state["feature_cache"] is features
    assert all(features[key] is value for key, value in shared_features.items())
    assert all(
        t["cached_features"] is features for t in state["tracker_inference_states"]
    )
    assert "_bidirectional_anchor" not in state
    assert state["tracker_metadata"]["max_obj_id"] == first_max + 1
    assert state["tracker_metadata"]["obj_id_to_score"][first_max] == 0.8
    if anchor_objects:
        np.testing.assert_array_equal(
            reverse[2]["out_binary_masks"], standalone[2]["out_binary_masks"]
        )
        assert state["tracker_metadata"]["obj_id_to_score"][0] == -1e4
        assert state["tracker_metadata"]["obj_id_to_score"][1] == 0.8
        assert state["tracker_metadata"]["rank0_metadata"]["suppressed_obj_ids"][4] == {
            1
        }
        steps = model.steps.copy()
        fetched = dict(model.propagate_in_video(state, ANCHOR))
        assert model.steps == steps
        np.testing.assert_array_equal(
            fetched[4]["out_obj_ids"], forward[4]["out_obj_ids"]
        )
        np.testing.assert_array_equal(fetched[4]["out_probs"], forward[4]["out_probs"])
        np.testing.assert_array_equal(
            fetched[4]["out_tracker_probs"], forward[4]["out_tracker_probs"]
        )
        assert np.all((fetched[4]["out_probs"] >= 0) & (fetched[4]["out_probs"] <= 1))


@pytest.mark.parametrize("close_early", [False, True])
def test_full_propagation_fetch_requires_complete_requested_coverage(close_early):
    model = CPUVideo(anchor=0, anchor_objects=0)
    model.hotstart_delay = 3
    state = model.initialize()
    if close_early:
        stream = model.propagate_in_video(state, 0)
        assert next(stream)[0] == 0
        stream.close()
        assert state["_propagated_full_frames"] == {0}
        assert set(state["cached_frame_outputs"]) == {0}
    else:
        assert [frame for frame, _ in model.propagate_in_video(state, 0, 1)] == [0, 1]
        assert state["_propagated_full_frames"] == {0, 1}
    assert "_bidirectional_anchor" not in state
    mode, _ = model.parse_action_history_for_propagation(state, 0, None, False)
    assert mode == "propagation_full"
    frames = [frame for frame, _ in model.propagate_in_video(state, 0)]
    assert frames == list(range(FRAME_COUNT))
    assert state["_propagated_full_frames"] == set(range(FRAME_COUNT))


def test_last_frame_forward_then_reverse_does_not_fetch_uncached_frames():
    model = CPUVideo(anchor=FRAME_COUNT - 1)
    state = model.initialize()
    assert [frame for frame, _ in model.propagate_in_video(state, model.anchor, 0)] == [
        model.anchor
    ]
    assert model.parse_action_history_for_propagation(state)[0] == "propagation_full"
    mode, _ = model.parse_action_history_for_propagation(state, model.anchor, None, True)
    assert mode == "propagation_full"
    expected = list(range(model.anchor - 1, -1, -1))
    assert [frame for frame, _ in model.propagate_in_video(state, reverse=True)] == expected
    assert [frame for frame, reverse in model.steps if reverse] == expected


@pytest.mark.parametrize("reverse_start", [0, ANCHOR])
def test_empty_or_mismatched_request_does_not_restore_stale_anchor(reverse_start):
    model = CPUVideo()
    state = model.initialize()
    assert list(model.propagate_in_video(state, ANCHOR, 0, reverse=True)) == []
    assert not state["action_history"]
    assert state["_clean_anchor_frame"] == ANCHOR
    list(model.propagate_in_video(state, ANCHOR, 0))
    assert state["_bidirectional_anchor"]["frame_idx"] == ANCHOR
    assert list(model.propagate_in_video(state, reverse_start, 0, reverse=True)) == []
    assert "_bidirectional_anchor" not in state


def test_point_edit_invalidates_anchor_and_partial_coverage(monkeypatch):
    model = CPUVideo()
    state = model.initialize()
    list(model.propagate_in_video(state, ANCHOR))
    assert "_bidirectional_anchor" in state
    mask = torch.ones(1, 1, 8, 8)
    model.tracker.add_new_points = lambda frame_idx, obj_id, **kwargs: (
        frame_idx, [obj_id], mask, mask
    )
    monkeypatch.setattr(
        model, "clear_detector_added_cond_frame_in_tracker", lambda *_: None
    )
    monkeypatch.setattr(model, "_prepare_backbone_feats", lambda *a, **kw: None)
    partial_steps = []

    def propagate_points(states, *, frame_idx, **kwargs):
        partial_steps.append(frame_idx)
        return [0], mask[:, 0], torch.tensor([0.9])

    monkeypatch.setattr(
        model, "_propogate_tracker_one_frame_local_gpu", propagate_points
    )
    model.add_tracker_new_points(state, ANCHOR, 0, [[0.2, 0.2]], [1])
    assert "_bidirectional_anchor" not in state
    assert "_clean_anchor_frame" not in state
    stream = model.propagate_in_video(state, ANCHOR)
    assert next(stream)[0] == ANCHOR
    stream.close()
    assert state["_propagated_partial_frames"] == {ANCHOR}
    list(model.propagate_in_video(state, ANCHOR, 0))
    assert partial_steps == [ANCHOR]
    list(model.propagate_in_video(state, ANCHOR, 1))
    assert partial_steps[-2:] == [ANCHOR, ANCHOR + 1]

    model.add_tracker_new_points(state, ANCHOR, 0, [[0.5, 0.5]], [1])
    assert not state.get("_propagated_partial_frames")
    assert model.parse_action_history_for_propagation(state, ANCHOR, 0, False) == (
        "propagation_partial", [0]
    )


def test_remove_and_reset_invalidate_anchor(monkeypatch):
    model = CPUVideo()
    state = model.initialize()
    monkeypatch.setattr(model, "_tracker_remove_object", lambda *_: None)
    model.remove_object(state, 0, is_user_action=True)
    assert "_clean_anchor_frame" not in state

    model.add_prompt(state, ANCHOR, text_str="hand")
    list(model.propagate_in_video(state, ANCHOR, 0))
    assert "_bidirectional_anchor" in state
    model.reset_state(state)
    assert not state["cached_frame_scores"]
    assert "_bidirectional_anchor" not in state
    assert not state.get("_propagated_full_frames")


def test_checkpoint_restore_cannot_snapshot_multiframe_tracker_state(monkeypatch):
    model = CPUVideo()
    state = model.initialize()
    predictor = Sam3BasePredictor()
    sid = predictor._register_session(state)["session_id"]
    predictor.save_checkpoint(sid, ANCHOR, propagation_direction="both")
    list(model.propagate_in_video(state, ANCHOR, 1))
    predictor.save_checkpoint(sid, ANCHOR + 1, propagation_direction="both")
    assert "_bidirectional_anchor" in state

    def unexpected_clone(*args):
        pytest.fail("restored tracker state must not become a clean anchor")

    monkeypatch.setattr(video_inference, "_clone_state_to_cpu", unexpected_clone)
    assert predictor.restore_checkpoint(sid, ANCHOR)["is_success"]
    assert "_clean_anchor_frame" not in state
    assert predictor.restore_checkpoint(sid, ANCHOR + 1)["is_success"]
    assert "_bidirectional_anchor" not in state
    assert state["tracker_inference_states"][0]["output_dict"]["non_cond_frame_outputs"]
    steps = len(model.steps)
    list(model.propagate_in_video(state, ANCHOR, 0))
    assert len(model.steps) == steps + 1


def test_empty_local_tracker_rank_restores_and_removes_cached_object():
    for rank in range(2):
        model = CPUVideo(rank=rank, world_size=2)
        state = model.initialize()
        list(model.propagate_in_video(state, ANCHOR))
        if rank == 1:
            assert state["_bidirectional_anchor"]["tracker_state"][0] == []
        list(model.propagate_in_video(state, ANCHOR, reverse=True))
        assert model.reverse_inputs[0]["obj_ids"] == [0, 1]
        assert state["tracker_metadata"]["max_obj_id"] == 3
        assert model._get_gpu_id_by_obj_id(state, 2) is None
        if rank == 0:
            assert 2 in state["cached_frame_outputs"][4]
            assert 2 in state["cached_frame_scores"][4]
        else:
            assert not state["tracker_inference_states"]
            assert not state["cached_frame_outputs"]
            assert "cached_frame_scores" not in state
        model.remove_object(state, 2, is_user_action=True)
        assert 2 not in state["tracker_metadata"]["obj_id_to_score"]
        assert state["action_history"][-1]["type"] == "remove"
        for key in ("cached_frame_outputs", "cached_frame_scores"):
            assert all(2 not in frame for frame in state.get(key, {}).values())
        with pytest.raises(AssertionError, match="Object 2 not found"):
            model.remove_object(state, 2, is_user_action=True)


def test_reverse_confirmation_uses_last_frame_in_bounded_range(monkeypatch):
    model = CPUVideo(anchor_objects=1)
    model.hotstart_delay = 4
    model.masklet_confirmation_consecutive_det_thresh = 4
    state = model.initialize()
    run_frame = model._run_single_frame_inference

    def unconfirmed_at_end(state, frame_idx, reverse):
        out = run_frame(state, frame_idx, reverse)
        if frame_idx == ANCHOR - 1:
            out["unconfirmed_obj_ids"] = [0]
        return out

    monkeypatch.setattr(model, "_run_single_frame_inference", unconfirmed_at_end)
    outputs = dict(model.propagate_in_video(state, ANCHOR, 1, reverse=True))
    assert list(outputs) == [ANCHOR - 1]
    assert not outputs[ANCHOR - 1]["out_obj_ids"].size
    assert state["cached_frame_scores"][ANCHOR - 1] == {}


@pytest.mark.parametrize("reverse", [False, True])
def test_trim_non_cond_memory_in_tracking_direction(reverse):
    output = {
        "pred_masks": torch.ones(1),
        "obj_ptr": torch.ones(1),
        "object_score_logits": torch.ones(1),
        "maskmem_features": torch.ones(1),
        "eff_iou_score": 0.1,
    }
    frame_idx = 100
    output_dict = {
        "non_cond_frame_outputs": {
            frame_idx + offset: output.copy() for offset in (-40, -6, 6, 40)
        }
    }
    tracker = SimpleNamespace(
        training=False,
        use_memory_selection=True,
        offload_output_to_cpu_for_eval=False,
        trim_past_non_cond_mem_for_eval=True,
        memory_temporal_stride_for_eval=2,
        num_maskmem=3,
        mf_threshold=0.5,
        max_obj_ptrs_in_encoder=2,
        _prepare_memory_conditioned_features=lambda **kwargs: None,
        _use_multimask=lambda *args: False,
        _forward_sam_heads=lambda **kwargs: [torch.ones(1)] * 7,
        cal_mem_score=lambda *args: 0.1,
    )
    Sam3TrackerBase.track_step(
        tracker,
        frame_idx=frame_idx,
        is_init_cond_frame=False,
        current_vision_feats=[None],
        current_vision_pos_embeds=[None],
        feat_sizes=[(1, 1)],
        image=None,
        point_inputs=None,
        mask_inputs=None,
        output_dict=output_dict,
        num_frames=200,
        track_in_reverse=reverse,
        run_mem_encoder=False,
    )
    step = -1 if reverse else 1
    for offset in (6, 40):
        outputs = output_dict["non_cond_frame_outputs"]
        assert "maskmem_features" not in outputs[frame_idx - step * offset]
        assert "maskmem_features" in outputs[frame_idx + step * offset]
