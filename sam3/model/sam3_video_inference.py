# Copyright (c) Meta Platforms, Inc. and affiliates. All Rights Reserved

# pyre-unsafe

import logging
from collections import defaultdict
from dataclasses import replace

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from sam3 import perflib
from sam3.logger import get_logger
from sam3.model.act_ckpt_utils import clone_output_wrapper
from sam3.model.box_ops import box_xywh_to_cxcywh, box_xyxy_to_xywh
from sam3.model.data_misc import BatchedDatapoint, convert_my_tensors, FindStage
from sam3.model.geometry_encoders import Prompt
from sam3.model.io_utils import (
    AsyncFramePackLoader,
    AsyncImageFrameLoader,
    IMAGE_EXTS,
    load_resource_as_video_frames,
)
from sam3.model.sam3_base_predictor import _clone_state_to_cpu, _restore_state_from_cpu
from sam3.model.sam3_tracker_utils import fill_holes_in_mask_scores
from sam3.model.sam3_video_base import MaskletConfirmationStatus, Sam3VideoBase
from sam3.model.utils.misc import copy_data_to_device
from sam3.perflib.compile import compile_wrapper, shape_logging_wrapper
from sam3.perflib.masks_ops import masks_to_boxes as perf_masks_to_boxes
from torchvision.ops import masks_to_boxes
from tqdm.auto import tqdm

logger = get_logger(__name__)


def _frame_progress(processing_order, num_frames, reverse, **kwargs):
    """! @brief 为正向或反向传播创建与真实帧号一致的进度迭代器。

    @param processing_order 本次传播需要处理的帧索引序列。
    @param num_frames 视频总帧数。
    @param reverse 是否按时间倒序传播。
    @return 逐帧产生索引的迭代器。
    """
    if not reverse:
        kwargs.update(initial=processing_order.start, total=num_frames)
        return tqdm(processing_order, **kwargs)

    progress = tqdm(
        total=num_frames,
        initial=processing_order.start + 1,
        **kwargs,
    )

    def count_down():
        try:
            for frame_idx in processing_order:
                yield frame_idx
                progress.n = frame_idx
                progress.refresh()
        finally:
            progress.close()

    return count_down()


class Sam3VideoInference(Sam3VideoBase):
    """! @brief SAM 3 视频分割的主编排模型。

    每帧调用父类完成“文本/几何检测 + 已有 masklet 跟踪 + 关联与更新”，本类
    管理视频级状态、提示、流式输出和结果后处理。
    """

    TEXT_ID_FOR_TEXT = 0
    TEXT_ID_FOR_VISUAL = 1

    def __init__(
        self,
        image_size=1008,
        image_mean=(0.5, 0.5, 0.5),
        image_std=(0.5, 0.5, 0.5),
        compile_model=False,
        **kwargs,
    ):
        """! @brief 初始化视频级推理配置。

        @param image_size 视觉编码器输入边长。
        @param image_mean,image_std 帧预处理的归一化参数。
        @param compile_model 是否在第一次传播前编译热点模块。

        ``hotstart_*`` 配置来自父类：模型可延迟若干帧输出，以在视频起始阶段
        淘汰持续失配或重复的对象。
        """
        super().__init__(**kwargs)
        self.image_size = image_size
        self.image_mean = image_mean
        self.image_std = image_std
        self.compile_model = compile_model

    @torch.inference_mode()
    def init_state(
        self,
        resource_path,
        offload_video_to_cpu=False,
        offload_state_to_cpu=False,
        async_loading_frames=False,
        video_loader_type="cv2",
        cache_frame_outputs=True,
        frame_slice=None,
    ):
        """! @brief 从视频资源创建一次推理所需的全部可变状态。

        @param resource_path 视频、帧目录或图片。
        @param offload_video_to_cpu 是否将帧保留在 CPU。
        @param offload_state_to_cpu 是否将跟踪状态保留在 CPU。
        @return 独立的 ``inference_state`` 字典。

        状态由输入帧、提示、检测/跟踪缓存和对象元数据组成；它是会话隔离的边界。
        """
        images, orig_height, orig_width = load_resource_as_video_frames(
            resource_path=resource_path,
            image_size=self.image_size,
            offload_video_to_cpu=offload_video_to_cpu,
            img_mean=self.image_mean,
            img_std=self.image_std,
            async_loading_frames=async_loading_frames,
            video_loader_type=video_loader_type,
            progress=getattr(self, "progress", True),
            frame_slice=frame_slice,
        )
        try:
            return self._init_state_from_images(
                images,
                orig_height,
                orig_width,
                offload_state_to_cpu,
                is_image_type(resource_path),
                cache_frame_outputs,
            )
        except BaseException:
            if isinstance(images, (AsyncImageFrameLoader, AsyncFramePackLoader)):
                images.close()
            raise

    def _init_state_from_images(
        self, images, orig_height, orig_width, offload_state_to_cpu, is_image_only,
        cache_frame_outputs=True,
    ):
        inference_state = {}
        inference_state["image_size"] = self.image_size
        inference_state["offload_state_to_cpu"] = offload_state_to_cpu
        inference_state["num_frames"] = len(images)
        # the original video height and width, used for resizing final output scores
        inference_state["orig_height"] = orig_height
        inference_state["orig_width"] = orig_width
        # values that don't change across frames (so we only need to hold one copy of them)
        inference_state["constants"] = {}
        # ``BatchedDatapoint`` 复用同一份全部帧，帧级方法只按索引读取当前帧。
        self._construct_initial_input_batch(inference_state, images)
        # initialize extra states
        inference_state["tracker_inference_states"] = []
        inference_state["tracker_metadata"] = {}
        inference_state["feature_cache"] = {}
        inference_state["cache_frame_outputs"] = cache_frame_outputs
        inference_state["cached_frame_outputs"] = {}
        if self.rank == 0:
            inference_state["cached_frame_scores"] = {}
        inference_state["action_history"] = []  # for logging user actions
        inference_state["is_image_only"] = is_image_only
        return inference_state

    @torch.inference_mode()
    def reset_state(self, inference_state):
        """! @brief 将状态恢复到“帧已加载、尚无提示”的初始状态。

        @param inference_state 要重置的视频状态。
        """
        inference_state.pop("text_prompt_states", None)
        inference_state.pop("text_batch_input", None)
        inference_state.pop("text_batch_geometry", None)
        inference_state["input_batch"].find_text_batch[0] = "<text placeholder>"
        inference_state["text_prompt"] = None
        inference_state["detector_only"] = False
        for t in range(inference_state["num_frames"]):
            inference_state["input_batch"].find_inputs[t].text_ids[...] = 0
            # constructing an output list in inference state (we start with an empty list)
            inference_state["previous_stages_out"][t] = None
            inference_state["per_frame_raw_point_input"][t] = None
            inference_state["per_frame_raw_box_input"][t] = None
            inference_state["per_frame_visual_prompt"][t] = None
            inference_state["per_frame_geometric_prompt"][t] = None
            inference_state["per_frame_cur_step"][t] = 0

        inference_state["visual_prompt_embed"] = None
        inference_state["visual_prompt_mask"] = None
        inference_state["tracker_inference_states"].clear()
        inference_state["tracker_metadata"].clear()
        inference_state["feature_cache"].clear()
        shared = inference_state.get("shared_visual_features")
        if shared is not None:
            inference_state["feature_cache"]["shared_visual_features"] = shared
        inference_state["cached_frame_outputs"].clear()
        for key in (
            "cached_frame_scores",
            "_clean_anchor_frame",
            "_bidirectional_anchor",
            "_propagated_full_frames",
            "_propagated_partial_frames",
            "_pending_partial_obj_ids",
        ):
            inference_state.pop(key, None)
        if self.rank == 0:
            inference_state["cached_frame_scores"] = {}
        inference_state["action_history"].clear()  # for logging user actions

    def _construct_initial_input_batch(self, inference_state, images):
        """! @brief 构造检测器使用的批输入和每帧提示占位符。

        @param inference_state 正在初始化的视频状态。
        @param images 已 resize、归一化的全部帧。

        文本槽位 0 是用户文本，槽位 1 是视觉提示标记；每帧各有一个 ``FindStage``，
        因而检测器可在不复制整段视频的情况下选择当前帧。
        """
        # 1) img_batch
        num_frames = len(images)
        device = self.device

        # 2) find_text_batch
        # "<text placeholder>" will be replaced by the actual text prompt when adding prompts
        find_text_batch = ["<text placeholder>", "visual"]

        # 3) find_inputs
        input_box_embedding_dim = 258  # historical default
        input_points_embedding_dim = 257  # historical default
        stages = [
            FindStage(
                img_ids=[stage_id],
                text_ids=[0],
                input_boxes=[torch.zeros(input_box_embedding_dim)],
                input_boxes_mask=[torch.empty(0, dtype=torch.bool)],
                input_boxes_label=[torch.empty(0, dtype=torch.long)],
                input_points=[torch.empty(0, input_points_embedding_dim)],
                input_points_mask=[torch.empty(0)],
                object_ids=[],
            )
            for stage_id in range(num_frames)
        ]
        for i in range(len(stages)):
            stages[i] = convert_my_tensors(stages[i])

        # Keep decoded frames on their load device; only prompt tensors go to GPU.
        input_batch = BatchedDatapoint(
            img_batch=images,
            find_text_batch=find_text_batch,
            find_inputs=copy_data_to_device(stages, device, non_blocking=True),
            find_targets=[None] * num_frames,
            find_metadatas=[None] * num_frames,
        )
        inference_state["input_batch"] = input_batch

        # 空几何提示使无框提示的帧也能走统一的检测器调用路径。
        bs = 1
        inference_state["constants"]["empty_geometric_prompt"] = Prompt(
            box_embeddings=torch.zeros(0, bs, 4, device=device),
            box_mask=torch.zeros(bs, 0, device=device, dtype=torch.bool),
            box_labels=torch.zeros(0, bs, device=device, dtype=torch.long),
            point_embeddings=torch.zeros(0, bs, 2, device=device),
            point_mask=torch.zeros(bs, 0, device=device, dtype=torch.bool),
            point_labels=torch.zeros(0, bs, device=device, dtype=torch.long),
        )

        # constructing an output list in inference state (we start with an empty list)
        inference_state["previous_stages_out"] = [None] * num_frames
        inference_state["text_prompt"] = None
        inference_state["per_frame_raw_point_input"] = [None] * num_frames
        inference_state["per_frame_raw_box_input"] = [None] * num_frames
        inference_state["per_frame_visual_prompt"] = [None] * num_frames
        inference_state["per_frame_geometric_prompt"] = [None] * num_frames
        inference_state["per_frame_cur_step"] = [0] * num_frames

        # placeholders for cached outputs
        # (note: currently, a single visual prompt embedding is shared for all frames)
        inference_state["visual_prompt_embed"] = None
        inference_state["visual_prompt_mask"] = None

    def _get_visual_prompt(self, inference_state, frame_idx, boxes_cxcywh, box_labels):
        """! @brief 将首次单框输入解释为视觉提示，其余框保留为几何细化提示。

        @param frame_idx 框所在帧。
        @param boxes_cxcywh 归一化中心点格式的累计框。
        @param box_labels 框的正负标签。
        @return 去除视觉框后的几何框、标签和新增的 ``Prompt``（若有）。

        首个框只用于提取目标外观 embedding，不能同时再作为几何框重复编码。
        """
        # If the frame hasn't had any inference results before (prompting or propagation),
        # we treat the first added box prompt as a visual prompt; otherwise, we treat
        # the first box just as a refinement prompt.
        is_new_visual_prompt = (
            inference_state["per_frame_visual_prompt"][frame_idx] is None
            and inference_state["previous_stages_out"][frame_idx] is None
        )
        if is_new_visual_prompt:
            if boxes_cxcywh.size(0) != 1:
                raise RuntimeError(
                    "visual prompts (box as an initial prompt) should only have one box, "
                    f"but got {boxes_cxcywh.shape=}"
                )
            if not box_labels.item():
                logging.warning("A negative box is added as a visual prompt.")
            # take the first box prompt as a visual prompt
            device = self.device
            new_visual_prompt = Prompt(
                box_embeddings=boxes_cxcywh[None, 0:1, :].to(device),  # (seq, bs, 4)
                box_mask=None,
                box_labels=box_labels[None, 0:1].to(device),  # (seq, bs)
                point_embeddings=None,
                point_mask=None,
                point_labels=None,
            )
            inference_state["per_frame_visual_prompt"][frame_idx] = new_visual_prompt
        else:
            new_visual_prompt = None

        # `boxes_cxcywh` and `box_labels` contains all the raw box inputs added so far
        # strip any visual prompt from the input boxes (for geometric prompt encoding)
        if inference_state["per_frame_visual_prompt"][frame_idx] is not None:
            boxes_cxcywh = boxes_cxcywh[1:]
            box_labels = box_labels[1:]

        return boxes_cxcywh, box_labels, new_visual_prompt

    def _resolve_start_frame_idx(self, inference_state, start_frame_idx, reverse):
        if start_frame_idx is not None:
            return start_frame_idx
        anchor = inference_state.get("_bidirectional_anchor")
        if anchor is not None and anchor["first_reverse"] != reverse:
            return anchor["frame_idx"]
        for frame_idx, out in enumerate(inference_state["previous_stages_out"]):
            if out is not None:
                return frame_idx
        raise RuntimeError(
            "No prompts are received on any frames. "
            "Please add prompt on at least one frame before propagation."
        )

    def _get_processing_order(
        self, inference_state, start_frame_idx, max_frame_num_to_track, reverse
    ):
        """Return the inclusive tracking range, excluding the anchor in reverse."""
        num_frames = inference_state["num_frames"]
        start_frame_idx = self._resolve_start_frame_idx(
            inference_state, start_frame_idx, reverse
        )
        if max_frame_num_to_track is None:
            # default: track all the frames in the video
            max_frame_num_to_track = num_frames
        if reverse:
            end_frame_idx = start_frame_idx - max_frame_num_to_track
            end_frame_idx = max(end_frame_idx, 0)
            processing_order = range(start_frame_idx - 1, end_frame_idx - 1, -1)
        else:
            end_frame_idx = start_frame_idx + max_frame_num_to_track
            end_frame_idx = min(end_frame_idx, num_frames - 1)
            processing_order = range(start_frame_idx, end_frame_idx + 1)
        return processing_order, end_frame_idx

    def _prepare_bidirectional_anchor(
        self, inference_state, start_frame_idx, reverse, run_full=True
    ):
        """Snapshot the prompt frame or restore it before tracking the other side."""
        anchor = inference_state.get("_bidirectional_anchor")
        if anchor is not None and anchor["frame_idx"] != start_frame_idx:
            inference_state.pop("_bidirectional_anchor")
            anchor = None
        if anchor is not None:
            if anchor["first_reverse"] == reverse:
                return
            inference_state.pop("_bidirectional_anchor")
            if not run_full:
                return
            first_metadata = inference_state["tracker_metadata"]
            inference_state["tracker_inference_states"] = []
            states, metadata = _restore_state_from_cpu(anchor["tracker_state"], {})
            for state in states:
                state["cached_features"] = inference_state["feature_cache"]
            metadata["max_obj_id"] = max(
                metadata["max_obj_id"], first_metadata["max_obj_id"]
            )
            for obj_id, score in first_metadata["obj_id_to_score"].items():
                metadata["obj_id_to_score"].setdefault(obj_id, score)
            for frame_idx, scores in first_metadata[
                "obj_id_to_tracker_score_frame_wise"
            ].items():
                metadata["obj_id_to_tracker_score_frame_wise"][frame_idx].update(scores)
            if self.rank == 0:
                suppressed = metadata["rank0_metadata"]["suppressed_obj_ids"]
                for frame_idx, obj_ids in first_metadata["rank0_metadata"][
                    "suppressed_obj_ids"
                ].items():
                    suppressed[frame_idx].update(obj_ids)
            inference_state["tracker_inference_states"] = states
            inference_state["tracker_metadata"] = metadata
            return

        if not run_full:
            return
        clean_frame = inference_state.pop("_clean_anchor_frame", None)
        has_opposite_frames = (
            start_frame_idx < inference_state["num_frames"] - 1
            if reverse
            else start_frame_idx > 0
        )
        metadata = inference_state["tracker_metadata"]
        if clean_frame == start_frame_idx and has_opposite_frames and metadata:
            states = inference_state["tracker_inference_states"]
            memo = {
                id(state["cached_features"]): None
                for state in states
                if "cached_features" in state
            }
            inference_state["_bidirectional_anchor"] = {
                "frame_idx": start_frame_idx,
                "first_reverse": reverse,
                "tracker_state": _clone_state_to_cpu((states, metadata), {}, memo),
            }

    @torch.inference_mode()
    def propagate_in_video(
        self,
        inference_state,
        start_frame_idx=None,
        max_frame_num_to_track=None,
        reverse=False,
    ):
        """Propagate one text task, retaining the original per-output API."""
        for outputs in self._propagate_in_video_frames(
            inference_state, start_frame_idx, max_frame_num_to_track, reverse
        ):
            yield from outputs

    def _propagate_in_video_frames(
        self,
        inference_state,
        start_frame_idx=None,
        max_frame_num_to_track=None,
        reverse=False,
    ):
        """! @brief 按一个时间方向执行整段视频的检测、跟踪与流式输出。

        @param inference_state 当前视频状态。
        @param start_frame_idx 传播锚点；为空则选最早提示帧。
        @param max_frame_num_to_track 最大跟踪范围。
        @param reverse 是否反向传播。
        @yield ``(frame_idx, outputs)``，输出已还原到原视频尺寸。

        模型实际逐帧推进；``hotstart_delay`` 可暂存前几帧，等对象稳定后再输出，
        从而避免起始帧的短暂误检形成 masklet。
        """
        # 首次 add_prompt 保持 eager，用以填充 decoder 缓冲；传播时才开始编译。
        # note that it's intentionally added to `self.propagate_in_video`, so that the first
        # `self.add_prompt` call will be done in eager mode to fill in the decoder buffers
        # such as positional encoding cache)
        detector_only = inference_state.get("detector_only", False)
        start_frame_idx = self._resolve_start_frame_idx(
            inference_state, start_frame_idx, reverse
        )
        processing_order, end_frame_idx = self._get_processing_order(
            inference_state,
            start_frame_idx,
            max_frame_num_to_track,
            reverse=reverse,
        )
        if detector_only and reverse:
            # No temporal anchor: include the requested start frame in both directions.
            processing_order = range(
                processing_order.start + 1, processing_order.stop, -1
            )
        if not detector_only:
            self._prepare_bidirectional_anchor(
                inference_state,
                start_frame_idx,
                reverse,
                run_full=bool(processing_order),
            )
        if not processing_order:
            return
        if not detector_only:
            self._compile_model()
        lo, hi = sorted((processing_order[0], processing_order[-1]))

        # 检测器也要了解传播边界，才能让分布式帧调度与本次跟踪范围一致。
        inference_state["feature_cache"]["tracking_bounds"] = {
            "max_frame_num_to_track": max_frame_num_to_track,
            "propagate_in_video_start_frame_idx": start_frame_idx,
        }

        hotstart_buffer = []
        hotstart_removed_obj_ids = set()
        # when deciding whether to output a masklet on `yield_frame_idx`, we check whether the object is confirmed
        # in a future frame (`unconfirmed_frame_delay` frames after the current frame). For example, if we require
        # an object to be detected in 3 consecutive frames to be confirmed, then we look 2 frames in the future --
        # e.g., we output an object on frame 4 only if it becomes confirmed on frame 6.
        unconfirmed_status_delay = self.masklet_confirmation_consecutive_det_thresh - 1
        unconfirmed_obj_ids_per_frame = {}  # frame_idx -> hidden_obj_ids
        for frame_idx in _frame_progress(
            processing_order,
            inference_state["num_frames"],
            reverse,
            desc="propagate_in_video",
            disable=self.rank > 0 or not getattr(self, "progress", True),
        ):
            # 每帧同时生成新检测并传播旧对象，随后在父类中完成关联和 memory 更新。
            out = self._run_single_frame_inference(inference_state, frame_idx, reverse)

            if detector_only:
                yield [
                    (
                        frame_idx,
                        self._postprocess_output(inference_state, out)
                        if self.rank == 0
                        else None,
                    )
                ]
                continue

            if self.hotstart_delay > 0:
                # accumulate the outputs for the first `hotstart_delay` frames
                hotstart_buffer.append([frame_idx, out])
                # update the object IDs removed by hotstart so that we don't output them
                if self.rank == 0:
                    hotstart_removed_obj_ids.update(out["removed_obj_ids"])
                    unconfirmed_obj_ids = out.get("unconfirmed_obj_ids", None)
                    if unconfirmed_obj_ids is not None:
                        unconfirmed_obj_ids_per_frame[frame_idx] = unconfirmed_obj_ids

                if frame_idx == end_frame_idx:
                    # we reached the end of propagation -- yield all frames in the buffer
                    yield_list = hotstart_buffer
                    hotstart_buffer = []
                elif len(hotstart_buffer) >= self.hotstart_delay:
                    # we have enough frames -- yield and remove the first (oldest) frame from the buffer
                    yield_list = hotstart_buffer[:1]
                    hotstart_buffer = hotstart_buffer[1:]
                else:
                    # not enough frames yet -- skip yielding
                    yield_list = []
            else:
                yield_list = [(frame_idx, out)]  # output the current frame

            frame_outputs = []
            for yield_frame_idx, yield_out in yield_list:
                # post-process the output and yield it
                if self.rank == 0:
                    suppressed_obj_ids = yield_out["suppressed_obj_ids"]
                    unconfirmed_status_frame_idx = (
                        yield_frame_idx + unconfirmed_status_delay
                        if not reverse
                        else yield_frame_idx - unconfirmed_status_delay
                    )

                    unconfirmed_status_frame_idx = max(
                        lo, min(unconfirmed_status_frame_idx, hi)
                    )

                    unconfirmed_obj_ids = unconfirmed_obj_ids_per_frame.get(
                        unconfirmed_status_frame_idx, None
                    )
                    postprocessed_out = self._postprocess_output(
                        inference_state,
                        yield_out,
                        hotstart_removed_obj_ids,
                        suppressed_obj_ids,
                        unconfirmed_obj_ids,
                    )

                    self._cache_frame_outputs(
                        inference_state,
                        yield_frame_idx,
                        yield_out["obj_id_to_mask"],
                        suppressed_obj_ids=suppressed_obj_ids,
                        removed_obj_ids=hotstart_removed_obj_ids,
                        unconfirmed_obj_ids=unconfirmed_obj_ids,
                        obj_id_to_score=yield_out["obj_id_to_score"],
                    )
                else:
                    postprocessed_out = None  # no output on other GPUs
                inference_state.setdefault("_propagated_full_frames", set()).add(
                    yield_frame_idx
                )
                frame_outputs.append((yield_frame_idx, postprocessed_out))
            yield frame_outputs

    @torch.inference_mode()
    def add_text_prompts(
        self, inference_state, frame_idx, texts, geometry_prompts=None
    ):
        """Initialize independent tasks, optionally sharing only visual features."""
        if self.world_size != 1:
            raise ValueError("multi-text video batches require a single GPU")
        if hasattr(self.detector.backbone, "learned_prompt"):
            raise ValueError("multi-text batches require the text backbone")
        if (
            not isinstance(texts, list)
            or not texts
            or any(
                not isinstance(text, str)
                or not text.strip()
                or text.strip() == "visual"
                for text in texts
            )
        ):
            raise ValueError("texts must be a nonempty list of nonempty text prompts")
        if len(set(texts)) != len(texts):
            raise ValueError("text prompts must be unique")
        if not 0 <= frame_idx < inference_state["num_frames"]:
            raise ValueError("prompt frame must be inside the video")
        if geometry_prompts is not None and (
            not isinstance(geometry_prompts, list)
            or len(geometry_prompts) != len(texts)
            or any(
                geometry is not None and not isinstance(geometry, dict)
                for geometry in geometry_prompts
            )
        ):
            raise ValueError("geometry prompts must align with text prompts")
        self.reset_state(inference_state)
        images = inference_state["input_batch"].img_batch
        states = [
            self._init_state_from_images(
                images,
                inference_state["orig_height"],
                inference_state["orig_width"],
                inference_state["offload_state_to_cpu"],
                inference_state["is_image_only"],
                inference_state.get("cache_frame_outputs", True),
            )
            for _ in texts
        ]
        if geometry_prompts is not None:
            shared = {}
            outputs = []
            for state, text, geometry in zip(
                states, texts, geometry_prompts, strict=True
            ):
                state["shared_visual_features"] = shared
                _, output = self.add_prompt(
                    state, frame_idx, text_str=text, geometry_prompts=geometry or None
                )
                outputs.append(output)
            inference_state["text_prompt_states"] = states
            return frame_idx, outputs
        inference_state["text_prompt_states"] = states
        for state, text in zip(states, texts):
            state["text_prompt"] = text
            state["input_batch"].find_text_batch[0] = text
        num_prompts = len(texts)
        inference_state["text_batch_input"] = replace(
            inference_state["input_batch"],
            find_text_batch=[*texts, "visual"],
            find_inputs=[
                replace(
                    stage,
                    img_ids=torch.full((num_prompts,), t, device=self.device),
                    text_ids=torch.arange(num_prompts, device=self.device),
                )
                for t, stage in enumerate(inference_state["input_batch"].find_inputs)
            ],
        )
        inference_state["text_batch_geometry"] = self.detector._get_dummy_prompt(
            num_prompts
        )
        self._run_text_batch_detection(inference_state, frame_idx, reverse=False)
        outputs = []
        for state in states:
            out = self._run_single_frame_inference(state, frame_idx, reverse=False)
            self._cache_frame_outputs(
                state,
                frame_idx,
                out["obj_id_to_mask"],
                obj_id_to_score=out["obj_id_to_score"],
            )
            state["_clean_anchor_frame"] = frame_idx
            outputs.append(self._postprocess_output(state, out))
        return frame_idx, outputs

    def _run_text_batch_detection(self, inference_state, frame_idx, reverse):
        states = inference_state["text_prompt_states"]
        shared_cache = inference_state["feature_cache"]
        detections = self.run_backbone_and_detection(
            frame_idx=frame_idx,
            num_frames=inference_state["num_frames"],
            input_batch=inference_state["text_batch_input"],
            geometric_prompt=inference_state["text_batch_geometry"],
            feature_cache=shared_cache,
            reverse=reverse,
            allow_new_detections=True,
            return_by_prompt=True,
        )
        if len(detections) != len(states):
            raise RuntimeError("detector returned an unexpected text batch size")
        for state, detection in zip(states, detections):
            cache = state["feature_cache"]
            # Share only immutable visual features, never text-conditioned detector caches.
            cache[frame_idx] = shared_cache[frame_idx]
            cache.pop(frame_idx - 1 if not reverse else frame_idx + 1, None)
            cache["batched_detection"] = (frame_idx, detection)

    @torch.inference_mode()
    def propagate_in_video_batch(
        self,
        inference_state,
        start_frame_idx=None,
        max_frame_num_to_track=None,
        reverse=False,
    ):
        """Advance all text tasks frame-by-frame, preserving hotstart semantics."""
        states = inference_state.get("text_prompt_states")
        if not states:
            raise ValueError("initialize the session with add_text_prompts first")
        resolved_start = self._resolve_start_frame_idx(
            states[0], start_frame_idx, reverse
        )
        run_detection = "text_batch_input" in inference_state
        if hasattr(self, "parse_action_history_for_propagation"):
            modes = [
                self.parse_action_history_for_propagation(
                    state,
                    start_frame_idx=resolved_start,
                    max_frame_num_to_track=max_frame_num_to_track,
                    reverse=reverse,
                )[0]
                for state in states
            ]
            if len(set(modes)) != 1 or modes[0] not in (
                "propagation_full",
                "propagation_fetch",
            ):
                raise ValueError("text batches require aligned, unedited text tasks")
            run_detection = run_detection and modes[0] == "propagation_full"
        order, _ = self._get_processing_order(
            states[0], resolved_start, max_frame_num_to_track, reverse
        )
        if not order:
            for state in states:
                self._prepare_bidirectional_anchor(
                    state, resolved_start, reverse, run_full=False
                )
            return
        generators = [
            self._propagate_in_video_frames(
                state, resolved_start, max_frame_num_to_track, reverse
            )
            for state in states
        ]
        try:
            for frame_idx in order:
                if run_detection:
                    self._run_text_batch_detection(inference_state, frame_idx, reverse)
                results = [next(generator) for generator in generators]
                frame_ids = [[index for index, _ in result] for result in results]
                if any(ids != frame_ids[0] for ids in frame_ids[1:]):
                    raise RuntimeError("text tasks emitted different frame orders")
                for items in zip(*results):
                    yield items[0][0], [item[1] for item in items]
        finally:
            for generator in generators:
                generator.close()

    def _run_single_frame_inference(self, inference_state, frame_idx, reverse):
        """! @brief 执行一帧的检测—跟踪联合推理，并原地更新视频状态。

        @param frame_idx 当前帧索引。
        @param reverse 是否反向时间传播。
        @return 含对象掩码、检测分数、跟踪分数和状态统计的内部结果。

        允许新增检测仅取决于文本或本帧几何提示；没有提示的后续帧仍会传播已有
        对象，但不会凭空创建新的对象 ID。
        """
        # prepare inputs
        input_batch = inference_state["input_batch"]
        tracker_states_local = inference_state["tracker_inference_states"]
        has_text_prompt = inference_state["text_prompt"] is not None
        has_geometric_prompt = (
            inference_state["per_frame_geometric_prompt"][frame_idx] is not None
        )
        if inference_state.get("detector_only", False):
            det_out = self.run_backbone_and_detection(
                frame_idx=frame_idx,
                num_frames=inference_state["num_frames"],
                reverse=reverse,
                input_batch=input_batch,
                geometric_prompt=(
                    inference_state["per_frame_geometric_prompt"][frame_idx]
                    if has_geometric_prompt
                    else inference_state["constants"]["empty_geometric_prompt"]
                ),
                feature_cache=inference_state["feature_cache"],
                allow_new_detections=has_text_prompt or has_geometric_prompt,
                prepare_tracker_features=False,
            )
            inference_state["previous_stages_out"][frame_idx] = (
                "_THIS_FRAME_HAS_OUTPUTS_"
            )
            return {"det_out": det_out}
        # 父类将检测器和 tracker 合并为一个原子帧步骤，避免两者使用不一致的状态。
        (
            obj_id_to_mask,
            obj_id_to_score,
            tracker_states_local_new,
            tracker_metadata_new,
            frame_stats,
            _,
            det_out,
        ) = self._det_track_one_frame(
            frame_idx=frame_idx,
            num_frames=inference_state["num_frames"],
            reverse=reverse,
            input_batch=input_batch,
            geometric_prompt=(
                inference_state["constants"]["empty_geometric_prompt"]
                if not has_geometric_prompt
                else inference_state["per_frame_geometric_prompt"][frame_idx]
            ),
            tracker_states_local=tracker_states_local,
            tracker_metadata_prev=inference_state["tracker_metadata"],
            feature_cache=inference_state["feature_cache"],
            orig_vid_height=inference_state["orig_height"],
            orig_vid_width=inference_state["orig_width"],
            is_image_only=inference_state["is_image_only"],
            allow_new_detections=has_text_prompt or has_geometric_prompt,
        )
        # update inference state
        inference_state["tracker_inference_states"] = tracker_states_local_new
        inference_state["tracker_metadata"] = tracker_metadata_new
        if "memory_export_directory" in inference_state:
            from sam3.model.bidirectional_memory import export_memory_frame

            export_memory_frame(inference_state, frame_idx)
        # 标记帧已计算，使后续的默认传播起点可以复用该信息。
        inference_state["previous_stages_out"][frame_idx] = "_THIS_FRAME_HAS_OUTPUTS_"

        out = {
            "obj_id_to_mask": obj_id_to_mask,
            "obj_id_to_score": obj_id_to_score,  # first frame detection score
            "obj_id_to_tracker_score": tracker_metadata_new[
                "obj_id_to_tracker_score_frame_wise"
            ][frame_idx],
            "det_out": det_out,
        }
        # removed_obj_ids is only needed on rank 0 to handle hotstart delay buffer
        if self.rank == 0:
            rank0_metadata = tracker_metadata_new["rank0_metadata"]
            removed_obj_ids = rank0_metadata["removed_obj_ids"]
            out["removed_obj_ids"] = removed_obj_ids
            out["suppressed_obj_ids"] = rank0_metadata["suppressed_obj_ids"][frame_idx]
            out["frame_stats"] = frame_stats
            if self.masklet_confirmation_enable:
                status = rank0_metadata["masklet_confirmation"]["status"]
                is_unconfirmed = status == MaskletConfirmationStatus.UNCONFIRMED.value
                out["unconfirmed_obj_ids"] = tracker_metadata_new["obj_ids_all_gpu"][
                    is_unconfirmed
                ].tolist()
            else:
                out["unconfirmed_obj_ids"] = []

        return out

    def _union_detector_mask(self, det_out, height, width):
        """Video-resolution union of thresholded detector masks; empty if none."""
        empty = np.zeros((height, width), dtype=bool)
        if not det_out:
            return empty
        masks = det_out.get("mask")
        if masks is None or masks.numel() == 0:
            return empty
        video = F.interpolate(
            masks.unsqueeze(1).float(),
            size=(height, width),
            mode="bilinear",
            align_corners=False,
        )
        return video.squeeze(1).gt(0).any(dim=0).cpu().numpy()

    def _postprocess_output(
        self,
        inference_state,
        out,
        removed_obj_ids=None,
        suppressed_obj_ids=None,
        unconfirmed_obj_ids=None,
    ):
        """! @brief 过滤内部对象并生成客户端可用的原尺寸掩码和归一化框。

        @param out 当前帧的内部对象掩码和分数。
        @param removed_obj_ids,suppressed_obj_ids,unconfirmed_obj_ids 不应展示的对象集合。
        @return NumPy 格式的对象 ID、分数、``xywh`` 框和二值掩码。

        非重叠约束在这里再次作用于最终显示掩码；它不改变 tracker 已存的 memory。
        """
        if inference_state.get("detector_only", False):
            mask = self._union_detector_mask(
                out["det_out"],
                inference_state["orig_height"],
                inference_state["orig_width"],
            )
            count = int(mask.any())
            return {
                # ID 0 denotes the foreground union, not a persistent instance.
                "out_obj_ids": np.arange(count, dtype=np.int64),
                "out_probs": np.empty(0, dtype=np.float32),
                "out_binary_masks": mask[None][:count],
                "out_detector_mask": mask,
            }

        obj_id_to_mask = out["obj_id_to_mask"]  # 内部低分辨率/视频分辨率布尔 mask
        curr_obj_ids = sorted(obj_id_to_mask.keys())
        H_video, W_video = inference_state["orig_height"], inference_state["orig_width"]
        if len(curr_obj_ids) == 0:
            out_obj_ids = torch.zeros(0, dtype=torch.int64)
            out_probs = torch.zeros(0, dtype=torch.float32)
            out_tracker_probs = torch.zeros(0, dtype=torch.float32)
            out_binary_masks = torch.zeros(0, H_video, W_video, dtype=torch.bool)
            out_boxes_xywh = torch.zeros(0, 4, dtype=torch.float32)
        else:
            out_obj_ids = torch.tensor(curr_obj_ids, dtype=torch.int64)
            out_probs = torch.tensor(
                [out["obj_id_to_score"][obj_id] for obj_id in curr_obj_ids]
            )
            out_tracker_probs = torch.tensor(
                [
                    (
                        out["obj_id_to_tracker_score"][obj_id]
                        if obj_id in out["obj_id_to_tracker_score"]
                        else 0.0
                    )
                    for obj_id in curr_obj_ids
                ]
            )
            out_binary_masks = torch.cat(
                [obj_id_to_mask[obj_id] for obj_id in curr_obj_ids], dim=0
            )

            assert out_binary_masks.dtype == torch.bool
            # 先删除空 mask，再移除热启动、遮挡或确认逻辑要求隐藏的对象。
            keep = out_binary_masks.any(dim=(1, 2)).cpu()
            # hide outputs for those object IDs in `obj_ids_to_hide`
            obj_ids_to_hide = []
            if suppressed_obj_ids is not None:
                obj_ids_to_hide.extend(suppressed_obj_ids)
            if removed_obj_ids is not None:
                obj_ids_to_hide.extend(removed_obj_ids)
            if unconfirmed_obj_ids is not None:
                obj_ids_to_hide.extend(unconfirmed_obj_ids)
            if len(obj_ids_to_hide) > 0:
                obj_ids_to_hide_t = torch.tensor(obj_ids_to_hide, dtype=torch.int64)
                keep &= ~torch.isin(out_obj_ids, obj_ids_to_hide_t)

            # slice those valid entries from the original outputs
            keep_idx = torch.nonzero(keep, as_tuple=True)[0]
            keep_idx_gpu = keep_idx.pin_memory().to(
                device=out_binary_masks.device, non_blocking=True
            )

            out_obj_ids = torch.index_select(out_obj_ids, 0, keep_idx)
            out_probs = torch.index_select(out_probs, 0, keep_idx)
            out_tracker_probs = torch.index_select(out_tracker_probs, 0, keep_idx)
            out_binary_masks = torch.index_select(out_binary_masks, 0, keep_idx_gpu)

            if perflib.is_enabled:
                out_boxes_xyxy = perf_masks_to_boxes(
                    out_binary_masks, out_obj_ids.tolist()
                )
            else:
                out_boxes_xyxy = masks_to_boxes(out_binary_masks)

            out_boxes_xywh = box_xyxy_to_xywh(out_boxes_xyxy)  # convert to xywh format
            # normalize boxes
            out_boxes_xywh[..., 0] /= W_video
            out_boxes_xywh[..., 1] /= H_video
            out_boxes_xywh[..., 2] /= W_video
            out_boxes_xywh[..., 3] /= H_video

        # apply non-overlapping constraints on the existing masklets
        if out_binary_masks.shape[0] > 1:
            assert len(out_binary_masks) == len(out_tracker_probs)
            out_binary_masks = (
                self.tracker._apply_object_wise_non_overlapping_constraints(
                    out_binary_masks.unsqueeze(1),
                    out_tracker_probs.unsqueeze(1).to(out_binary_masks.device),
                    background_value=0,
                ).squeeze(1)
            ) > 0

        outputs = {
            "out_obj_ids": out_obj_ids.cpu().numpy(),
            "out_probs": out_probs.cpu().numpy(),
            "out_tracker_probs": out_tracker_probs.cpu().numpy(),
            "out_boxes_xywh": out_boxes_xywh.cpu().numpy(),
            "out_binary_masks": out_binary_masks.cpu().numpy(),
            "out_detector_mask": self._union_detector_mask(
                out.get("det_out"), H_video, W_video
            ),
            "frame_stats": out.get("frame_stats", None),
        }
        return outputs

    def _cache_frame_outputs(
        self,
        inference_state,
        frame_idx,
        obj_id_to_mask,
        suppressed_obj_ids=None,
        removed_obj_ids=None,
        unconfirmed_obj_ids=None,
        obj_id_to_score=None,
    ):
        """! @brief 缓存一帧对交互细化可见的对象掩码。

        被抑制、移除或尚未确认的对象不会进入缓存，避免后续交互把临时对象当作
        已存在的 tracker 输出。
        """
        # 缓存是浅拷贝：只过滤对象映射，不复制可能很大的掩码 Tensor。
        filtered_obj_id_to_mask = obj_id_to_mask.copy()

        objects_to_exclude = set()
        if suppressed_obj_ids is not None:
            objects_to_exclude.update(suppressed_obj_ids)
        if removed_obj_ids is not None:
            objects_to_exclude.update(removed_obj_ids)
        if unconfirmed_obj_ids is not None:
            objects_to_exclude.update(unconfirmed_obj_ids)

        if objects_to_exclude:
            for obj_id in objects_to_exclude:
                if obj_id in filtered_obj_id_to_mask:
                    del filtered_obj_id_to_mask[obj_id]

        if inference_state.get("cache_frame_outputs", True):
            inference_state["cached_frame_outputs"][frame_idx] = filtered_obj_id_to_mask
        if obj_id_to_score is None:
            obj_id_to_score = inference_state["tracker_metadata"].get(
                "obj_id_to_score", {}
            )
        inference_state.setdefault("cached_frame_scores", {})[frame_idx] = {
            obj_id: obj_id_to_score[obj_id]
            for obj_id in filtered_obj_id_to_mask
            if obj_id in obj_id_to_score
        }

    def _build_tracker_output(
        self, inference_state, frame_idx, refined_obj_id_to_mask=None
    ):
        """! @brief 以缓存输出为基底，合并本轮交互细化得到的对象掩码。

        @return 对象掩码及其逐帧检测分数。
        """
        if (
            "cached_frame_outputs" in inference_state
            and frame_idx in inference_state["cached_frame_outputs"]
        ):
            obj_id_to_mask = inference_state["cached_frame_outputs"][frame_idx].copy()
        else:
            obj_id_to_mask = {}

        if refined_obj_id_to_mask is not None:
            for obj_id, refined_mask in refined_obj_id_to_mask.items():
                assert (
                    refined_mask is not None
                ), f"Refined mask data must be provided for obj_id {obj_id}"
                obj_id_to_mask[obj_id] = refined_mask

        scores = inference_state["tracker_metadata"]["obj_id_to_score"]
        frame_scores = inference_state.get("cached_frame_scores", {}).get(frame_idx, {})
        obj_id_to_score = {
            obj_id: (
                frame_scores[obj_id] if obj_id in frame_scores else scores[obj_id]
            )
            for obj_id in obj_id_to_mask
        }
        return obj_id_to_mask, obj_id_to_score

    def _compile_model(self):
        """! @brief 按需编译检测器和 tracker 的热点前向图。

        编译仅影响性能与首次传播延迟，不改变视频推理的数据流或算法结果。
        """
        is_compiled = getattr(self, "_model_is_compiled", False)
        if is_compiled or not self.compile_model:
            return

        import torch._dynamo

        # a larger cache size to hold varying number of shapes for torch.compile
        # see https://github.com/pytorch/pytorch/blob/v2.5.1/torch/_dynamo/config.py#L42-L49
        torch._dynamo.config.cache_size_limit = 128
        torch._dynamo.config.accumulated_cache_size_limit = 2048
        torch._dynamo.config.capture_scalar_outputs = True
        torch._dynamo.config.suppress_errors = True

        # Compile module components
        # skip compilation of `_encode_prompt` since it sometimes tiggger SymInt errors
        # self._encode_prompt = clone_output_wrapper(
        #     torch.compile(self._encode_prompt, fullgraph=True, mode="max-autotune")
        # )

        ## Compile SAM3 model components
        self.detector.backbone.vision_backbone.forward = clone_output_wrapper(
            torch.compile(
                self.detector.backbone.vision_backbone.forward,
                fullgraph=True,
                mode="max-autotune",
            )
        )
        self.detector.transformer.encoder.forward = clone_output_wrapper(
            torch.compile(
                self.detector.transformer.encoder.forward,
                fullgraph=True,
                mode="max-autotune",
            )
        )
        self.detector.transformer.decoder.forward = clone_output_wrapper(
            torch.compile(
                self.detector.transformer.decoder.forward,
                fullgraph=True,
                mode="max-autotune",
                dynamic=False,
            )
        )

        self.detector.segmentation_head.forward = clone_output_wrapper(
            torch.compile(
                self.detector.segmentation_head.forward,
                fullgraph=True,
                mode="max-autotune",
            )
        )

        ## Compile Tracker model components
        self.tracker.maskmem_backbone.forward = compile_wrapper(
            self.tracker.maskmem_backbone.forward,
            mode="max-autotune-no-cudagraphs",
            fullgraph=True,
            dynamic=False,
        )

        self.tracker.transformer.encoder.forward = shape_logging_wrapper(
            compile_wrapper(
                self.tracker.transformer.encoder.forward,
                mode="max-autotune-no-cudagraphs",
                fullgraph=True,
                dynamic=True,
            ),
            keep_kwargs=["src", "src_pos", "prompt", "prompt_pos"],
        )

        self.tracker.sam_mask_decoder.forward = compile_wrapper(
            self.tracker.sam_mask_decoder.forward,
            mode="max-autotune",
            fullgraph=True,
            dynamic=False,  # Accuracy regression on True
        )

        self._model_is_compiled = True

    def _warm_up_vg_propagation(self, inference_state, start_frame_idx=0):
        # use different tracking score thresholds for each round to simulate different number of output objects
        num_objects_list = range(self.num_obj_for_compile + 1)
        new_det_score_thresh_list = [0.3, 0.5, 0.7]
        num_rounds = len(new_det_score_thresh_list)
        orig_new_det_thresh = self.new_det_thresh

        for i, thresh in enumerate(new_det_score_thresh_list):
            self.new_det_thresh = thresh
            for num_objects in num_objects_list:
                logger.info(f"{i + 1}/{num_rounds} warming up model compilation")
                self.add_prompt(
                    inference_state, frame_idx=start_frame_idx, text_str="cat"
                )
                logger.info(
                    f"{i + 1}/{num_rounds} warming up model compilation -- simulating {num_objects}/{self.num_obj_for_compile} objects"
                )
                inference_state = self.add_fake_objects_to_inference_state(
                    inference_state, num_objects, frame_idx=start_frame_idx
                )
                inference_state["tracker_metadata"]["rank0_metadata"].update(
                    {
                        "masklet_confirmation": {
                            "status": np.zeros(num_objects, dtype=np.int64),
                            "consecutive_det_num": np.zeros(
                                num_objects, dtype=np.int64
                            ),
                        }
                    }
                )
                for _ in self.propagate_in_video(
                    inference_state, start_frame_idx, reverse=False
                ):
                    pass
                for _ in self.propagate_in_video(
                    inference_state, start_frame_idx, reverse=True
                ):
                    pass
                self.reset_state(inference_state)
                logger.info(
                    f"{i + 1}/{num_rounds} warming up model compilation -- completed round {i + 1} out of {num_rounds}"
                )

        # Warm up Tracker memory encoder with varying input shapes
        num_iters = 3
        feat_size = self.tracker.sam_image_embedding_size**2  # 72 * 72 = 5184
        hidden_dim = self.tracker.hidden_dim  # 256
        mem_dim = self.tracker.mem_dim  # 64
        for _ in tqdm(range(num_iters), disable=not getattr(self, "progress", True)):
            for b in range(1, self.num_obj_for_compile + 1):
                for i in range(
                    1,
                    self.tracker.max_cond_frames_in_attn + self.tracker.num_maskmem,
                ):
                    for j in range(
                        self.tracker.max_cond_frames_in_attn
                        + self.tracker.max_obj_ptrs_in_encoder
                    ):
                        num_obj_ptr_tokens = (hidden_dim // mem_dim) * j
                        src = torch.randn(feat_size, b, hidden_dim, device=self.device)
                        src_pos = torch.randn(
                            feat_size, b, hidden_dim, device=self.device
                        )
                        prompt = torch.randn(
                            feat_size * i + num_obj_ptr_tokens,
                            b,
                            mem_dim,
                            device=self.device,
                        )
                        prompt_pos = torch.randn(
                            feat_size * i + num_obj_ptr_tokens,
                            b,
                            mem_dim,
                            device=self.device,
                        )

                        self.tracker.transformer.encoder.forward(
                            src=src,
                            src_pos=src_pos,
                            prompt=prompt,
                            prompt_pos=prompt_pos,
                            num_obj_ptr_tokens=num_obj_ptr_tokens,
                        )

        self.new_det_thresh = orig_new_det_thresh
        return inference_state

    def add_fake_objects_to_inference_state(
        self, inference_state, num_objects, frame_idx
    ):
        new_det_obj_ids_local = np.arange(num_objects)
        high_res_H, high_res_W = (
            self.tracker.maskmem_backbone.mask_downsampler.interpol_size
        )
        new_det_masks = torch.ones(
            len(new_det_obj_ids_local), high_res_H, high_res_W
        ).to(self.device)

        inference_state["tracker_inference_states"] = self._tracker_add_new_objects(
            frame_idx=frame_idx,
            num_frames=inference_state["num_frames"],
            new_obj_ids=new_det_obj_ids_local,
            new_obj_masks=new_det_masks,
            tracker_states_local=inference_state["tracker_inference_states"],
            orig_vid_height=inference_state["orig_height"],
            orig_vid_width=inference_state["orig_width"],
            feature_cache=inference_state["feature_cache"],
        )

        # Synthesize obj_id_to_mask data for cached_frame_outputs to support _build_tracker_output during warmup
        obj_id_to_mask = {}
        if num_objects > 0:
            H_video = inference_state["orig_height"]
            W_video = inference_state["orig_width"]

            video_res_masks = F.interpolate(
                new_det_masks.unsqueeze(1),  # Add channel dimension for interpolation
                size=(H_video, W_video),
                mode="bilinear",
                align_corners=False,
            )  # (num_objects, 1, H_video, W_video)
            for i, obj_id in enumerate(new_det_obj_ids_local):
                obj_id_to_mask[obj_id] = (video_res_masks[i] > 0.0).to(torch.bool)
        if self.rank == 0:
            for fidx in range(inference_state["num_frames"]):
                self._cache_frame_outputs(inference_state, fidx, obj_id_to_mask)

        inference_state["tracker_metadata"].update(
            {
                "obj_ids_per_gpu": [np.arange(num_objects)],
                "obj_ids_all_gpu": np.arange(num_objects),  # Same as 1 GPU
                "num_obj_per_gpu": [num_objects],
                "obj_id_to_score": {i: 1.0 for i in range(num_objects)},
                "max_obj_id": num_objects,
                "rank0_metadata": {
                    "masklet_confirmation": {
                        "status": np.zeros(num_objects, dtype=np.int64),
                        "consecutive_det_num": np.zeros(num_objects, dtype=np.int64),
                    },
                    "removed_obj_ids": set(),
                    "suppressed_obj_ids": defaultdict(set),
                },
            }
        )
        return inference_state

    @torch.inference_mode()
    @torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    def warm_up_compilation(self):
        """
        Warm up the model by running a dummy inference to compile the model. This is
        useful to avoid the compilation overhead in the first inference call.
        """
        if not self.compile_model:
            return
        self._warm_up_complete = False
        if self.device.type != "cuda":
            raise RuntimeError(
                f"The model must be on CUDA for warm-up compilation, got {self.device=}."
            )

        # temporally set to single GPU temporarily for warm-up compilation
        orig_rank = self.rank
        orig_world_size = self.world_size
        self.rank = self.detector.rank = 0
        self.world_size = self.detector.world_size = 1
        orig_recondition_every_nth_frame = self.recondition_every_nth_frame
        # self.recondition_every_nth_frame = 2

        # Get a random video
        inference_state = self.init_state(resource_path="<load-dummy-video-30>")
        start_frame_idx = 0

        # Run basic propagation warm-up
        inference_state = self._warm_up_vg_propagation(inference_state, start_frame_idx)

        logger.info("Warm-up compilation completed.")

        # revert to the original GPU and rank
        self.rank = self.detector.rank = orig_rank
        self.world_size = self.detector.world_size = orig_world_size
        self.recondition_every_nth_frame = orig_recondition_every_nth_frame
        self._warm_up_complete = True
        self.tracker.transformer.encoder.forward.set_logging(True)

    def _prepare_geometry_prompts(self, prompts: dict, num_frames: int) -> dict:
        """Validate normalized detector points/xywh boxes before resetting a session."""
        if not isinstance(prompts, dict):
            raise ValueError("geometry_prompts must map frame indices to prompts")
        prepared = {}
        for frame_idx, data in prompts.items():
            if type(frame_idx) is not int or not 0 <= frame_idx < num_frames:
                raise ValueError(f"invalid geometry frame index: {frame_idx!r}")
            if not isinstance(data, dict) or set(data) - {"points", "boxes"}:
                raise ValueError("geometry entries accept only points and boxes")
            kwargs = {}
            for key, size, embedding in (
                ("points", 2, "point_embeddings"),
                ("boxes", 4, "box_embeddings"),
            ):
                if key not in data:
                    continue
                values = torch.as_tensor(data[key], dtype=torch.float32)
                if values.ndim != 2 or values.shape[1] != size or not len(values):
                    raise ValueError(f"{key} must have nonempty shape (N, {size})")
                if not torch.isfinite(values).all() or not (
                    (values >= 0).all() and (values <= 1).all()
                ):
                    raise ValueError(f"{key} must be finite and normalized to [0, 1]")
                if key == "boxes":
                    if (
                        not (values[:, 2:] > 0).all()
                        or not (values[:, :2] + values[:, 2:] <= 1 + 1e-6).all()
                    ):
                        raise ValueError(
                            "boxes must have positive area inside the image"
                        )
                    values = box_xywh_to_cxcywh(values)
                kwargs[embedding] = values[:, None].to(self.device)
            if not kwargs:
                raise ValueError("each geometry entry needs points or boxes")
            # Prompt defaults all labels to positive; no visual-exemplar conversion.
            prepared[frame_idx] = Prompt(**kwargs)
        return prepared

    @torch.inference_mode()
    def add_prompt(
        self,
        inference_state,
        frame_idx,
        text_str=None,
        boxes_xywh=None,
        box_labels=None,
        geometry_prompts=None,
        detector_only=False,
    ):
        """! @brief 写入提示并只计算提示帧，作为后续时序传播的锚点。

        @param text_str 全视频共享的语义文本；``visual`` 表示只使用视觉框提示。
        @param boxes_xywh 归一化 ``xywh`` 框，可作为视觉提示或几何细化提示。
        @param geometry_prompts 可选逐帧正点/正框字典，文本可为空以仅使用几何提示；一次写入整段视频，随后传播不再重置 memory。
        @return ``(frame_idx, outputs)``，其中 ``outputs`` 是提示帧的即时结果。

        每次添加语义提示都会重置旧状态：文本语义定义的是一次新的开放词汇检索；
        之后的 ``propagate_in_video`` 才负责向其它帧扩展。
        """
        logger.debug("Running add_prompt on frame %d", frame_idx)

        num_frames = inference_state["num_frames"]
        assert (
            text_str is not None
            or boxes_xywh is not None
            or geometry_prompts is not None
        ), "at least one type of prompt (text, boxes, geometry) must be provided"
        assert (
            0 <= frame_idx < num_frames
        ), f"{frame_idx=} is out of range for a total of {num_frames} frames"

        prepared_geometry = None
        if not isinstance(detector_only, bool):
            raise ValueError("detector_only must be a boolean")
        if geometry_prompts is not None:
            if text_str is not None:
                if not isinstance(text_str, str) or text_str.strip() == "visual":
                    raise ValueError(
                        "geometry text must be a string other than 'visual'"
                    )
                text_str = text_str.strip() or None
            if boxes_xywh is not None or box_labels is not None:
                raise ValueError("put detector boxes inside geometry_prompts")
            prepared_geometry = self._prepare_geometry_prompts(
                geometry_prompts, num_frames
            )

        # SAM 3 的文本提示是全视频条件，替换它必须丢弃旧的检测和 mask memory。
        self.reset_state(inference_state)
        inference_state["detector_only"] = detector_only

        # 文本写到所有帧的 stage，但仅在当前帧立即执行检测。
        if text_str is not None and text_str != "visual":
            inference_state["text_prompt"] = text_str
            inference_state["input_batch"].find_text_batch[0] = text_str
            text_id = self.TEXT_ID_FOR_TEXT
        else:
            inference_state["text_prompt"] = None
            inference_state["input_batch"].find_text_batch[0] = "<text placeholder>"
            text_id = self.TEXT_ID_FOR_VISUAL
        for t in range(inference_state["num_frames"]):
            inference_state["input_batch"].find_inputs[t].text_ids[...] = text_id

        # 框坐标从 API 的 xywh 转为检测器使用的 cxcywh；两者都要求归一化到 [0, 1]。
        assert (boxes_xywh is not None) == (box_labels is not None)
        if boxes_xywh is not None:
            boxes_xywh = torch.as_tensor(boxes_xywh, dtype=torch.float32)
            box_labels = torch.as_tensor(box_labels, dtype=torch.long)
            # input boxes are expected to be [xmin, ymin, width, height] format
            # in normalized coordinates of range 0~1, similar to FA
            assert boxes_xywh.dim() == 2
            assert boxes_xywh.size(0) > 0 and boxes_xywh.size(-1) == 4
            assert box_labels.dim() == 1 and box_labels.size(0) == boxes_xywh.size(0)
            boxes_cxcywh = box_xywh_to_cxcywh(boxes_xywh)
            assert (boxes_xywh >= 0).all().item() and (boxes_xywh <= 1).all().item()
            assert (boxes_cxcywh >= 0).all().item() and (boxes_cxcywh <= 1).all().item()

            new_box_input = boxes_cxcywh, box_labels
            inference_state["per_frame_raw_box_input"][frame_idx] = new_box_input

            # handle the case of visual prompt (also added as an input box from the UI)
            boxes_cxcywh, box_labels, geometric_prompt = self._get_visual_prompt(
                inference_state, frame_idx, boxes_cxcywh, box_labels
            )

            inference_state["per_frame_geometric_prompt"][frame_idx] = geometric_prompt

        if prepared_geometry is not None:
            for t, geometry in prepared_geometry.items():
                inference_state["per_frame_geometric_prompt"][t] = geometry
            # Prefetch must use the geometry belonging to the frame being computed.
            empty = inference_state["constants"]["empty_geometric_prompt"]
            inference_state["feature_cache"]["per_frame_geometric_prompts"] = [
                geometry if geometry is not None else empty
                for geometry in inference_state["per_frame_geometric_prompt"]
            ]

        out = self._run_single_frame_inference(
            inference_state, frame_idx, reverse=False
        )
        if not detector_only:
            if self.rank == 0:
                self._cache_frame_outputs(
                    inference_state,
                    frame_idx,
                    out["obj_id_to_mask"],
                    obj_id_to_score=out["obj_id_to_score"],
                )
            inference_state["_clean_anchor_frame"] = frame_idx
        return frame_idx, self._postprocess_output(inference_state, out)

    @torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    def forward(self, input: BatchedDatapoint, is_inference: bool = False):
        """This method is only used for benchmark eval (not used in the demo)."""
        # set the model to single GPU for benchmark evaluation (to be compatible with trainer)
        orig_rank = self.rank
        orig_world_size = self.world_size
        # pyrefly: ignore [bad-argument-type]
        self.rank = self.detector.rank = 0
        # pyrefly: ignore [bad-argument-type]
        self.world_size = self.detector.world_size = 1

        # get data
        text_prompt_ids = input.find_metadatas[0].original_category_id
        text_prompt_list = input.find_text_batch

        # loop over txt prompts
        tracking_res = defaultdict(dict)  # frame_idx --> {obj_id: mask}
        scores_labels = defaultdict(tuple)  # obj_id --> (score, text_prompt_id)
        inference_state = self.init_state(resource_path=input.raw_images)
        for prompt_id, prompt in zip(text_prompt_ids, text_prompt_list):
            self.add_prompt(inference_state, frame_idx=0, text_str=prompt)
            start_obj_id = max(scores_labels.keys(), default=-1) + 1  # prev max + 1

            # propagate the prompts
            obj_ids_this_prompt = set()
            for frame_idx, out in self.propagate_in_video(
                inference_state,
                start_frame_idx=0,
                max_frame_num_to_track=inference_state["num_frames"],
                reverse=False,
            ):
                current_frame_res = tracking_res[frame_idx]
                for obj_id, mask in zip(out["out_obj_ids"], out["out_binary_masks"]):
                    mask_tensor = torch.tensor(mask[None], dtype=torch.bool)
                    current_frame_res[obj_id + start_obj_id] = mask_tensor
                obj_ids_this_prompt.update(current_frame_res.keys())

            obj_id_to_score = inference_state["tracker_metadata"]["obj_id_to_score"]
            for obj_id, score in obj_id_to_score.items():
                if obj_id + start_obj_id in obj_ids_this_prompt:
                    score_tensor = torch.tensor(score, dtype=torch.float32)
                    scores_labels[obj_id + start_obj_id] = (score_tensor, prompt_id)

            self.reset_state(inference_state)

        video_id = input.find_metadatas[0].original_image_id[0].cpu().item()
        preds = self.prep_for_evaluator(input.raw_images, tracking_res, scores_labels)

        # revert the model to the original GPU and rank
        # pyrefly: ignore [bad-argument-type]
        self.rank = self.detector.rank = orig_rank
        # pyrefly: ignore [bad-argument-type]
        self.world_size = self.detector.world_size = orig_world_size
        return {video_id: preds}

    def back_convert(self, targets):
        # Needed for retraining compatibility with trainer
        return targets


class Sam3VideoInferenceWithInstanceInteractivity(Sam3VideoInference):
    """! @brief 带对象级交互细化的 SAM 3 视频推理实现，也是默认构建的模型类型。

    在首次传播后，新增/细化/删除对象无需重新运行所有帧的开放词汇检测：本类根据
    动作历史选择仅传播受影响对象，或直接读取已有缓存。
    """

    def __init__(
        self,
        use_prev_mem_frame=False,
        use_stateless_refinement=False,
        refinement_detector_cond_frame_removal_window=16,
        **kwargs,
    ):
        """! @brief 配置交互细化时如何使用已有的 tracker memory。

        @param use_prev_mem_frame 添加细化提示时是否使用上一帧 memory。
        @param use_stateless_refinement 是否使用无状态细化策略。
        @param refinement_detector_cond_frame_removal_window 用户细化帧附近要移除的检测条件帧窗口。
        """
        super().__init__(**kwargs)
        self.use_prev_mem_frame = use_prev_mem_frame
        self.use_stateless_refinement = use_stateless_refinement
        self.refinement_detector_cond_frame_removal_window = (
            refinement_detector_cond_frame_removal_window
        )

    def _init_new_tracker_state(self, inference_state):
        """! @brief 以当前视频尺寸和检测器特征缓存创建一个新的对象 tracker 状态。"""
        return self.tracker.init_state(
            cached_features=inference_state["feature_cache"],
            video_height=inference_state["orig_height"],
            video_width=inference_state["orig_width"],
            num_frames=inference_state["num_frames"],
            offload_state_to_cpu=inference_state.get("offload_state_to_cpu", False),
        )

    @torch.inference_mode()
    def _propagate_in_video_frames(
        self,
        inference_state,
        start_frame_idx=None,
        max_frame_num_to_track=None,
        reverse=False,
    ):
        """! @brief 按动作历史选择全量传播、受影响对象局部传播或缓存读取。

        @param inference_state 当前视频状态。
        @param start_frame_idx 本次单向传播锚点。
        @param max_frame_num_to_track 最大传播范围。
        @param reverse 是否反向。
        @yield 每个内部处理帧对应的后处理输出列表。

        初次提示后必须全量运行检测+跟踪；后续仅交互细化部分对象时，复用已缓存的
        原始视频分割（VG）结果，只运行这些对象的 tracker，可显著减少开销。
        """
        # 所有 rank 解析同一历史，确保选择相同路径并保持集体通信一致。
        if inference_state.get("detector_only", False):
            yield from super()._propagate_in_video_frames(
                inference_state,
                start_frame_idx=start_frame_idx,
                max_frame_num_to_track=max_frame_num_to_track,
                reverse=reverse,
            )
            return

        start_frame_idx = self._resolve_start_frame_idx(
            inference_state, start_frame_idx, reverse
        )
        processing_order, _ = self._get_processing_order(
            inference_state, start_frame_idx, max_frame_num_to_track, reverse
        )
        propagation_type, obj_ids = self.parse_action_history_for_propagation(
            inference_state, start_frame_idx, max_frame_num_to_track, reverse
        )
        if propagation_type != "propagation_full":
            self._prepare_bidirectional_anchor(
                inference_state, start_frame_idx, reverse, run_full=False
            )
        if not processing_order:
            return
        self.add_action_history(
            inference_state,
            action_type=propagation_type,
            obj_ids=obj_ids,
            frame_idx=start_frame_idx,
            reverse=reverse,
        )

        # 全量路径回到父类，逐帧重新运行 detector、关联器和 tracker。
        if propagation_type == "propagation_full":
            logger.debug(f"Running full VG propagation (reverse={reverse}).")
            yield from super()._propagate_in_video_frames(
                inference_state,
                start_frame_idx=start_frame_idx,
                max_frame_num_to_track=max_frame_num_to_track,
                reverse=reverse,
            )
            return

        # 局部路径只更新交互对象；fetch 路径完全不跑网络，只把缓存重新后处理后返回。
        assert propagation_type in ["propagation_partial", "propagation_fetch"]
        logger.debug(
            f"Running Tracker propagation for objects {obj_ids} and merging it with existing VG predictions (reverse={reverse})."
            if propagation_type == "propagation_partial"
            else f"Fetching existing VG predictions without running any propagation (reverse={reverse})."
        )
        tracker_metadata = inference_state["tracker_metadata"]

        # 请求帧已经全部覆盖时可直接读取缓存。
        if propagation_type == "propagation_fetch":
            for frame_idx in _frame_progress(
                processing_order,
                inference_state["num_frames"],
                reverse,
                disable=not getattr(self, "progress", True),
            ):
                if self.rank == 0:
                    obj_id_to_mask, obj_id_to_score = self._build_tracker_output(
                        inference_state, frame_idx
                    )
                    suppressed_obj_ids = tracker_metadata["rank0_metadata"][
                        "suppressed_obj_ids"
                    ][frame_idx]
                    obj_id_to_tracker_score = tracker_metadata[
                        "obj_id_to_tracker_score_frame_wise"
                    ][frame_idx]

                    out = {
                        "obj_id_to_mask": obj_id_to_mask,
                        "obj_id_to_score": obj_id_to_score,
                        "obj_id_to_tracker_score": obj_id_to_tracker_score,
                    }
                    yield [
                        (
                            frame_idx,
                            self._postprocess_output(
                                inference_state,
                                out,
                                suppressed_obj_ids=suppressed_obj_ids,
                            ),
                        )
                    ]
                else:
                    yield [(frame_idx, None)]

            return

        # get Tracker inference states containing selected obj_ids
        if propagation_type == "propagation_partial":
            # can be empty for GPUs where objects are not in their inference states
            tracker_states_local = self._get_tracker_inference_states_by_obj_ids(
                inference_state, obj_ids
            )
            for tracker_state in tracker_states_local:
                self.tracker.propagate_in_video_preflight(
                    tracker_state, run_mem_encoder=True
                )

        for frame_idx in _frame_progress(
            processing_order,
            inference_state["num_frames"],
            reverse,
            disable=not getattr(self, "progress", True),
        ):
            # 局部路径先确保本帧视觉特征可用，再仅推进被细化对象的 tracker state。
            if propagation_type == "propagation_partial":
                self._prepare_backbone_feats(inference_state, frame_idx, reverse)
                obj_ids_local, low_res_masks_local, tracker_scores_local = (
                    self._propogate_tracker_one_frame_local_gpu(
                        tracker_states_local,
                        frame_idx=frame_idx,
                        reverse=reverse,
                        run_mem_encoder=True,
                    )
                )

                # 对象可能分布在不同 rank，先广播低分辨率结果再由 rank 0 合并输出。
                # handle multiple objects that can be located on different GPUs
                refined_obj_data = {}  # obj_id -> (score, mask_video_res)

                # Collect data for objects on this GPU
                local_obj_data = {}
                for obj_id in obj_ids:
                    obj_rank = self._get_gpu_id_by_obj_id(inference_state, obj_id)
                    if self.rank == obj_rank and obj_id in obj_ids_local:
                        refined_obj_idx = obj_ids_local.index(obj_id)
                        refined_mask_low_res = low_res_masks_local[
                            refined_obj_idx
                        ]  # (H_low_res, W_low_res)
                        refined_score = tracker_scores_local[refined_obj_idx]

                        # Keep low resolution for broadcasting to reduce communication cost
                        local_obj_data[obj_id] = (refined_score, refined_mask_low_res)

                # Broadcast data from each GPU that has refined objects
                if self.world_size > 1:
                    for obj_id in obj_ids:
                        obj_rank = self._get_gpu_id_by_obj_id(inference_state, obj_id)
                        if self.rank == obj_rank:
                            # This GPU has the object, broadcast its data
                            data_to_broadcast = local_obj_data.get(obj_id, None)
                            data_list = [
                                (data_to_broadcast[0].cpu(), data_to_broadcast[1].cpu())
                            ]
                            self.broadcast_python_obj_cpu(data_list, src=obj_rank)
                            if data_to_broadcast is not None:
                                refined_obj_data[obj_id] = data_to_broadcast
                        elif self.rank != obj_rank:
                            # This GPU doesn't have the object, receive data
                            data_list = [None]
                            self.broadcast_python_obj_cpu(data_list, src=obj_rank)
                            refined_obj_data[obj_id] = (
                                data_list[0][0].to(self.device),
                                data_list[0][1].to(self.device),
                            )
                else:
                    # Single GPU case
                    refined_obj_data = local_obj_data

                # Update Tracker scores for all refined objects
                for obj_id, (refined_score, _) in refined_obj_data.items():
                    tracker_metadata["obj_id_to_tracker_score_frame_wise"][
                        frame_idx
                    ].update({obj_id: refined_score.item()})

                if self.rank == 0:
                    # get predictions from Tracker inference states, it includes the original
                    # VG predictions and the refined predictions from interactivity.

                    # Prepare refined masks dictionary - upscale to video resolution after broadcast
                    refined_obj_id_to_mask = {}
                    for obj_id, (_, refined_mask_low_res) in refined_obj_data.items():
                        refined_mask_video_res = (
                            self._convert_low_res_mask_to_video_res(
                                refined_mask_low_res, inference_state
                            )
                        )  # (1, H_video, W_video) bool
                        refined_obj_id_to_mask[obj_id] = refined_mask_video_res

                    obj_id_to_mask, obj_id_to_score = self._build_tracker_output(
                        inference_state, frame_idx, refined_obj_id_to_mask
                    )
                    out = {
                        "obj_id_to_mask": obj_id_to_mask,
                        "obj_id_to_score": obj_id_to_score,
                        "obj_id_to_tracker_score": tracker_metadata[
                            "obj_id_to_tracker_score_frame_wise"
                        ][frame_idx],
                    }
                    suppressed_obj_ids = tracker_metadata["rank0_metadata"][
                        "suppressed_obj_ids"
                    ][frame_idx]
                    self._cache_frame_outputs(
                        inference_state,
                        frame_idx,
                        obj_id_to_mask,
                        suppressed_obj_ids=suppressed_obj_ids,
                        obj_id_to_score=obj_id_to_score,
                    )
                    output = self._postprocess_output(
                        inference_state, out, suppressed_obj_ids=suppressed_obj_ids
                    )
                else:
                    output = None
                partial_frames = inference_state.setdefault(
                    "_propagated_partial_frames", set()
                )
                partial_frames.add(frame_idx)
                if len(partial_frames) == inference_state["num_frames"]:
                    inference_state.pop("_pending_partial_obj_ids", None)
                yield [(frame_idx, output)]

    def add_action_history(
        self, inference_state, action_type, frame_idx=None, obj_ids=None, reverse=None
    ):
        """! @brief 记录对象操作或传播操作，供下一次传播选择最小计算路径。

        @param action_type ``add``、``remove``、``refine`` 或三种 ``propagation_*``。
        @param frame_idx 操作/传播锚点帧。
        @param obj_ids 被影响的对象 ID。
        """
        instance_actions = ["add", "remove", "refine"]
        propagation_actions = [
            "propagation_full",
            "propagation_partial",
            "propagation_fetch",
        ]
        assert (
            action_type in instance_actions + propagation_actions
        ), f"Invalid action type: {action_type}, must be one of {instance_actions + propagation_actions}"
        action = {
            "type": action_type,
            "frame_idx": frame_idx,
            "obj_ids": obj_ids,
        }
        if reverse is not None:
            action["reverse"] = reverse
        inference_state["action_history"].append(action)
        if action_type in ("add", "refine"):
            inference_state.pop("_propagated_partial_frames", None)
            pending = inference_state.setdefault("_pending_partial_obj_ids", set())
            pending.update(obj_ids)
        elif action_type == "remove":
            pending = inference_state.get("_pending_partial_obj_ids")
            if pending is not None:
                pending.difference_update(obj_ids)

    def _has_object_been_refined(self, inference_state, obj_id):
        action_history = inference_state["action_history"]
        for action in action_history:
            if action["type"] in ["add", "refine"] and action.get("obj_ids"):
                if obj_id in action["obj_ids"]:
                    return True
        return False

    def parse_action_history_for_propagation(
        self,
        inference_state,
        start_frame_idx=None,
        max_frame_num_to_track=None,
        reverse=None,
    ):
        """! @brief 将最近动作归约为下一次传播所需的最小工作集。

        @return ``(propagation_type, obj_ids)``：全量 VG、对象级局部 tracker 或缓存读取。

        只有本次请求的帧都已产出，才能使用缓存。
        """
        if not inference_state.get("cache_frame_outputs", True):
            return "propagation_full", None
        action_history = inference_state["action_history"]
        pending = inference_state.get("_pending_partial_obj_ids")
        if pending is None:
            # Older states and checkpoint replay can have only the action history.
            pending = set()
            for action in reversed(action_history):
                if "propagation" in action["type"]:
                    break
                if action["type"] in ("add", "refine"):
                    pending.update(action["obj_ids"])
        if reverse is not None:
            order, _ = self._get_processing_order(
                inference_state, start_frame_idx, max_frame_num_to_track, reverse
            )
            requested_frames = set(order)
            partial_frames = inference_state.get("_propagated_partial_frames", set())
            if not requested_frames:
                return "propagation_fetch", None
            if pending:
                if requested_frames <= partial_frames:
                    return "propagation_fetch", None
                return "propagation_partial", sorted(pending)
            full_frames = inference_state.get("_propagated_full_frames", set())
            if requested_frames <= full_frames or requested_frames <= partial_frames:
                return "propagation_fetch", None
            return "propagation_full", None

        # Callers without a requested range retain the legacy history interface.
        if not action_history:
            return "propagation_full", None
        last = action_history[-1]
        if last["type"] == "propagation_fetch":
            return "propagation_fetch", None
        propagation_modes = ("propagation_partial", "propagation_full")
        if last["type"] in propagation_modes:
            previous = action_history[-2] if len(action_history) > 1 else {}
            direction = last.get("reverse")
            end = inference_state["num_frames"] - 1
            endpoints = (0, end) if direction is None else (end if direction else 0,)
            opposite_ran = previous.get("type") in propagation_modes and (
                direction is None or previous.get("reverse") != direction
            )
            if opposite_ran or last["frame_idx"] in endpoints:
                return "propagation_fetch", None
            return last["type"], last["obj_ids"]
        if pending:
            return "propagation_partial", sorted(pending)
        return "propagation_fetch", None

    def remove_object(self, inference_state, obj_id, is_user_action=False):
        """! @brief 删除对象的 tracker state、全局元数据和缓存输出。

        @param obj_id 要删除的持久对象 ID。
        @param is_user_action 是否将删除记录进交互动作历史。
        """
        tracker_metadata = inference_state["tracker_metadata"]
        obj_rank = self._get_gpu_id_by_obj_id(inference_state, obj_id)
        obj_id_to_score = tracker_metadata.get("obj_id_to_score", {})
        assert (
            obj_rank is not None or obj_id in obj_id_to_score
        ), f"Object {obj_id} not found in any GPU."

        tracker_states_local = inference_state["tracker_inference_states"]
        if self.rank == obj_rank:
            self._tracker_remove_object(tracker_states_local, obj_id)

        if is_user_action:
            inference_state.pop("_clean_anchor_frame", None)
            inference_state.pop("_bidirectional_anchor", None)
            self.add_action_history(
                inference_state, action_type="remove", obj_ids=[obj_id]
            )

        # update metadata
        if obj_rank is not None:
            obj_ids = tracker_metadata["obj_ids_per_gpu"][obj_rank]
            obj_ids = obj_ids[obj_ids != obj_id]
            tracker_metadata["obj_ids_per_gpu"][obj_rank] = obj_ids
            tracker_metadata["num_obj_per_gpu"][obj_rank] = len(obj_ids)
            tracker_metadata["obj_ids_all_gpu"] = np.concatenate(
                tracker_metadata["obj_ids_per_gpu"]
            )
        obj_id_to_score.pop(obj_id, None)
        # tracker_metadata["max_obj_id"] # we do not reuse the object id, so we do not update it here

        # Clean up cached frame outputs to remove references to the deleted object
        if self.rank == 0:
            for key in ("cached_frame_outputs", "cached_frame_scores"):
                for frame_cache in inference_state.get(key, {}).values():
                    frame_cache.pop(obj_id, None)

    def _get_gpu_id_by_obj_id(self, inference_state, obj_id):
        """! @brief 查找持有指定对象 tracker 状态的 rank。

        @return GPU rank；对象不存在时为 ``None``。
        """
        obj_ids_per_gpu = inference_state["tracker_metadata"]["obj_ids_per_gpu"]
        for rank, obj_ids in enumerate(obj_ids_per_gpu):
            if obj_id in obj_ids:
                return rank
        return None  # object not found in any GPU

    def _get_tracker_inference_states_by_obj_ids(self, inference_state, obj_ids):
        """! @brief 取得包含任一目标对象的本地 tracker 状态 bucket。

        @return 可能为空的 tracker state 列表；一个对象组不会复制到其他 rank。
        """
        states = [
            state
            for state in inference_state["tracker_inference_states"]
            if set(obj_ids) & set(state["obj_ids"])
        ]
        return states

    def _prepare_backbone_feats(self, inference_state, frame_idx, reverse):
        """! @brief 为局部 tracker 传播准备当前帧的 detector/tracker 共享视觉特征。

        局部细化无需采纳新的检测结果，但仍调用 detector 前向以填充当前帧的
        ``feature_cache``，供 tracker 的 memory attention 使用。
        """
        input_batch = inference_state["input_batch"]
        feature_cache = inference_state["feature_cache"]
        num_frames = inference_state["num_frames"]
        geometric_prompt = (
            inference_state["constants"]["empty_geometric_prompt"]
            if inference_state["per_frame_geometric_prompt"][frame_idx] is None
            else inference_state["per_frame_geometric_prompt"][frame_idx]
        )
        _ = self.run_backbone_and_detection(
            frame_idx=frame_idx,
            num_frames=num_frames,
            input_batch=input_batch,
            geometric_prompt=geometric_prompt,
            feature_cache=feature_cache,
            reverse=reverse,
            allow_new_detections=True,
        )

    @torch.inference_mode()
    def add_prompt(
        self,
        inference_state,
        frame_idx,
        text_str=None,
        boxes_xywh=None,
        box_labels=None,
        points=None,
        point_labels=None,
        obj_id=None,
        rel_coordinates=True,
        geometry_prompts=None,
        detector_only=False,
    ):
        """! @brief 分派语义/框提示或对象级点提示。

        @param points 非空时，必须携带 ``obj_id``，走 tracker 的实例细化路径。
        @param text_str,boxes_xywh 点为空时，走父类的 SAM 3 全视频语义/视觉提示路径。
        @return 提示帧的后处理实例输出。

        这一区分很关键：文本和框能触发开放词汇检测并可能发现新对象；点提示只修正
        一个明确对象，后续可进行局部 tracker 传播。
        """
        if points is not None:
            if detector_only or inference_state.get("detector_only", False):
                raise ValueError(
                    "tracker point refinement is unavailable in detector-only mode"
                )
            if geometry_prompts is not None:
                raise ValueError(
                    "tracker points cannot be mixed with detector geometry"
                )
            # 点属于给定对象的条件信息，不能与会重置全局语义状态的文本/框混用。
            assert (
                text_str is None and boxes_xywh is None
            ), "When points are provided, text_str and boxes_xywh must be None."
            assert (
                obj_id is not None
            ), "When points are provided, obj_id must be provided."
            return self.add_tracker_new_points(
                inference_state,
                frame_idx,
                obj_id=obj_id,
                points=points,
                labels=point_labels,
                rel_coordinates=rel_coordinates,
                use_prev_mem_frame=self.use_prev_mem_frame,
            )
        else:
            # 文本/框提示仍复用父类的“重置后检测提示帧”语义。
            return super().add_prompt(
                inference_state,
                frame_idx,
                text_str=text_str,
                boxes_xywh=boxes_xywh,
                box_labels=box_labels,
                geometry_prompts=geometry_prompts,
                detector_only=detector_only,
            )

    @torch.inference_mode()
    def add_tracker_new_points(
        self,
        inference_state,
        frame_idx,
        obj_id,
        points,
        labels,
        rel_coordinates=True,
        use_prev_mem_frame=False,
    ):
        """! @brief 以点提示新增对象或细化现有对象，并返回提示帧的完整实例结果。

        @param obj_id 已有 ID 表示细化；未出现的 ID 表示创建新 tracklet。
        @param points,labels 该对象的正负点提示。
        @param use_prev_mem_frame 是否让点提示注意力读取上一帧 memory。
        @return ``(frame_idx, outputs)``；rank 0 返回全部可见对象。

        新对象会选择负载最小的 GPU 并以点提示初始化 tracker 状态；已有对象只修改
        所在 rank 的状态，低分辨率结果再广播给其他 rank 以保持输出一致。
        """
        assert obj_id is not None, "obj_id must be provided to add new points"
        inference_state.pop("_clean_anchor_frame", None)
        inference_state.pop("_bidirectional_anchor", None)
        tracker_metadata = inference_state["tracker_metadata"]
        if tracker_metadata == {}:
            # initialize masklet metadata if it's uninitialized (empty dict)
            tracker_metadata.update(self._initialize_metadata())

        obj_rank = self._get_gpu_id_by_obj_id(inference_state, obj_id)

        # 点交互也需要当前帧视觉特征；复用 detector 的缓存而不是单独跑 tracker backbone。
        self._prepare_backbone_feats(inference_state, frame_idx, reverse=False)

        object_has_been_refined = self._has_object_been_refined(inference_state, obj_id)
        if (
            obj_rank is not None
            and self.use_stateless_refinement
            and not object_has_been_refined
        ):
            # The first time we start refinement on the object, we remove it.
            logger.debug(
                f"[rank={self.rank}] Removing object {obj_id} before refinement."
            )
            self.remove_object(inference_state, obj_id, is_user_action=False)
            obj_rank = None

        if obj_rank is None:
            # 新对象按当前对象数做负载均衡；达到上限时返回空结果而不破坏已有跟踪。
            num_prev_obj = np.sum(tracker_metadata["num_obj_per_gpu"])
            if num_prev_obj >= self.max_num_objects:
                logger.warning(
                    f"add_tracker_new_points: cannot add a new object as we are already tracking {num_prev_obj=} "
                    f"masklets (under {self.max_num_objects=})"
                )
                obj_ids = []
                H_low_res = W_low_res = self.tracker.low_res_mask_size
                H_video_res = inference_state["orig_height"]
                W_video_res = inference_state["orig_width"]
                low_res_masks = torch.zeros(0, 1, H_low_res, W_low_res)
                video_res_masks = torch.zeros(0, 1, H_video_res, W_video_res)
                return frame_idx, obj_ids, low_res_masks, video_res_masks

            new_det_gpu_ids = self._assign_new_det_to_gpus(
                new_det_num=1,
                prev_workload_per_gpu=tracker_metadata["num_obj_per_gpu"],
            )
            obj_rank = new_det_gpu_ids[0]

            # get tracker inference state for the new object
            if self.rank == obj_rank:
                # for batched inference, we create a new inference state
                tracker_state = self._init_new_tracker_state(inference_state)
                inference_state["tracker_inference_states"].append(tracker_state)

            # update metadata
            tracker_metadata["obj_ids_per_gpu"][obj_rank] = np.concatenate(
                [
                    tracker_metadata["obj_ids_per_gpu"][obj_rank],
                    np.array([obj_id], dtype=np.int64),
                ]
            )
            tracker_metadata["num_obj_per_gpu"][obj_rank] = len(
                tracker_metadata["obj_ids_per_gpu"][obj_rank]
            )
            tracker_metadata["obj_ids_all_gpu"] = np.concatenate(
                tracker_metadata["obj_ids_per_gpu"]
            )
            tracker_metadata["max_obj_id"] = max(tracker_metadata["max_obj_id"], obj_id)

            logger.debug(
                f"[rank={self.rank}] Adding new object with id {obj_id} at frame {frame_idx}."
            )
            self.add_action_history(
                inference_state, "add", frame_idx=frame_idx, obj_ids=[obj_id]
            )
        else:
            # 细化只接触保存该对象的一个 tracker state，不重算无关对象。
            if self.rank == obj_rank:
                tracker_states = self._get_tracker_inference_states_by_obj_ids(
                    inference_state, [obj_id]
                )
                assert (
                    len(tracker_states) == 1
                ), f"[rank={self.rank}] Multiple Tracker inference states found for the same object id."
                tracker_state = tracker_states[0]

            # log
            logger.debug(
                f"[rank={self.rank}] Refining existing object with id {obj_id} at frame {frame_idx}."
            )
            self.add_action_history(
                inference_state, "refine", frame_idx=frame_idx, obj_ids=[obj_id]
            )

        # assign higher score to added/refined object
        tracker_metadata["obj_id_to_score"][obj_id] = 1.0
        tracker_metadata["obj_id_to_tracker_score_frame_wise"][frame_idx][obj_id] = 1.0

        if self.rank == 0:
            rank0_metadata = tracker_metadata.get("rank0_metadata", {})

            if "removed_obj_ids" in rank0_metadata:
                rank0_metadata["removed_obj_ids"].discard(obj_id)

            if "suppressed_obj_ids" in rank0_metadata:
                for frame_id in rank0_metadata["suppressed_obj_ids"]:
                    rank0_metadata["suppressed_obj_ids"][frame_id].discard(obj_id)

            if "masklet_confirmation" in rank0_metadata:
                obj_ids_all_gpu = tracker_metadata["obj_ids_all_gpu"]
                obj_indices = np.where(obj_ids_all_gpu == obj_id)[0]
                if len(obj_indices) > 0:
                    obj_idx = obj_indices[0]
                    if obj_idx < len(rank0_metadata["masklet_confirmation"]["status"]):
                        rank0_metadata["masklet_confirmation"]["status"][obj_idx] = 1
                        rank0_metadata["masklet_confirmation"]["consecutive_det_num"][
                            obj_idx
                        ] = self.masklet_confirmation_consecutive_det_thresh

        if self.rank == obj_rank:
            frame_idx, obj_ids, low_res_masks, video_res_masks = (
                self.tracker.add_new_points(
                    inference_state=tracker_state,
                    frame_idx=frame_idx,
                    obj_id=obj_id,
                    points=points,
                    labels=labels,
                    clear_old_points=True,
                    rel_coordinates=rel_coordinates,
                    use_prev_mem_frame=use_prev_mem_frame,
                )
            )

            if video_res_masks is not None and len(video_res_masks) > 0:
                video_res_masks = fill_holes_in_mask_scores(
                    video_res_masks,  # shape (N, 1, H_video, W_video)
                    max_area=self.fill_hole_area,
                    fill_holes=True,
                    remove_sprinkles=True,
                )

            # Since the mem encoder has already run for the current input points?
            self.tracker.propagate_in_video_preflight(
                tracker_state, run_mem_encoder=True
            )
            # Clear detector conditioning frames when user clicks are received to allow
            # model updating masks on these frames. It is a noop if user is refining on the
            # detector conditioning frames or adding new objects.
            self.clear_detector_added_cond_frame_in_tracker(
                tracker_state, obj_id, frame_idx
            )

        # 将变化对象与缓存的未变化对象合并，得到与全量输出相同的客户端视图。
        # Use optimized caching approach to avoid reprocessing unmodified objects
        if self.rank == obj_rank and len(obj_ids) > 0:
            new_mask_data = (video_res_masks[obj_ids.index(obj_id)] > 0.0).to(
                torch.bool
            )
        else:
            new_mask_data = None
        # Broadcast the new mask data across all ranks for consistency
        if self.world_size > 1:
            data_list = [new_mask_data.cpu() if new_mask_data is not None else None]
            self.broadcast_python_obj_cpu(data_list, src=obj_rank)
            new_mask_data = data_list[0].to(self.device)

        if self.rank == 0:
            obj_id_to_mask, obj_id_to_score = self._build_tracker_output(
                inference_state,
                frame_idx,
                {obj_id: new_mask_data} if new_mask_data is not None else None,
            )
            # post processing - remove suppressed obj_ids
            if new_mask_data is not None:
                obj_id_to_score[obj_id] = tracker_metadata["obj_id_to_score"][obj_id]
            suppressed_obj_ids = tracker_metadata["rank0_metadata"][
                "suppressed_obj_ids"
            ][frame_idx]
            obj_id_to_tracker_score = tracker_metadata[
                "obj_id_to_tracker_score_frame_wise"
            ][frame_idx]

            out = {
                "obj_id_to_mask": obj_id_to_mask,
                "obj_id_to_score": obj_id_to_score,
                "obj_id_to_tracker_score": obj_id_to_tracker_score,
            }
            self._cache_frame_outputs(
                inference_state,
                frame_idx,
                obj_id_to_mask,
                suppressed_obj_ids=suppressed_obj_ids,
                obj_id_to_score=obj_id_to_score,
            )
            return frame_idx, self._postprocess_output(
                inference_state, out, suppressed_obj_ids=suppressed_obj_ids
            )
        else:
            return frame_idx, None  # no output on other GPUs

    def _gather_obj_id_to_mask_across_gpus(self, inference_state, obj_id_to_mask_local):
        """! @brief 收集各 rank 的对象掩码映射，供 rank 0 组合完整帧输出。

        @param obj_id_to_mask_local 当前 rank 的对象掩码。
        @return 所有 rank 按对象 ID 合并后的掩码映射。
        """
        tracker_metadata = inference_state["tracker_metadata"]

        # concatenate the output masklets from all local inference states
        H_mask = W_mask = self.tracker.low_res_mask_size
        obj_ids_local = tracker_metadata["obj_ids_per_gpu"][self.rank]
        low_res_masks_local = []
        for obj_id in obj_ids_local:
            if obj_id in obj_id_to_mask_local:
                low_res_masks_local.append(obj_id_to_mask_local[obj_id])
            else:
                low_res_masks_local.append(
                    torch.full((H_mask, W_mask), -1024.0, device=self.device)
                )
        if len(low_res_masks_local) > 0:
            low_res_masks_local = torch.stack(low_res_masks_local, dim=0)  # (N, H, W)
            assert low_res_masks_local.shape[1:] == (H_mask, W_mask)
        else:
            low_res_masks_local = torch.zeros(0, H_mask, W_mask, device=self.device)

        # all-gather `low_res_masks_local` into `low_res_masks_global`
        # - low_res_masks_global: Tensor -- (num_global_obj, H_mask, W_mask)
        if self.world_size > 1:
            low_res_masks_local = low_res_masks_local.float().contiguous()
            low_res_masks_peers = [
                low_res_masks_local.new_empty(num_obj, H_mask, W_mask)
                for num_obj in tracker_metadata["num_obj_per_gpu"]
            ]
            dist.all_gather(low_res_masks_peers, low_res_masks_local)
            low_res_masks_global = torch.cat(low_res_masks_peers, dim=0)
        else:
            low_res_masks_global = low_res_masks_local
        return low_res_masks_global

    def _convert_low_res_mask_to_video_res(self, low_res_mask, inference_state):
        """
        Convert a low-res mask to video resolution, matching the format expected by _build_tracker_output.

        Args:
            low_res_mask: Tensor of shape (H_low_res, W_low_res)
            inference_state: Contains video dimensions

        Returns:
            video_res_mask: Tensor of shape (1, H_video, W_video) bool
        """
        if low_res_mask is None:
            return None

        # Convert to 3D for interpolation: (H_low_res, W_low_res) -> (1, H_low_res, W_low_res)
        low_res_mask_3d = low_res_mask.unsqueeze(0).unsqueeze(0)

        # Get video dimensions
        H_video = inference_state["orig_height"]
        W_video = inference_state["orig_width"]

        video_res_mask = F.interpolate(
            low_res_mask_3d.float(),
            size=(H_video, W_video),
            mode="bilinear",
            align_corners=False,
        )  # (1, H_video, W_video)

        # Convert to boolean - already in the right shape!
        return (video_res_mask.squeeze(0) > 0.0).to(torch.bool)

    def clear_detector_added_cond_frame_in_tracker(
        self, tracker_state, obj_id, refined_frame_idx
    ):
        """Clear detector added conditioning frame if it is within a predefined window
        of the refined frame. This allow model to update masks on these frames."""
        obj_idx = self.tracker._obj_id_to_idx(tracker_state, obj_id)

        mask_only_cond_frame_indices = []
        window = self.refinement_detector_cond_frame_removal_window
        for frame_idx in tracker_state["mask_inputs_per_obj"][obj_idx]:
            if frame_idx not in tracker_state["point_inputs_per_obj"][obj_idx]:
                # clear conditioning frames within a window of the refined frame
                if abs(frame_idx - refined_frame_idx) <= window:
                    mask_only_cond_frame_indices.append(frame_idx)

        # clear
        if len(mask_only_cond_frame_indices) > 0:
            for frame_idx in mask_only_cond_frame_indices:
                # obj_ids_on_this_frame is essentially all obj_ids in the state
                # since they are bucket batched
                obj_ids_on_this_frame = tracker_state["obj_id_to_idx"].keys()
                for obj_id2 in obj_ids_on_this_frame:
                    self.tracker.clear_all_points_in_frame(
                        tracker_state, frame_idx, obj_id2, need_output=False
                    )
            logger.debug(
                f"Cleared detector mask only conditioning frames ({mask_only_cond_frame_indices}) in Tracker."
            )
        return


def is_image_type(resource_path: str) -> bool:
    if isinstance(resource_path, list):
        return len(resource_path) == 1
    return str(resource_path).lower().endswith(tuple(IMAGE_EXTS))
