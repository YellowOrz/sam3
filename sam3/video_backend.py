"""Segmentation backend v1: headless video prediction and existing-mask editing.

The request/stream API is shared with Sam3VideoPredictor. No desktop UI,
checkpoint interception, global progress patches, or business identities.
"""

from contextlib import contextmanager, nullcontext
import math
import tempfile
import time
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from sam3.video_io import normalize_output_arrays

API_VERSION = 1
MODEL = "sam3"
CAPABILITIES = frozenset(
    {
        "text",
        "text_batch",
        "geometry",
        "points",
        "mask_tracking",
        "chunking",
        "propagation_start",
        "optional_preview",
        "phase_timings",
        "automatic_video_reuse",
    }
)


@contextmanager
def _phase(callback, stage):
    started = time.monotonic()
    complete = False
    try:
        yield
        complete = True
    finally:
        callback(stage, started, time.monotonic(), complete)


def create_predictor(
    *,
    checkpoint_path,
    device="cuda:0",
    compile=False,
    async_loading_frames=True,
    progress=False,
    clip_overseg=False,
):
    import torch
    from sam3 import build_sam3_predictor

    device = torch.device(device)
    if (
        device.type != "cuda"
        or not torch.cuda.is_available()
        or device.index is not None
        and device.index >= torch.cuda.device_count()
    ):
        raise ValueError(f"CUDA device unavailable: {device}; no fallback")
    torch.cuda.set_device(device)
    return build_sam3_predictor(
        version="sam3",
        checkpoint_path=checkpoint_path,
        compile=compile,
        async_loading_frames=async_loading_frames,
        progress=progress,
        clip_overseg=clip_overseg,
    )


def create_mask_editor(predictor, state, *, frame_path):
    from sam3.mask_editor import LoadedMaskPredictor

    return LoadedMaskPredictor(state, lambda: predictor, frame_path=frame_path)


@contextmanager
def _clip_session(
    predictor, frames, phase, *, offload_video_to_cpu=True, cancel_frame_loading=False
):
    sid = None
    try:
        with _phase(phase, "sam3"):
            sid = predictor.handle_request(
                {
                    "type": "start_session",
                    "resource_path": str(frames),
                    "offload_video_to_cpu": offload_video_to_cpu,
                    "offload_state_to_cpu": False,
                }
            )["session_id"]
        yield sid
    finally:
        if sid is not None:
            with _phase(phase, "cleanup"):
                request = {"type": "close_session", "session_id": sid}
                if cancel_frame_loading:
                    request["cancel_frame_loading"] = True
                predictor.handle_request(request)


def _segment_clip(
    predictor, video, info, frames, output, prompt, offset, geometry, progress,
    *, start_frame_index=0, render_preview=True, phase=lambda *_: None,
):
    _segment_group(
        predictor, video, info, frames, [(prompt, output, geometry)], offset, progress,
        start_frame_index=start_frame_index, render_preview=render_preview, phase=phase,
    )


def _segment_group(
    predictor, video, info, frames, prompts, offset, progress,
    *, start_frame_index, render_preview, phase, session_id=None,
    prompt_done=lambda *_: None,
):
    from sam3.video_outputs import normalize_frame_outputs, write_interactive_outputs

    if (
        type(start_frame_index) is not int
        or not 0 <= start_frame_index < info.frame_count
    ):
        raise ValueError("invalid propagation start frame")
    batch = len(prompts) > 1
    started = time.monotonic()
    states = [
        SimpleNamespace(
            cache={},
            probability_cache={},
            tracking_probability_cache={},
            frame_count=info.frame_count,
            video_info=info,
            video_path=video,
            frame_dir=frames,
            output_dir=output,
            frame_offset=offset,
            prompt=prompt,
            version="sam3",
            clip_overseg=False,
            confirmed_points=[],
            events=[],
            initial_propagation_mode="both" if start_frame_index else "forward",
            propagation={
                "start_frame_index": start_frame_index,
                "direction": "both" if start_frame_index else "forward",
            },
        )
        for prompt, output, _ in prompts
    ]

    def cache(frame, outputs):
        if type(frame) is not int or not 0 <= frame < info.frame_count:
            raise ValueError("backend returned an invalid frame index")
        for state, output in zip(states, outputs if batch else [outputs], strict=True):
            masks, detection, tracking = normalize_frame_outputs(output)
            if any(mask.shape != (info.height, info.width) for mask in masks.values()):
                raise ValueError("backend masks must use original image coordinates")
            state.cache[frame] = masks
            state.probability_cache[frame] = detection
            state.tracking_probability_cache[frame] = tracking
        progress(len(states) * len(states[0].cache))

    session = (
        _clip_session(predictor, frames, phase)
        if session_id is None
        else nullcontext(session_id)
    )
    with session as sid:
        with _phase(phase, "sam3"):
            request = {"session_id": sid, "frame_index": start_frame_index}
            if batch:
                request.update(
                    type="add_text_prompts",
                    texts=[prompt for prompt, _, _ in prompts],
                    geometry_prompts=[geometry for _, _, geometry in prompts],
                )
            else:
                prompt, _, geometry = prompts[0]
                kind = "add_geometry_prompts" if geometry else "add_prompt"
                request.update(type=kind, text=prompt)
                if geometry:
                    request["geometry_prompts"] = geometry
            initial = predictor.handle_request(request)
            cache(start_frame_index, initial["outputs"])
            directions = ["forward"] if start_frame_index < info.frame_count - 1 else []
            if start_frame_index > 0:
                directions.append("backward")
            initial_anchors = []
            if len(directions) == 2:
                initial_anchors = [
                    (
                        state.cache[start_frame_index],
                        state.probability_cache[start_frame_index],
                        state.tracking_probability_cache[start_frame_index],
                    )
                    for state in states
                ]
            kind = "propagate_in_video_batch" if batch else "propagate_in_video"
            for direction in directions:
                for result in predictor.handle_stream_request(
                    {
                        "type": kind,
                        "session_id": sid,
                        "start_frame_index": start_frame_index,
                        "max_frame_num_to_track": info.frame_count - 1,
                        "propagation_direction": direction,
                    }
                ):
                    cache(result["frame_index"], result["outputs"])
            if any(len(state.cache) != info.frame_count for state in states):
                raise ValueError("backend returned an incomplete video")
            for state, (initial_masks, initial_detection, initial_tracking) in zip(
                states, initial_anchors
            ):
                masks = state.cache[start_frame_index]
                neighbor = state.cache.get(start_frame_index - 1, {})
                occupied = np.zeros((info.height, info.width), dtype=bool)
                for mask in masks.values():
                    occupied |= mask
                for obj_id, mask in initial_masks.items():
                    if obj_id in masks and masks[obj_id].any():
                        continue
                    if obj_id not in neighbor or not neighbor[obj_id].any():
                        continue
                    restored = mask & ~occupied
                    if not restored.any():
                        continue
                    masks[obj_id] = restored
                    occupied |= restored
                    for score_cache, original_scores in (
                        (state.probability_cache, initial_detection),
                        (state.tracking_probability_cache, initial_tracking),
                    ):
                        scores = score_cache[start_frame_index]
                        if obj_id in original_scores:
                            scores[obj_id] = original_scores[obj_id]
                        else:
                            scores.pop(obj_id, None)
        for state in states:
            with _phase(phase, "encoding"):
                write_interactive_outputs(state, render_preview=render_preview)
            prompt_done(
                state.prompt, state.output_dir, info.frame_count, time.monotonic() - started
            )


def segment_video(
    predictor,
    *,
    video,
    prompts,
    output_dirs,
    geometry_prompts=None,
    chunk_frames=0,
    start_frame_index=0,
    start_fraction=None,
    progress=lambda *_: None,
    prompt_done=lambda *_: None,
    render_preview=True,
    phase=lambda *_: None,
    optimize_video=False,
):
    if type(optimize_video) is not bool:
        raise ValueError("optimize_video must be a boolean")
    if type(render_preview) is not bool:
        raise ValueError("render_preview must be a boolean")
    import torch
    from sam3.video_outputs import (
        extract_frames,
        frame_ranges,
        make_chunk_frame_dir,
        merge_chunk_outputs,
        probe_video,
        VideoInfo,
    )

    if (
        not prompts
        or len(prompts) != len(output_dirs)
        or len(set(prompts)) != len(prompts)
    ):
        raise ValueError("one distinct output directory is required per prompt")
    outputs = [Path(p).resolve() for p in output_dirs]
    if len(set(outputs)) != len(outputs) or any(
        p.exists() and any(p.iterdir()) for p in outputs
    ):
        raise ValueError("automatic output directories must be distinct and empty")
    if type(chunk_frames) is not int or chunk_frames < 0:
        raise ValueError("invalid chunk size")
    if type(start_frame_index) is not int or start_frame_index < 0:
        raise ValueError("invalid propagation start frame")
    if start_fraction is not None and (
        type(start_fraction) not in (int, float)
        or not math.isfinite(start_fraction)
        or not 0 <= start_fraction <= 1
        or start_frame_index != 0
    ):
        raise ValueError("invalid propagation start fraction")
    if chunk_frames and (start_frame_index != 0 or start_fraction not in (None, 0)):
        raise ValueError("custom propagation start cannot be chunked")
    geometry_prompts = geometry_prompts or [None] * len(prompts)
    if len(geometry_prompts) != len(prompts) or chunk_frames and any(geometry_prompts):
        raise ValueError("geometry must align with prompts and cannot be chunked")
    video = Path(video).resolve()
    with _phase(phase, "decoding"):
        original = probe_video(video)
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    temporary = tempfile.TemporaryDirectory(prefix="sam3_video_")
    try:
        with torch.inference_mode(), torch.autocast("cuda", dtype=dtype):
            workspace = Path(temporary.name)
            frames = workspace / "frames"
            with _phase(phase, "decoding"):
                count = extract_frames(video, frames)
            if count <= 0:
                raise ValueError("video contains no frames")
            start_frame_index = (
                int((count - 1) * Fraction(str(start_fraction)))
                if start_fraction is not None
                else min(start_frame_index, count - 1)
            )
            info = VideoInfo(original.width, original.height, count, original.fps)
            total = count * len(prompts)
            if optimize_video and not chunk_frames:
                frame_budget = 512 * 1024**2
                frame_bytes = count * 3 * predictor.model.image_size**2 * 2
                on_gpu = (
                    frame_bytes <= frame_budget
                    and torch.cuda.mem_get_info()[0] >= 2 * frame_bytes
                )
                # Bound concurrent trackers and the number of full-resolution masks.
                mask_bytes = count * info.width * info.height
                group_size = (
                    min(len(prompts), 3, max(1, frame_budget // mask_bytes))
                    if on_gpu
                    else 1
                )
                pairs = list(zip(prompts, outputs, geometry_prompts, strict=True))
                with _clip_session(
                    predictor, frames, phase,
                    offload_video_to_cpu=not on_gpu, cancel_frame_loading=True,
                ) as sid:
                    for first in range(0, len(pairs), group_size):
                        _segment_group(
                            predictor, video, info, frames,
                            pairs[first : first + group_size],
                            0, lambda done: progress(first * count + done, total),
                            start_frame_index=start_frame_index,
                            render_preview=render_preview, phase=phase,
                            session_id=sid, prompt_done=prompt_done,
                        )
                return {
                    "frames": count,
                    "prompt_count": len(prompts),
                    "start_frame_index": start_frame_index,
                    "frame_storage": "cuda" if on_gpu else "cpu",
                    "prompt_group_size": group_size,
                }
            for query, (prompt, output, geometry) in enumerate(
                zip(prompts, outputs, geometry_prompts)
            ):
                started = time.monotonic()
                if not chunk_frames:
                    _segment_clip(
                        predictor,
                        video,
                        info,
                        frames,
                        output,
                        prompt,
                        0,
                        geometry,
                        lambda done: progress(query * count + done, total),
                        start_frame_index=start_frame_index,
                        render_preview=render_preview,
                        phase=phase,
                    )
                else:
                    chunks = []
                    for index, (start, end) in enumerate(frame_ranges(count, chunk_frames)):
                        chunk_dir = workspace / f"q{query}-c{index}"
                        chunk_frames_dir, chunk_output = (
                            chunk_dir / "frames",
                            chunk_dir / "output",
                        )
                        with _phase(phase, "frame_preparation"):
                            make_chunk_frame_dir(frames, chunk_frames_dir, start, end)
                        chunk_info = VideoInfo(
                            info.width, info.height, end - start, info.fps
                        )
                        _segment_clip(
                            predictor,
                            video,
                            chunk_info,
                            chunk_frames_dir,
                            chunk_output,
                            prompt,
                            start,
                            None,
                            lambda done: progress(query * count + start + done, total),
                            render_preview=render_preview,
                            phase=phase,
                        )
                        chunks.append((start, end, chunk_output))
                    with _phase(phase, "encoding"):
                        merge_chunk_outputs(
                            chunks,
                            output,
                            video,
                            info,
                            prompt,
                            "sam3",
                            chunk_frames,
                            frames,
                            confirmed=True,
                            clip_overseg=False,
                            render_preview=render_preview,
                        )
                prompt_done(prompt, output, count, time.monotonic() - started)
            return {
                "frames": count,
                "prompt_count": len(prompts),
                "start_frame_index": start_frame_index,
            }
    finally:
        with _phase(phase, "cleanup"):
            temporary.cleanup()
