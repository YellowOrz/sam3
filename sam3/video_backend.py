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

from sam3.frame_pack import FramePackReader, build_frame_pack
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
        "frame_pack",
        "frame_range",
    }
)


MIB = 1024**2
PEAK = 2 * 1024**3


class FrameMemoryBudgetError(ValueError):
    error_code = "frame_memory_budget_exceeded"


def plan_video_memory(
    frame_count, prompt_count, avail_vram, ram_budget, *,
    width, height, image_size=1008, objects=2,
):
    # Tracker retains a BF16 64-channel memory map and mask logits per object/frame.
    grid = math.ceil(image_size / 14)
    state_bytes = (64 * grid**2 * 2 + (grid * 4)**2 * 4 + 4096) * frame_count * objects
    per_state_bytes = state_bytes * 5 // 4
    # Decoded FP16 frames are shared. Packed output masks belong to each prompt.
    frame_cache = min(frame_count, 16) * 3 * image_size**2 * 2
    output_bytes = frame_count * (math.ceil(width * height / 8) + 512) * objects
    storage = "cuda" if per_state_bytes <= max(0, avail_vram - PEAK) else "cpu"
    ram_per_state = output_bytes + (per_state_bytes if storage == "cpu" else 0)
    ram_groups = max(0, ram_budget - frame_cache) // ram_per_state
    if ram_groups < 1:
        raise FrameMemoryBudgetError(
            f"SAM3 {storage} state needs {math.ceil((ram_per_state + frame_cache) / MIB)} MiB "
            f"RAM for one prompt, budget is {ram_budget // MIB} MiB"
        )
    groups = (avail_vram - PEAK) // per_state_bytes if storage == "cuda" else ram_groups
    return {"state_storage": storage, "prompt_group_size": min(prompt_count, 3, groups, ram_groups)}


def _available_ram():
    with open("/proc/meminfo", encoding="ascii") as stream:
        available = next(int(line.split()[1]) * 1024 for line in stream if line.startswith("MemAvailable:"))
    # Respect the remaining headroom of every enclosing memory cgroup.
    with open("/proc/self/cgroup", encoding="ascii") as stream:
        for entry in stream:
            _, controllers, group = entry.strip().split(":", 2)
            if controllers and "memory" not in controllers.split(","):
                continue
            root = Path("/sys/fs/cgroup/memory" if controllers else "/sys/fs/cgroup")
            path = root / group.lstrip("/")
            limit_file, used_file = (
                ("memory.limit_in_bytes", "memory.usage_in_bytes") if controllers
                else ("memory.max", "memory.current")
            )
            for directory in (path, *path.parents):
                try:
                    limit = (directory / limit_file).read_text().strip()
                    if limit != "max":
                        used = int((directory / used_file).read_text())
                        available = min(available, max(0, int(limit) - used))
                except FileNotFoundError:
                    pass
                if directory == root:
                    break
    return available * 4 // 5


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
def _clip_session(predictor, frames, phase, *, state_storage="cuda", frame_slice=None):
    sid = None
    try:
        with _phase(phase, "sam3"):
            sid = predictor.handle_request(
                {
                    "type": "start_session",
                    "resource_path": str(frames),
                    "offload_video_to_cpu": True,
                    "offload_state_to_cpu": state_storage == "cpu",
                    "cache_frame_outputs": False,
                    **({"frame_slice": frame_slice} if frame_slice is not None else {}),
                }
            )["session_id"]
        yield sid
    finally:
        if sid is not None:
            with _phase(phase, "cleanup"):
                request = {"type": "close_session", "session_id": sid}
                if Path(frames).suffix == ".fpack":
                    request["cancel_frame_loading"] = True
                predictor.handle_request(request)


def _segment_clip(
    predictor, video, info, frames, output, prompt, offset, geometry, progress,
    *, start_frame_index=0, render_preview=True, phase=lambda *_: None,
    storage=None, frame_slice=None,
):
    _segment_group(
        predictor, video, info, frames, [(prompt, output, geometry)], offset, progress,
        start_frame_index=start_frame_index, render_preview=render_preview, phase=phase,
        storage=storage, frame_slice=frame_slice,
    )


def _segment_group(
    predictor, video, info, frames, prompts, offset, progress,
    *, start_frame_index, render_preview, phase, session_id=None,
    prompt_done=lambda *_: None, storage=None, frame_slice=None,
):
    from sam3.video_outputs import normalize_frame_outputs, unpack_masks, write_interactive_outputs

    if (
        type(start_frame_index) is not int
        or not 0 <= start_frame_index < info.frame_count
    ):
        raise ValueError("invalid propagation start frame")
    batch = len(prompts) > 1
    started = time.monotonic()
    storage = storage or {"state_storage": "cuda", "prompt_group_size": len(prompts)}
    states = [
        SimpleNamespace(
            cache={},
            packed_masks=True,
            storage=storage,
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
            state.cache[frame] = {obj_id: np.packbits(mask) for obj_id, mask in masks.items()}
            state.probability_cache[frame] = detection
            state.tracking_probability_cache[frame] = tracking
        progress(len(states) * len(states[0].cache))

    session = (
        _clip_session(predictor, getattr(frames, "path", frames), phase,
                      state_storage=storage["state_storage"], frame_slice=frame_slice)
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
                shape = (info.height, info.width)
                masks = unpack_masks(state.cache[start_frame_index], shape)
                initial_masks = unpack_masks(initial_masks, shape)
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
                    state.cache[start_frame_index][obj_id] = np.packbits(restored)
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
    optimize_video=True,
    frame_pack=None,
    frame_range=None,
    ram_budget=None,
    ram_workers=1,
):
    if type(optimize_video) is not bool:
        raise ValueError("optimize_video must be a boolean")
    if type(render_preview) is not bool:
        raise ValueError("render_preview must be a boolean")
    import torch
    from sam3.video_outputs import (
        frame_ranges,
        merge_chunk_outputs,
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
    cuda = torch.cuda.is_available()
    if cuda:
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        autocast = torch.autocast("cuda", dtype=dtype)
    else:
        autocast = nullcontext()
    temporary = tempfile.TemporaryDirectory(prefix="sam3_video_") if frame_pack is None or chunk_frames else None
    try:
        with torch.inference_mode(), autocast:
            workspace = Path(temporary.name) if temporary is not None else None
            with _phase(phase, "decoding"):
                pack_path = Path(frame_pack) if frame_pack is not None else workspace / "frames.fpack"
                if frame_pack is None:
                    build_frame_pack(video, pack_path, frame_range=frame_range)
            with _phase(phase, "decoding"):
                reader = FramePackReader(pack_path, frame_range=frame_range)
            with reader:
                meta = reader.metadata
                count = len(reader)
                if frame_range is not None and start_frame_index >= count:
                    raise ValueError("propagation start is outside frame_range")
                start_frame_index = (
                    int((count - 1) * Fraction(str(start_fraction)))
                    if start_fraction is not None
                    else min(start_frame_index, count - 1)
                )
                info = VideoInfo(meta["width"], meta["height"], count, meta["fps"])
                total = count * len(prompts)
                boxes = (
                    len(item.get("boxes", ())) for geometry in geometry_prompts
                    for item in (geometry or {}).values()
                )
                objects = max(2, max(boxes, default=0))
                storage = plan_video_memory(
                    min(count, chunk_frames) if chunk_frames else count, len(prompts),
                    torch.cuda.mem_get_info()[0] if cuda else 0,
                    ram_budget if ram_budget is not None else _available_ram() // max(1, ram_workers),
                    width=info.width, height=info.height, objects=objects,
                    image_size=getattr(getattr(predictor, "model", None), "image_size", 1008),
                )
                group_size = storage["prompt_group_size"] if optimize_video else 1
                storage["prompt_group_size"] = group_size
                output_storage = storage if frame_range is None else {
                    **storage, "source_frame_range": list(frame_range),
                }
                frame_slice = None if frame_range is None else (reader.start, reader.end)
                pairs = list(zip(prompts, outputs, geometry_prompts, strict=True))
                if optimize_video and not chunk_frames:
                    with _clip_session(predictor, pack_path, phase,
                                       state_storage=storage["state_storage"], frame_slice=frame_slice) as sid:
                        for first in range(0, len(pairs), group_size):
                            _segment_group(
                                predictor, video, info, reader, pairs[first : first + group_size],
                                0, lambda done: progress(first * count + done, total),
                                start_frame_index=start_frame_index,
                                render_preview=render_preview, phase=phase, session_id=sid,
                                prompt_done=prompt_done, storage=output_storage,
                            )
                elif chunk_frames:
                    for first in range(0, len(pairs), group_size):
                        group = pairs[first : first + group_size]
                        started = time.monotonic()
                        chunks = [[] for _ in group]
                        for index, (start, end) in enumerate(frame_ranges(count, chunk_frames)):
                            work = []
                            for query, (prompt, _, geometry) in enumerate(group):
                                chunk_output = workspace / f"q{first + query}-c{index}"
                                chunks[query].append((start, end, chunk_output))
                                work.append((prompt, chunk_output, geometry))
                            with _phase(phase, "frame_preparation"):
                                view = reader.slice(start, end)
                            with view:
                                _segment_group(
                                    predictor, video,
                                    VideoInfo(info.width, info.height, len(view), info.fps),
                                    view, work, start,
                                    lambda done: progress(first * count + start * len(group) + done, total),
                                    start_frame_index=0, render_preview=render_preview, phase=phase,
                                    storage=storage, frame_slice=(view.start, view.end),
                                )
                        for (prompt, output, _), pieces in zip(group, chunks, strict=True):
                            with _phase(phase, "encoding"):
                                merge_chunk_outputs(
                                    pieces, output, video, info, prompt, "sam3", chunk_frames,
                                    reader, confirmed=True, clip_overseg=False,
                                    render_preview=render_preview, storage=output_storage,
                                )
                            prompt_done(prompt, output, count, time.monotonic() - started)
                else:
                    for query, (prompt, output, geometry) in enumerate(pairs):
                        started = time.monotonic()
                        _segment_clip(
                            predictor, video, info, reader, output, prompt, 0, geometry,
                            lambda done: progress(query * count + done, total),
                            start_frame_index=start_frame_index, render_preview=render_preview,
                            phase=phase, storage=output_storage, frame_slice=frame_slice,
                        )
                        prompt_done(prompt, output, count, time.monotonic() - started)
                return {
                    "frames": count, "prompt_count": len(prompts),
                    "start_frame_index": start_frame_index, "frame_storage": "cpu", **storage,
                }
    finally:
        if temporary is not None:
            with _phase(phase, "cleanup"):
                temporary.cleanup()
