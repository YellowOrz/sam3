# SAM 3: Segment Anything with Concepts

Meta Superintelligence Labs

[Nicolas Carion](https://www.nicolascarion.com/)\*,
[Laura Gustafson](https://scholar.google.com/citations?user=c8IpF9gAAAAJ&hl=en)\*,
[Yuan-Ting Hu](https://scholar.google.com/citations?user=E8DVVYQAAAAJ&hl=en)\*,
[Shoubhik Debnath](https://scholar.google.com/citations?user=fb6FOfsAAAAJ&hl=en)\*,
[Ronghang Hu](https://ronghanghu.com/)\*,
[Didac Suris](https://www.didacsuris.com/)\*,
[Chaitanya Ryali](https://scholar.google.com/citations?user=4LWx24UAAAAJ&hl=en)\*,
[Kalyan Vasudev Alwala](https://scholar.google.co.in/citations?user=m34oaWEAAAAJ&hl=en)\*,
[Haitham Khedr](https://hkhedr.com/)\*, Andrew Huang,
[Jie Lei](https://jayleicn.github.io/),
[Tengyu Ma](https://scholar.google.com/citations?user=VeTSl0wAAAAJ&hl=en),
[Baishan Guo](https://scholar.google.com/citations?user=BC5wDu8AAAAJ&hl=en),
Arpit Kalla, [Markus Marks](https://damaggu.github.io/),
[Joseph Greer](https://scholar.google.com/citations?user=guL96CkAAAAJ&hl=en),
Meng Wang, [Peize Sun](https://peizesun.github.io/),
[Roman Rädle](https://scholar.google.com/citations?user=Tpt57v0AAAAJ&hl=en),
[Triantafyllos Afouras](https://www.robots.ox.ac.uk/~afourast/),
[Effrosyni Mavroudi](https://scholar.google.com/citations?user=vYRzGGEAAAAJ&hl=en),
[Katherine Xu](https://k8xu.github.io/)°,
[Tsung-Han Wu](https://patrickthwu.com/)°,
[Yu Zhou](https://yu-bryan-zhou.github.io/)°,
[Liliane Momeni](https://scholar.google.com/citations?user=Lb-KgVYAAAAJ&hl=en)°,
[Rishi Hazra](https://rishihazra.github.io/)°,
[Shuangrui Ding](https://mark12ding.github.io/)°,
[Sagar Vaze](https://sgvaze.github.io/)°,
[Francois Porcher](https://scholar.google.com/citations?user=LgHZ8hUAAAAJ&hl=en)°,
[Feng Li](https://fengli-ust.github.io/)°,
[Siyuan Li](https://siyuanliii.github.io/)°,
[Aishwarya Kamath](https://ashkamath.github.io/)°,
[Ho Kei Cheng](https://hkchengrex.com/)°,
[Piotr Dollar](https://pdollar.github.io/)†,
[Nikhila Ravi](https://nikhilaravi.com/)†,
[Kate Saenko](https://ai.bu.edu/ksaenko.html)†,
[Pengchuan Zhang](https://pzzhang.github.io/pzzhang/)†,
[Christoph Feichtenhofer](https://feichtenhofer.github.io/)†

\* core contributor, ° intern, † project lead, order is random within groups

[[`Paper`](https://ai.meta.com/research/publications/sam-3-segment-anything-with-concepts/)]
[[`Project`](https://ai.meta.com/sam3)]
[[`Demo`](https://segment-anything.com/)]
[[`Blog`](https://ai.meta.com/blog/segment-anything-model-3/)]
[[`BibTeX`](#citing-sam-3)]

![SAM 3 architecture](assets/model_diagram.png?raw=true) SAM 3 is a unified foundation model for promptable segmentation in images and videos. It can detect, segment, and track objects using text or visual prompts such as points, boxes, and masks. Compared to its predecessor [SAM 2](https://github.com/facebookresearch/sam2), SAM 3 introduces the ability to exhaustively segment all instances of an open-vocabulary concept specified by a short text phrase or exemplars. Unlike prior work, SAM 3 can handle a vastly larger set of open-vocabulary prompts. It achieves 75-80% of human performance on our new [SA-CO benchmark](https://github.com/facebookresearch/sam3?tab=readme-ov-file#sa-co-dataset) which contains 270K unique concepts, over 50 times more than existing benchmarks.

This breakthrough is driven by an innovative data engine that has automatically annotated over 4 million unique concepts, creating the largest high-quality open-vocabulary segmentation dataset to date. In addition, SAM 3 introduces a new model architecture featuring a presence token that improves discrimination between closely related text prompts (e.g., “a player in white” vs. “a player in red”), as well as a decoupled detector–tracker design that minimizes task interference and scales efficiently with data.

<p align="center">
  <img src="assets/dog.gif" width=380 />
  <img src="assets/player.gif" width=380 />
</p>

## Latest updates

**03/27/2026 -- SAM 3.1 Object Multiplex is released. It introduces a shared-memory approach for joint multi-object tracking that is significantly faster without sacrificing accuracy.**

- A new suite of improved model checkpoints (denoted as **SAM 3.1**) are released on [Hugging Face](https://huggingface.co/facebook/sam3.1). See [`RELEASE_SAM3p1.md`](RELEASE_SAM3p1.md) for full details.
  * To use the new SAM 3.1 checkpoints, you need the latest model code from this repo. If you have installed an earlier version of this repo, pull the latest code from this repo (with `git pull`), and then reinstall the repo following [Installation](#installation) below.

## Installation

### Prerequisites

- Python 3.12 or higher
- PyTorch 2.7 or higher
- CUDA-compatible GPU with CUDA 12.6 or higher

1. **Create a new Conda environment:**

```bash
conda create -n sam3 python=3.12
conda deactivate
conda activate sam3
```

2. **Install PyTorch with CUDA support:**

```bash
pip install torch==2.10.0 torchvision --index-url https://download.pytorch.org/whl/cu128
```

3. **Clone the repository and install the package:**

```bash
git clone https://github.com/facebookresearch/sam3.git
cd sam3
pip install -e .
```

4. **Install additional dependencies for example notebooks or development:**

```bash
# For running example notebooks
pip install -e ".[notebooks]"

# For development
pip install -e ".[train,dev]"
```

5. **Optional dependencies for faster inference**
```bash
pip install einops ninja && pip install flash-attn-3 --no-deps --index-url https://download.pytorch.org/whl/cu128
pip install git+https://github.com/ronghanghu/cc_torch.git
```

## Getting Started

⚠️ Before using SAM 3, please request access to the checkpoints on the SAM 3
Hugging Face [repo](https://huggingface.co/facebook/sam3). Once accepted, you
need to be authenticated to download the checkpoints. You can do this by running
the following [steps](https://huggingface.co/docs/huggingface_hub/en/quick-start#authentication)
(e.g. `hf auth login` after generating an access token.)

### Basic Usage

```python
import torch
#################################### For Image ####################################
from PIL import Image
from sam3.model_builder import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor
# Load the model
model = build_sam3_image_model()
processor = Sam3Processor(model)
# Load an image
image = Image.open("<YOUR_IMAGE_PATH.jpg>")
inference_state = processor.set_image(image)
# Prompt the model with text
output = processor.set_text_prompt(state=inference_state, prompt="<YOUR_TEXT_PROMPT>")

# Get the masks, bounding boxes, and scores
masks, boxes, scores = output["masks"], output["boxes"], output["scores"]

#################################### For Video ####################################

from sam3.model_builder import build_sam3_video_predictor

video_predictor = build_sam3_video_predictor()
video_path = "<YOUR_VIDEO_PATH>" # a JPEG folder or an MP4 video file
# Start a session
response = video_predictor.handle_request(
    request=dict(
        type="start_session",
        resource_path=video_path,
    )
)
response = video_predictor.handle_request(
    request=dict(
        type="add_prompt",
        session_id=response["session_id"],
        frame_index=0, # Arbitrary frame index
        text="<YOUR_TEXT_PROMPT>",
    )
)
output = response["outputs"]
```

## Examples

### Shared batch video arguments

`process_dataset_videos.py`, `process_mano_prompt_videos.py`, and `process_learned_prompt_videos.py` share argument definitions in `scripts/common/video_cli.py`. Their help groups data input/output, batch execution, model loading, and GT evaluation. All three recursively find `--rgb-name` (default `color.mp4`) in the input root and its subdirectories, and preserve relative directories in the output. Input and output roots must differ, including when using `--list-only`. Output defaults remain `~/sam3_outputs` for dataset/MANO and `~/sam3_learned_outputs` for learned prompts. MANO's `--list-only` additionally validates MANO files, projections, and missing frames; model and prompt-specific validation stays with each processor.

### Multi-text video segmentation (SAM3)

`process_dataset_videos.py` accepts multiple quoted values after `--text-prompt`. SAM 3 runs a real batch of text-conditioned detector queries over shared per-frame image backbone/FPN features. Each text retains independent tracking memory, object IDs, detection association/NMS and outputs; resolution, detection frequency, propagation direction and `--clip-overseg` behavior are unchanged. SAM 3.1 continues to accept a single text only.

```bash
python scripts/process_dataset_videos.py \
    --input-root DATA --output-root OUT --version sam3 \
    --text-prompt "left hand" "right hand" --direction both \
    --checkpoint /path/to/sam3.pt --device cuda:0
```

For multiple texts, results are stored under `OUT/left_hand/<video-relative-directory>/` and `OUT/right_hand/<video-relative-directory>/`, each containing `masks.mkv`, `result.mp4` and `metadata.json`, plus separate detector videos when `--save-detector` is enabled. Single-text commands retain their existing output layout and cache behavior. Prompt directory names replace runs of non-word characters (except hyphens) with underscores and trim edge underscores; invalid or colliding names fail before processing. Resolved output directories must be distinct and cannot contain input video directories; generated output artifacts cannot be symlinks. Exact duplicate prompts are removed in input order. Complete results are skipped per text, and only incomplete/mismatched tasks are inferred; an all-cached run loads no model. Cache matching retains the existing checkpoint/input identity rules; use `--overwrite` after changing weights or replacing same-path input videos. Counts in the multi-text log refer to video/text tasks, while `--max-sequences` still limits input videos.

`--compare-gt --gt-mask-name NAME` evaluates every text against the same explicitly selected GT file, with separate per-text comparisons and `OUT/<prompt-directory>/gt_summary.json`. This is appropriate for alternative descriptions of the same target, **not** for separately evaluating left/right hands against a GT containing only one hand. Evaluation treats all nonzero GT labels as foreground; it does not select labels by text. Per-text GT mapping is not supported.

Batching eliminates repeated image-backbone computation, but text-conditioned detector computation and each text's tracking memory remain separate. Peak GPU memory can increase; out-of-memory errors are reported without automatic splitting or serial fallback, and the batch continues with the next video. Multi-text runs temporarily cache per-text predictions on disk before writing final videos; reserve disk space for all active texts. Backward and bidirectional results are merged chronologically. Regenerated multi-text predictions invalidate previous per-video GT metrics and, when GT is disabled, the old per-text GT summary. Actual speedup depends on texts, objects and hardware; no fixed speedup is guaranteed.

### MANO-guided video segmentation (SAM3)

[`process_mano_prompt_videos.py`](scripts/process_mano_prompt_videos.py) processes `color.mp4` files using MANO detector geometry and a text prompt. Pass `--text-prompt ""` to disable text and use geometry alone; frames without geometry only track existing objects. Each video reads all `*.npz` files under `MANO_wilor/<left|right>_hand/` (override the directory with `--mano-dir-name NAME`) and feeds every file's boxes/points into one detector query. Videos missing the requested hand directory or NPZ file are skipped without inference or GT evaluation; any invalid NPZ still fails. Check inputs first:

```bash
python scripts/process_mano_prompt_videos.py \
    --input-root DATA --output-root OUT \
    --text-prompt "left hand" --hand-side left --prompt-mode both \
    --checkpoint /path/to/sam3.pt --device cuda:0 --list-only
```

Remove `--list-only` to segment. `--prompt-mode points|box|both` selects joint points, a projected bounding box, or both. Boxes default to mesh vertices with 5% padding per side (`--box-source mesh|joints`, `--box-padding 0.05`). Prompts apply on frames 0, N, 2N… (`--prompt-interval N`, default 1). Missing MANO frames retain text detection and tracking. All predicted instances are preserved; `result.mp4` overlays predictions, the MANO skeleton on frames that have a hand, and the actual prompt points/boxes. `masks.mkv` stores lossless instance labels. `--save-detector` also writes `detector_masks.mkv` and `detector_result.mp4`. With GT evaluation enabled, `comparison.mp4` overlays the sampled frame's skeleton and actual geometry on its leftmost RGB panel. The script's Chinese header documents every option and TODO, including SAM3.1 and visibility filtering.

Add `--detector-only` to skip tracker propagation, association, and memory updates, including on the initial prompt frame. The main `masks.mkv` then stores the per-frame detector union (background 0, foreground 1), with no persistent instance IDs; `result.mp4` and GT evaluation use this same union. Missing geometry falls back to text detection; frames with neither text nor geometry are empty. `--save-detector` remains supported and writes the same mask content as an additional detector output. The full model weights are still loaded. Forward/backward modes retain their output ordering, but no temporal information is used. Metadata distinguishes detector-only and tracked predictions, so changing the mode reruns inference; use separate output directories to retain both experiments.

### Bidirectional propagation for batch video scripts

All three batch scripts support `--direction both`: initialize at frame `frame_count // 2` (within `--max-frames`), then propagate forward and backward from that same frame in the same session, matching ordinary online editing in `qualitative_test_interactive.py`. They write one chronological `masks.mkv` / `result.mp4` pair directly in the sequence output directory, not separate `forward/` and `backward/` results. The two directions share inference state; this is not isolated-memory fusion or loaded-mask tracker-only propagation. `forward` still starts at frame 0 and `backward` at the last frame. Existing direction subdirectories are neither reused nor deleted.

For MANO, add `--start-from-mano-edge` to choose the start automatically and force bidirectional propagation, overriding `--direction`. Every valid MANO frame is scored by the minimum pixel distance from its raw projected box to the four image edges, using `--box-source` without padding or clipping (offscreen boxes have negative distances). For multiple NPZ boxes, use the minimum score; choose the earliest frame tied for the highest score. Scoring works in points-only mode and ignores `--prompt-interval`. If needed, only the selected start gets an extra prompt in the current prompt mode; all other scheduled prompts stay unchanged. With no valid box, log a warning and start at frame 0. Metadata records the strategy, start frame and score, and incompatible cached results are rerun.

```bash
python scripts/process_mano_prompt_videos.py \
    --input-root DATA --output-root OUT \
    --text-prompt "left hand" --hand-side left \
    --start-from-mano-edge --checkpoint /path/to/sam3.pt --device cuda:0
```

### GT evaluation for video scripts

`process_learned_prompt_videos.py`, `process_mano_prompt_videos.py`, and `process_dataset_videos.py` share the same GT options. Append these to any of their normal commands:

```bash
--compare-gt --gt-dir-name masks_sam3 --gt-mask-name left_hand.mkv --compare-skip-frames 2
```

Evaluation is off by default. With `--compare-gt`, `--gt-mask-name` is required for all three scripts; it is never inferred from the text prompt, learned target ID, or hand side. GT is read from `<RGB video directory>/<gt-dir-name>/<gt-mask-name>`; the directory defaults to `masks_sam3`. Both names must be single names, not paths or globs. `--compare-skip-frames` defaults to 0; 2 evaluates frames 0, 3, 6, … without changing inference.

GT must be an aligned uint8 grayscale label video matching the full RGB dimensions, FPS, and frame count. All nonzero labels form one foreground mask. Each prediction directory gains `comparison.mp4` (RGB / prediction / GT), `gt_metrics.csv`, and `gt_metrics.json`; the output root gains `gt_summary.json`, with metrics grouped by the requested propagation mode (`forward`, `backward`, or the merged `both`). IoU and Dice include frame means and aggregate pixel scores. Both masks empty scores 1; no successful frames yields null metrics. MANO's existing `batch_summary.json` is also retained.

Complete predictions can be evaluated again without loading a model or requiring CUDA. Existing input checks still apply: checkpoint paths must exist, learned prompts must be valid, and MANO inputs/configuration must match cached metadata. Comparisons are regenerated each run; `--overwrite` also reruns inference. Invalid or missing GT records a failure, clears stale comparison video/CSV, preserves predictions, and allows remaining sequences to run; the command exits nonzero. See [the evaluation details](docs/learned_prompt_training.md) for sampling and metric aggregation.


The SAM3 video predictor also accepts `add_geometry_prompts`, with required `text`, an anchor `frame_index`, and a `geometry_prompts` dictionary keyed by integer frame indices:

```python
video_predictor.handle_request(dict(
    type="add_geometry_prompts", session_id=session_id, frame_index=0,
    text="left hand",
    geometry_prompts={
        0: {"points": [[0.4, 0.5]], "boxes": [[0.2, 0.3, 0.4, 0.5]]},
        2: {"points": [[0.45, 0.55]]},
    },
))
```

Points are normalized `(x, y)` and boxes are normalized `(x, y, width, height)`; all labels are positive. This request resets the session once, installs all frame prompts, and computes the anchor. Then use ordinary `propagate_in_video`. Geometry is selected by the destination frame even during detector prefetch. These are detector prompts; the existing `add_prompt` point interface retains its object-level tracker behavior.

### Zero-training bidirectional hand segmentation

The research script uses independent forward/backward SAM3 memory banks and a
single final decoder, without training or changing model weights:

```bash
python scripts/process_bidirectional_videos.py \
  --input-root DATA --output-root OUT_MEMORY --text-prompt "left hand" \
  --checkpoint /path/to/sam3.pt --device cuda:0 \
  --chunk-frames 120 --context-frames 30
```

Omit the chunk/context options for full-sequence processing. This script supports
standard SAM3 on one GPU; other predictors and scripts retain their existing
behavior. Inspect `requires_review` in `frames.jsonl` for missing-memory or
ambiguous-identity cases. Accuracy gains require validation on labeled videos.
See the [research protocol and options](docs/bidirectional_hand_segmentation_research.md#13-当前零训练实现与使用).

The `examples` directory contains notebooks demonstrating how to use SAM3 with
various types of prompts:

- [`sam3_image_predictor_example.ipynb`](examples/sam3_image_predictor_example.ipynb)
  : Demonstrates how to prompt SAM 3 with text and visual box prompts on images.
- [`sam3_video_predictor_example.ipynb`](examples/sam3_video_predictor_example.ipynb)
  : Demonstrates how to prompt SAM 3 with text prompts on videos, and doing
  further interactive refinements with points.
- [`sam3_image_batched_inference.ipynb`](examples/sam3_image_batched_inference.ipynb)
  : Demonstrates how to run batched inference with SAM 3 on images.
- [`sam3_agent.ipynb`](examples/sam3_agent.ipynb): Demonsterates the use of SAM
  3 Agent to segment complex text prompt on images.
- [`saco_gold_silver_vis_example.ipynb`](examples/saco_gold_silver_vis_example.ipynb)
  : Shows a few examples from SA-Co image evaluation set.
- [`saco_veval_vis_example.ipynb`](examples/saco_veval_vis_example.ipynb) :
  Shows a few examples from SA-Co video evaluation set.

There are additional notebooks in the examples directory that demonstrate how to
use SAM 3 for interactive instance segmentation in images and videos (SAM 1/2
tasks), or as a tool for an MLLM, and how to run evaluations on the SA-Co
dataset.

To run the Jupyter notebook examples:

```bash
# Make sure you have the notebooks dependencies installed
pip install -e ".[notebooks]"

# Start Jupyter notebook
jupyter notebook examples/sam3_image_predictor_example.ipynb
```

## Model

SAM 3 consists of a detector and a tracker that share a vision encoder. It has 848M parameters. The
detector is a DETR-based model conditioned on text, geometry, and image
exemplars. The tracker inherits the SAM 2 transformer encoder-decoder
architecture, supporting video segmentation and interactive refinement.

## Image Results

<div align="center">
<table style="min-width: 80%; border: 2px solid #ddd; border-collapse: collapse">
  <thead>
    <tr>
      <th rowspan="3" style="border-right: 2px solid #ddd; padding: 12px 20px">Model</th>
      <th colspan="3" style="text-align: center; border-right: 2px solid #ddd; padding: 12px 20px">Instance Segmentation</th>
      <th colspan="5" style="text-align: center; padding: 12px 20px">Box Detection</th>
    </tr>
    <tr>
      <th colspan="2" style="text-align: center; border-right: 1px solid #eee; padding: 12px 20px">LVIS</th>
      <th style="text-align: center; border-right: 2px solid #ddd; padding: 12px 20px">SA-Co/Gold</th>
      <th colspan="2" style="text-align: center; border-right: 1px solid #eee; padding: 12px 20px">LVIS</th>
      <th colspan="2" style="text-align: center; border-right: 1px solid #eee; padding: 12px 20px">COCO</th>
      <th style="text-align: center; padding: 12px 20px">SA-Co/Gold</th>
    </tr>
    <tr>
      <th style="text-align: center; padding: 12px 20px">cgF1</th>
      <th style="text-align: center; border-right: 1px solid #eee; padding: 12px 20px">AP</th>
      <th style="text-align: center; border-right: 2px solid #ddd; padding: 12px 20px">cgF1</th>
      <th style="text-align: center; padding: 12px 20px">cgF1</th>
      <th style="text-align: center; border-right: 1px solid #eee; padding: 12px 20px">AP</th>
      <th style="text-align: center; padding: 12px 20px">AP</th>
      <th style="text-align: center; border-right: 1px solid #eee; padding: 12px 20px">AP<sub>o</sub>
</th>
      <th style="text-align: center; padding: 12px 20px">cgF1</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td style="border-right: 2px solid #ddd; padding: 10px 20px">Human</td>
      <td style="text-align: center; padding: 10px 20px">-</td>
      <td style="text-align: center; border-right: 1px solid #eee; padding: 10px 20px">-</td>
      <td style="text-align: center; border-right: 2px solid #ddd; padding: 10px 20px">72.8</td>
      <td style="text-align: center; padding: 10px 20px">-</td>
      <td style="text-align: center; border-right: 1px solid #eee; padding: 10px 20px">-</td>
      <td style="text-align: center; padding: 10px 20px">-</td>
      <td style="text-align: center; border-right: 1px solid #eee; padding: 10px 20px">-</td>
      <td style="text-align: center; padding: 10px 20px">74.0</td>
    </tr>
    <tr>
      <td style="border-right: 2px solid #ddd; padding: 10px 20px">OWLv2*</td>
      <td style="text-align: center; padding: 10px 20px; color: #999">29.3</td>
      <td style="text-align: center; border-right: 1px solid #eee; padding: 10px 20px; color: #999">43.4</td>
      <td style="text-align: center; border-right: 2px solid #ddd; padding: 10px 20px">24.6</td>
      <td style="text-align: center; padding: 10px 20px; color: #999">30.2</td>
      <td style="text-align: center; border-right: 1px solid #eee; padding: 10px 20px; color: #999">45.5</td>
      <td style="text-align: center; padding: 10px 20px">46.1</td>
      <td style="text-align: center; border-right: 1px solid #eee; padding: 10px 20px">23.9</td>
      <td style="text-align: center; padding: 10px 20px">24.5</td>
    </tr>
    <tr>
      <td style="border-right: 2px solid #ddd; padding: 10px 20px">DINO-X</td>
      <td style="text-align: center; padding: 10px 20px">-</td>
      <td style="text-align: center; border-right: 1px solid #eee; padding: 10px 20px">38.5</td>
      <td style="text-align: center; border-right: 2px solid #ddd; padding: 10px 20px">21.3</td>
      <td style="text-align: center; padding: 10px 20px">-</td>
      <td style="text-align: center; border-right: 1px solid #eee; padding: 10px 20px">52.4</td>
      <td style="text-align: center; padding: 10px 20px">56.0</td>
      <td style="text-align: center; border-right: 1px solid #eee; padding: 10px 20px">-</td>
      <td style="text-align: center; padding: 10px 20px">22.5</td>
    </tr>
    <tr>
      <td style="border-right: 2px solid #ddd; padding: 10px 20px">Gemini 2.5</td>
      <td style="text-align: center; padding: 10px 20px">13.4</td>
      <td style="text-align: center; border-right: 1px solid #eee; padding: 10px 20px">-</td>
      <td style="text-align: center; border-right: 2px solid #ddd; padding: 10px 20px">13.0</td>
      <td style="text-align: center; padding: 10px 20px">16.1</td>
      <td style="text-align: center; border-right: 1px solid #eee; padding: 10px 20px">-</td>
      <td style="text-align: center; padding: 10px 20px">-</td>
      <td style="text-align: center; border-right: 1px solid #eee; padding: 10px 20px">-</td>
      <td style="text-align: center; padding: 10px 20px">14.4</td>
    </tr>
    <tr style="border-top: 2px solid #b19c9cff">
      <td style="border-right: 2px solid #ddd; padding: 10px 20px">SAM 3</td>
      <td style="text-align: center; padding: 10px 20px">37.2</td>
      <td style="text-align: center; border-right: 1px solid #eee; padding: 10px 20px">48.5</td>
      <td style="text-align: center; border-right: 2px solid #ddd; padding: 10px 20px">54.1</td>
      <td style="text-align: center; padding: 10px 20px">40.6</td>
      <td style="text-align: center; border-right: 1px solid #eee; padding: 10px 20px">53.6</td>
      <td style="text-align: center; padding: 10px 20px">56.4</td>
      <td style="text-align: center; border-right: 1px solid #eee; padding: 10px 20px">55.7</td>
      <td style="text-align: center; padding: 10px 20px">55.7</td>
    </tr>
  </tbody>
</table>

<p style="text-align: center; margin-top: 10px; font-size: 0.9em; color: #ddd;">* Partially trained on LVIS, AP<sub>o</sub> refers to COCO-O accuracy</p>

</div>

## Video Results

<div align="center">
<table style="min-width: 80%; border: 2px solid #ddd; border-collapse: collapse">
  <thead>
    <tr>
      <th rowspan="2" style="border-right: 2px solid #ddd; padding: 12px 20px">Model</th>
      <th colspan="2" style="text-align: center; border-right: 1px solid #eee; padding: 12px 20px">SA-V test</th>
      <th colspan="2" style="text-align: center; border-right: 1px solid #eee; padding: 12px 20px">YT-Temporal-1B test</th>
      <th colspan="2" style="text-align: center; border-right: 1px solid #eee; padding: 12px 20px">SmartGlasses test</th>
      <th style="text-align: center; border-right: 1px solid #eee; padding: 12px 20px">LVVIS test</th>
      <th style="text-align: center; padding: 12px 20px">BURST test</th>
    </tr>
    <tr>
      <th style="text-align: center; padding: 12px 20px">cgF1</th>
      <th style="text-align: center; border-right: 1px solid #eee; padding: 12px 20px">pHOTA</th>
      <th style="text-align: center; padding: 12px 20px">cgF1</th>
      <th style="text-align: center; border-right: 1px solid #eee; padding: 12px 20px">pHOTA</th>
      <th style="text-align: center; padding: 12px 20px">cgF1</th>
      <th style="text-align: center; border-right: 1px solid #eee; padding: 12px 20px">pHOTA</th>
      <th style="text-align: center; border-right: 1px solid #eee; padding: 12px 20px">mAP</th>
      <th style="text-align: center; padding: 12px 20px">HOTA</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td style="border-right: 2px solid #ddd; padding: 10px 20px">Human</td>
      <td style="text-align: center; padding: 10px 20px">53.1</td>
      <td style="text-align: center; border-right: 1px solid #eee; padding: 10px 20px">70.5</td>
      <td style="text-align: center; padding: 10px 20px">71.2</td>
      <td style="text-align: center; border-right: 1px solid #eee; padding: 10px 20px">78.4</td>
      <td style="text-align: center; padding: 10px 20px">58.5</td>
      <td style="text-align: center; border-right: 1px solid #eee; padding: 10px 20px">72.3</td>
      <td style="text-align: center; border-right: 1px solid #eee; padding: 10px 20px">-</td>
      <td style="text-align: center; padding: 10px 20px">-</td>
    </tr>
    <tr style="border-top: 2px solid #b19c9cff">
      <td style="border-right: 2px solid #ddd; padding: 10px 20px">SAM 3</td>
      <td style="text-align: center; padding: 10px 20px">30.3</td>
      <td style="text-align: center; border-right: 1px solid #eee; padding: 10px 20px">58.0</td>
      <td style="text-align: center; padding: 10px 20px">50.8</td>
      <td style="text-align: center; border-right: 1px solid #eee; padding: 10px 20px">69.9</td>
      <td style="text-align: center; padding: 10px 20px">36.4</td>
      <td style="text-align: center; border-right: 1px solid #eee; padding: 10px 20px">63.6</td>
      <td style="text-align: center; border-right: 1px solid #eee; padding: 10px 20px">36.3</td>
      <td style="text-align: center; padding: 10px 20px">44.5</td>
    </tr>
  </tbody>
</table>
</div>

## SA-Co Dataset

We release 2 image benchmarks, [SA-Co/Gold](scripts/eval/gold/README.md) and
[SA-Co/Silver](scripts/eval/silver/README.md), and a video benchmark
[SA-Co/VEval](scripts/eval/veval/README.md). The datasets contain images (or videos) with annotated noun phrases. Each image/video and noun phrase pair is annotated with instance masks and unique IDs of each object matching the phrase. Phrases that have no matching objects (negative prompts) have no masks, shown in red font in the figure. See the linked READMEs for more details on how to download and run evaluations on the datasets.

* HuggingFace host: [SA-Co/Gold](https://huggingface.co/datasets/facebook/SACo-Gold), [SA-Co/Silver](https://huggingface.co/datasets/facebook/SACo-Silver) and [SA-Co/VEval](https://huggingface.co/datasets/facebook/SACo-VEval)
* Roboflow host: [SA-Co/Gold](https://universe.roboflow.com/sa-co-gold), [SA-Co/Silver](https://universe.roboflow.com/sa-co-silver) and [SA-Co/VEval](https://universe.roboflow.com/sa-co-veval)

![SA-Co dataset](assets/sa_co_dataset.jpg?raw=true)

## Development

To set up the development environment:

```bash
pip install -e ".[dev,train]"
```

To format the code:

```bash
ufmt format .
```

## Contributing

See [contributing](CONTRIBUTING.md) and the
[code of conduct](CODE_OF_CONDUCT.md).

## License

This project is licensed under the SAM License - see the [LICENSE](LICENSE) file
for details.

## Acknowledgements

We would like to thank the following people for their contributions to the SAM 3 project: Alex He, Alexander Kirillov,
Alyssa Newcomb, Ana Paula Kirschner Mofarrej, Andrea Madotto, Andrew Westbury, Ashley Gabriel, Azita Shokpour,
Ben Samples, Bernie Huang, Carleigh Wood, Ching-Feng Yeh, Christian Puhrsch, Claudette Ward, Daniel Bolya,
Daniel Li, Facundo Figueroa, Fazila Vhora, George Orlin, Hanzi Mao, Helen Klein, Hu Xu, Ida Cheng, Jake Kinney,
Jiale Zhi, Jo Sampaio, Joel Schlosser, Justin Johnson, Kai Brown, Karen Bergan, Karla Martucci, Kenny Lehmann,
Maddie Mintz, Mallika Malhotra, Matt Ward, Michelle Chan, Michelle Restrepo, Miranda Hartley, Muhammad Maaz,
Nisha Deo, Peter Park, Phillip Thomas, Raghu Nayani, Rene Martinez Doehner, Robbie Adkins, Ross Girshik, Sasha
Mitts, Shashank Jain, Spencer Whitehead, Ty Toledano, Valentin Gabeur, Vincent Cho, Vivian Lee, William Ngan,
Xuehai He, Yael Yungster, Ziqi Pang, Ziyi Dou, Zoe Quake.

## Multi-prompt interactive review

The editor now defaults to **SAM 3**. `--text-prompt "left hand" "right hand"` opens one window per pending prompt; multi-prompt mode requires SAM 3, while explicit SAM 3.1 single-prompt commands remain supported. Exact duplicate texts are removed in input order. Directory names keep the existing space-to-underscore rule; invalid names, collisions and unsafe/physically aliased output paths fail before inference.

```bash
python scripts/qualitative_test_interactive.py \
  --video INPUT.mp4 --output-dir OUT --device cuda:0 --window-width 640 \
  --text-prompt "left hand" "right hand"
```

Windows have independent playback, frame positions, selection, drafts, mask-change curves and propagation ranges. Click a window's image or press **Tab** to select the visibly marked keyboard target. Edits, `P`, `C`, deletion and manual propagation affect only that prompt. GPU operations are serialized; peers can browse but cannot edit or start propagation while the model is busy. Missing texts share initial image-backbone/FPN computation. Windows open after frame-zero initialization, before the shared batch propagates in the background; each window can independently play, pause and seek through completed frames as they arrive. Pausing propagation in any window participating in the initial batch stops that shared batch for all fresh texts at a frame boundary (pausing a loaded-result window does not stop it), retaining each native session's memory and CPU checkpoints for subsequent independent editing/propagation. The initial batch must stop or finish before any window can edit. Loaded masks keep tracker-only editing, without restoring old memory or rerunning text detection. All-loaded browsing requires no CUDA/weights, and the existing lazy getter shares one model across all windows/videos.

**Q confirms and closes the selected window without publishing yet.** Click or Tab before confirming another window; a held Q does not confirm a peer. All pending prompts must confirm before publication. `S` skips the whole current video, and closing any editor window or Ctrl+C stops the batch; neither publishes current edits or input-side copies. Handled save failures roll back all replacements and preserve old/unrelated files; if the filesystem also rejects rollback, original backups are retained and their paths are reported. This is not a power-loss or process-kill recovery guarantee. OOM is reported without automatic splitting or serial fallback; failed videos do not stop subsequent batch videos.

Batch paths remain `OUT/<video-relative-directory-without-trailing-raw>/<output-subdir>/<prompt-directory>/`; single-video multi-prompt paths are `OUT/<prompt-directory>/`, and single-prompt paths are unchanged. Each prompt keeps its own four result files. Complete matching batch destinations are skipped independently, so fewer windows may open. `--load-existing` retains destination-first/input-side lookup and infers only entirely absent results; incomplete/mismatched selected results never fall back. Explicit `--existing-mask-dir DIR` requires every pending prompt there and errors before model loading if any is absent.

Fresh `--chunk-frames` tasks batch per chunk and review together, with all current windows confirming before the next chunk. Each fresh text gets independent ID merging and terminal `ok` review before any output is published. Loaded full-video results are reviewed once alongside the first fresh chunk, then are not reopened; previously chunked loaded results still edit the merged video. Multi-prompt memories/checkpoints, loaded masks, temporary predictions and staged results require additional GPU/host RAM and disk space.

## Interactive video batches

The desktop editor can process a directory of videos with one shared model, opening one video at a time (CUDA and a graphical desktop required):

```bash
uv run scripts/qualitative_test_interactive.py \
  --input-root /path/to/dataset --output-root outputs/interactive \
  --rgb-name color.mp4 --text-prompt "right hand" --version sam3 --device cuda:1
```

Videos are discovered recursively in relative-path order. Output paths remove a trailing `raw` directory and append `--output-subdir` (default: `masks_sam3`) followed by the text prompt with each space replaced by an underscore, preserving other directory levels. For example, `--output-subdir masks_sam3 --text-prompt "left hand"` maps `SESSION/SEGMENT/raw/rgb.mkv` to `OUTPUT_ROOT/SESSION/SEGMENT/masks_sam3/left_hand/`. This option does not affect single-video `--output-dir`. The input and output roots must differ. Each video or chunk gets its own session. Press `Q` after all frames have been processed to save and advance; chunked videos additionally require terminal `ok` confirmation. Close the editor or press `Ctrl+C` to stop the batch. Closing the final review playback still returns to its terminal prompt.

Complete successful outputs matching the input, prompt, model version, and chunk setting are skipped. Incomplete or unconfirmed batch outputs are automatically reprocessed without `--overwrite`. Complete outputs with mismatched settings still require `--overwrite`. Individual failures do not stop the batch; their paths and errors are reported at the end with a nonzero exit code. Saved files are retained on interruption; in-memory tracker checkpoints do not support restart recovery. The original `--video INPUT --output-dir OUT` mode remains available and requires `--overwrite` for existing outputs.

Add `--load-existing` to review saved masks. Batch mode still skips complete, successful, settings-matching destination results before loading masks, including with `--existing-mask-dir`, so interrupted reviews can resume without reopening completed sequences. Input-side predictions alone are not skipped: they are loaded for review when the destination is unfinished. Use single-video mode to reopen a completed destination result. It is mutually exclusive with `--overwrite`; absent results are processed normally after printing the searched paths, while incomplete or mismatched results are reported immediately without overwriting. Loaded videos open paused, with the full-video mask-change curve and no model initialization or automatic propagation. Editing initializes the tracker at the edited frame; manual propagation stays strictly within the UI range (default: all frames), starts each direction from the same corrected mask, and preserves confirmed edit frames as conditioning anchors. This uses tracker-only inference, not fresh text detection or restored session memory. Previously chunked outputs are edited as one merged video; the full mask cache is held in RAM, so long videos require sufficient memory. Results are loaded from the destination first; if absent, the script looks beside the input videos using the same `--output-subdir` and prompt-directory layout, removing a trailing `raw` directory. Both single-video and batch modes also check `<video-parent>/<output-subdir>/<prompt-directory>`, including results inside `raw`. Three-file batch-inference results are supported without an interaction log; a missing log in an interactive-session result is still an error. When reviewing destination-side results, browsing and pressing `Q` leaves files unchanged. When reviewing input-side results, `Q` copies the existing result files to the destination byte-for-byte if unchanged (adding an empty `interactions.json` for three-file batch results), or saves the edited result there; the input-side originals are left untouched. Unconfirmed drafts are discarded. Closing the window or pressing `Ctrl+C` does not publish a copy. Existing instance labels are preserved. In loaded mode, `C` clears point constraints without rerunning segmentation. Saved results do not retain original probabilities or overlapping instance masks.

For deterministic input-side loading, add `--load-existing --existing-mask-dir masks_sam3`. This reads only `<RGB-video-parent>/masks_sam3/<prompt-directory>` (for example, `raw/masks_sam3/green_object`), independently of `--output-subdir`; it does not prefer saved destination results or guess the parent of `raw`. The mask directory must be a nonempty relative path without `..`. Missing, incomplete, or settings-mismatched results are errors and never trigger fresh inference. Existing destination result files remain protected, so use a separate empty output location when reviewing source-side results. Without this argument, the legacy automatic lookup remains available.

Pressing `S` skips the entire current video without saving edits, then continues to the next batch video (or exits in single-video mode); existing loaded files remain unchanged.

## Citing SAM 3

If you use SAM 3 or the SA-Co dataset in your research, please use the following BibTeX entry.

```bibtex
@misc{carion2025sam3segmentconcepts,
      title={SAM 3: Segment Anything with Concepts},
      author={Nicolas Carion and Laura Gustafson and Yuan-Ting Hu and Shoubhik Debnath and Ronghang Hu and Didac Suris and Chaitanya Ryali and Kalyan Vasudev Alwala and Haitham Khedr and Andrew Huang and Jie Lei and Tengyu Ma and Baishan Guo and Arpit Kalla and Markus Marks and Joseph Greer and Meng Wang and Peize Sun and Roman Rädle and Triantafyllos Afouras and Effrosyni Mavroudi and Katherine Xu and Tsung-Han Wu and Yu Zhou and Liliane Momeni and Rishi Hazra and Shuangrui Ding and Sagar Vaze and Francois Porcher and Feng Li and Siyuan Li and Aishwarya Kamath and Ho Kei Cheng and Piotr Dollár and Nikhila Ravi and Kate Saenko and Pengchuan Zhang and Christoph Feichtenhofer},
      year={2025},
      eprint={2511.16719},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2511.16719},
}
```


### Interactive mask score export

`qualitative_test_interactive.py` (including multi-prompt/headless callers) now writes
`metadata.json.mask_scores` with schema `sam3/mask-scores/1`. Every processed frame
has its source `frame_index` and an `objects` list for nonempty masks. Each entry
contains the exported `object_id`, its mask `label`, `detection` (`out_probs`, the
initial detection score), and `tracking` (`out_tracker_probs`, the frame-wise
tracker score). Missing values are JSON `null`; zero is valid. These are raw model
scores, not calibrated probabilities that a mask is correct; prompt/conditioning
scores may be supplied by the predictor rather than independently estimated.
Chunk merging remaps scores with mask identities. Loading/resaving preserves scores;
replacing masks without scores clears their old scores. Legacy files still load
without inventing scores or starting inference to recover them. Export validates
scores before replacing existing video files.

### Public headless backend (API v1)

`sam3.video_backend` exposes `API_VERSION`, `MODEL`, `CAPABILITIES`,
`create_predictor`, `normalize_output_arrays`, `create_mask_editor`, and
`segment_video`. It is installed with the Python package and does not import the
`scripts` tree or initialize a desktop GUI. `create_predictor` requires a local
checkpoint and an explicit CUDA device; there is no device/model fallback.

`create_predictor(..., progress=False)` disables frame-loading and propagation
progress bars on that predictor only. Existing native predictor/desktop defaults
remain visible. `clip_overseg` is also a construction argument rather than a
client mutation of private model state.

`segment_video(predictor, video=..., prompts=[...], output_dirs=[...])` requires
one distinct empty output directory per prompt. It consumes the request/stream
API directly, closes sessions on errors and exports the existing label-video,
metadata and score format without desktop checkpoint requests. Optional
`geometry_prompts`, `chunk_frames`, `progress(done,total)` and
`prompt_done(text,path,frames,elapsed_seconds)` preserve the existing headless
workflow. The `optional_preview` capability adds `render_preview=False` to skip
RGB overlay rendering and `result.mp4` encoding, including chunk outputs and
merging. Label masks, metadata, interactions and frame scores are unchanged;
`outputs.visualization_video` is omitted. The default remains `True` for existing
callers and desktop exports. A successful return is not human review.

The `frame_range` capability accepts an inclusive `[first, last]` into the
source video. Geometry and propagation starts use zero-based indices within
that range. A shared whole-video `frame_pack` supplies the selected JPEGs by
offset. Output metadata lists the original interval in `source_frame_range`.

`create_mask_editor(predictor, state, frame_path=lambda i: paths[i])` exposes the
existing tracker-only editor with lossless PNG support. `reset`, `initialize`,
`track_frame`, point requests and bounded stream requests retain their original
validation and tracker semantics. The desktop script imports this same editor;
clients must not copy backbone/FPN preprocessing. Shared video/output helpers
live in `sam3.video_io` and `sam3.video_outputs`; the former script utility module
remains a compatibility import.
