# ComfyUI-WanAnimalPreprocess

ComfyUI custom nodes for **animal pose estimation** using [ViTPose](https://github.com/JunkyByte/easy_ViTPose) models and YOLOv8 detection. Supports both **AP10k** and **APT36k** datasets (17 keypoints each). Adapted from [kijai/ComfyUI-WanAnimatePreprocess](https://github.com/kijai/ComfyUI-WanAnimatePreprocess) (human pose) for animal use.

## Features

- **Animal detection** via YOLOv8 ONNX — cats, dogs, horses, sheep, cows, elephants, bears, zebras, giraffes, birds
- **17-keypoint animal pose estimation** via ViTPose ONNX
- **Dual dataset support** — works with AP10k and APT36k ViTPose models (same 17-keypoint skeleton)
- **Pose retargeting** from template video to reference animal image
- **OneToAll animation** integration with ref/pose/none alignment modes
- Skeleton visualization with configurable stick width, head toggle

## AP10k / APT36k Keypoints (17)

Both datasets use the same 17-keypoint skeleton:

```
 0: L_Eye         5: L_Shoulder   11: L_Hip
 1: R_Eye         6: L_Elbow      12: L_Knee
 2: Nose          7: L_F_Paw      13: L_B_Paw
 3: Neck          8: R_Shoulder   14: R_Hip
 4: Root_of_tail  9: R_Elbow      15: R_Knee
                  10: R_F_Paw     16: R_B_Paw
```

### AP10k vs APT36k

| | AP10k | APT36k |
|---|---|---|
| **Images** | ~10,000 | ~36,000 |
| **Species** | 23 animal families | 30 species |
| **Best for** | Common animals (cat, dog, horse) | Broader species coverage |
| **Keypoints** | 17 (identical format) | 17 (identical format) |

Use **AP10k** for typical domestic/farm animals. Use **APT36k** for wider species variety or when AP10k underperforms on your specific animal. Both model types are interchangeable in this node — just select the matching dataset in the model loader.

## Installation

1. Clone into `ComfyUI/custom_nodes/`:
   ```bash
   cd ComfyUI/custom_nodes
   git clone https://github.com/your-username/ComfyUI-WanAnimalPreprocess.git
   ```

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Models

Place all ONNX models in `ComfyUI/models/detection/`.

### ViTPose (Pose Estimation)

Download ONNX models from [JunkyByte/easy_ViTPose on HuggingFace](https://huggingface.co/JunkyByte/easy_ViTPose):

**AP10k models:**

| Model | Size | Speed | Quality |
|-------|------|-------|---------|
| `vitpose-s-ap10k.onnx` | ~45 MB | Fastest | Good |
| `vitpose-b-ap10k.onnx` | ~90 MB | Fast | Better |
| `vitpose-l-ap10k.onnx` | ~150 MB | Medium | High |
| `vitpose-h-ap10k.onnx` | ~300 MB | Slow | Best |

**APT36k models:**

| Model | Size | Speed | Quality |
|-------|------|-------|---------|
| `vitpose-s-apt36k.onnx` | ~45 MB | Fastest | Good |
| `vitpose-b-apt36k.onnx` | ~90 MB | Fast | Better |
| `vitpose-l-apt36k.onnx` | ~150 MB | Medium | High |
| `vitpose-h-apt36k.onnx` | ~300 MB | Slow | Best |

### YOLOv8 (Animal Detection)

Any YOLOv8 ONNX model works. The nodes automatically filter for COCO animal classes (bird, cat, dog, horse, sheep, cow, elephant, bear, zebra, giraffe).

Recommended: `yolov8m.onnx` or `yolov8l.onnx` for good balance of speed and accuracy.

## Nodes

WanAnimalPreprocessor registers **5 nodes**. Every node's parameters, defaults and tooltips are in [NODE_REFERENCE.md](NODE_REFERENCE.md), generated from the code, so it cannot drift. This list is generated from the same registration (`tools/c2c_readme_nodes.py` in the C2C workspace).

### 🐺 C2C/🐾 Wan Animal Preprocess

| Node | id | What it does |
|---|---|---|
| Animal Pose and Detection | [`AnimalPoseAndDetection`](NODE_REFERENCE.md#animalposeanddetection) | Detects animal poses from images using ViTPose (AP10k/APT36k) and YOLO. |
| Animal Pose Detection OneToAll Animation | [`AnimalPoseDetectionOneToAllAnimation`](NODE_REFERENCE.md#animalposedetectiononetoallanimation) | Specialized animal pose detection and alignment for OneToAllAnimation model. |
| Animal Pose Retarget Prompt Helper | [`AnimalPoseRetargetPromptHelper`](NODE_REFERENCE.md#animalposeretargetprompthelper) | Generates text prompts for animal pose retargeting based on visibility of limbs in the template pose. |
| Draw Animal ViTPose | [`DrawAnimalViTPose`](NODE_REFERENCE.md#drawanimalvitpose) | Draws animal pose skeleton images from pose data (AP10k/APT36k format). |
| ONNX Animal Detection Model Loader | [`OnnxAnimalDetectionModelLoader`](NODE_REFERENCE.md#onnxanimaldetectionmodelloader) | Loads ONNX models for animal pose detection. |

## Node details

### ONNX Animal Detection Model Loader
Loads ViTPose and YOLO ONNX models.

**Inputs:**
- `vitpose_model` — ViTPose ONNX file from detection folder
- `yolo_model` — YOLOv8 ONNX file from detection folder
- `dataset` — **ap10k** or **apt36k**: name the dataset your ViTPose file was trained on. It is kept with the model for reference only; both use the same skeleton, so the drawn pose is identical. A ViTPose file that does not give 17 keypoints (for example the human wholebody model) stops with a clear message.
- `onnx_device` — CUDA or CPU

**Output:** `POSEMODEL` — model bundle for downstream nodes

### Animal Pose and Detection
Main processing node for image/video pose estimation.

**Inputs:**
- `model` — from model loader
- `images` — input frames (IMAGE batch)
- `width` / `height` — target output dimensions
- `retarget_image` (optional) — reference image for pose retargeting. Any size or shape works.
  - It is detected and measured at its own size.
  - Fixed 2026-11-03: before, a reference whose size differed from the video's was cropped in the wrong place.

**Outputs:**
- `pose_data` — full pose pipeline data (POSEDATA)
- `key_frame_body_points` — JSON string of key body point coordinates
- `bboxes` — detected animal bounding boxes

### Draw Animal ViTPose
Renders pose skeleton images from pose data.

**Inputs:**
- `pose_data` — from detection node
- `width` / `height` — canvas dimensions
- `retarget_padding` — padding for retarget resize (0 = disabled)
- `body_stick_width` — skeleton line width (-1 = auto)
- `draw_head` — toggle the head: eyes, nose and the nose-to-neck line

**Output:** `pose_images` — rendered skeleton frames (IMAGE batch)

### Animal Pose Retarget Prompt Helper
Generates text prompts describing the detected animal pose (e.g., "All four legs and paws are visible").

### Animal Pose Detection OneToAll Animation
Full OneToAll animation pipeline with pose alignment.

**Inputs:**
- `model` — from model loader
- `images` — driving video frames
- `width` / `height` — output dimensions
- `align_to` — **ref** (retarget to reference), **pose** (warp reference to pose), **none**
- `draw_head` — **full**, **weak**, or **none**
- `ref_image` (optional) — reference animal image

**Outputs:**
- `pose_images` — aligned pose skeleton frames
- `ref_pose_image` — reference pose visualization
- `ref_image` — processed reference image
- `ref_mask` — reference mask

## Workflow

A basic workflow:

1. **Load Models** → ONNX Animal Detection Model Loader (select dataset: ap10k or apt36k)
2. **Detect Poses** → Animal Pose and Detection (feed images + optional retarget reference)
3. **Draw Skeletons** → Draw Animal ViTPose (render pose images)
4. **Generate** → Feed pose images into WanAnimate / your generation pipeline

For OneToAll animation, use the dedicated `Animal Pose Detection OneToAll Animation` node instead of steps 2-3.

## Credits

- [kijai/ComfyUI-WanAnimatePreprocess](https://github.com/kijai/ComfyUI-WanAnimatePreprocess) — Original human pose ComfyUI nodes
- [JunkyByte/easy_ViTPose](https://github.com/JunkyByte/easy_ViTPose) — ViTPose AP10k/APT36k models and ONNX export
- [Alibaba Wan Team](https://github.com/Wan-Video/Wan2.1) — WanAnimate framework
- [ssj9596/One-to-All-Animation](https://github.com/ssj9596/One-to-All-Animation) — OneToAll animation support
- [AP10k Dataset](https://github.com/AlexTheBad/AP-10K) — Animal Pose estimation benchmark
- [APT36k Dataset](https://github.com/pandorgan/APT-36K) — Animal Pose Tracking benchmark

## License

See [LICENSE](LICENSE) file.


---

## Full Node & Parameter Reference

A complete, auto-generated reference covering every node, return type and widget exposed by this pack lives in [NODE_REFERENCE.md](./NODE_REFERENCE.md). It is regenerated whenever `INPUT_TYPES` change.

## Accessibility update (2026-11-18)

The sliders, number boxes, drop-downs, colour pickers and switches in this pack's node panels now carry their row
label, so screen readers announce them by name. Typing 0 into a number box whose range starts below zero keeps 0
(it used to jump to the minimum).

## Drop-downs fit the panel (2026-11-23)

A drop-down in this pack's node panels with a long option (an OCIO view name, a long file name) no longer runs
past the node edge: it shrinks to the panel and ends the text with "...". The full name is still in the list.

## Draw Animal ViTPose without a reference image (2026-11-23)

Without a retarget reference, a clip larger or smaller than the output size now draws its skeleton where it is in the
frame. Before, a 1664x960 clip drawn at 832x480 came out black.
- Body stick width 0 now draws no body, as its tooltip says. A missing onnxruntime no longer hides the whole pack: the
  detection node says what to install.

## Readable in light and dark themes (2026-11-23)

Node panels from this pack were checked in both renderers, light and dark themes, two display scales and three zoom
levels. Dim text, badges and chips now reach the WCAG contrast of 4.5:1, and the C2C colours apply wherever a panel is
shown. Saved workflows are unchanged.

## Changes

- 2026-12-22 (L9.450, experimental, off by default): Animal Pose and Detection gets an optional `limb_swap_repair` switch (with `limb_swap_bone_weight` and `limb_swap_min_gain`) that fixes left/right leg swaps between frames, and a 4th output `limb_swap_report` (JSON list of the swaps it made). With the switch off the first three outputs are byte-identical to before and saved workflows load unchanged. Measured on a synthetic gallop with swapped legs: largest joint error 9.6 px off, under 0.001 px on; no image-quality claim on real footage yet.
- 2026-12-09: ONNX Animal Detection Model Loader lists only `.onnx` files in `vitpose_model` and `yolo_model` (ViTPose's `*_data.bin` weight sidecar was offered and failed with a raw INVALID_PROTOBUF). A saved workflow that still names another file loads unchanged and gets a plain message naming the field and the fix; empty, Git LFS pointer and web-page files are reported the same way.
- 2026-11-30: One-to-All alignment now matches upstream (ssj9596/One-to-All-Animation b3c9d886): the nose bone scales toward the neck, `draw_head` off hides the nose too, weak head limbs are drawn dimmed instead of hidden, and a zero-length spine bone no longer mirrors the pose. Pose images from these paths can differ slightly from earlier versions.
- 2026-11-30 (owner): the skeleton root is now the neck, so head movement no longer slides the body; the One-to-All spine (neck->tail) ratio is applied and carries the back legs; the right back paw has its own colour in both palettes.

## Shared editor window and text size (2026-12-11)

- The shared C2C interface files match ComfyUI-CustomNodePacks again: the smallest labels are 11 px instead of 10 px (chart ticks, help badge, chips).
- The shared editor window can now belong to a node: Cancel puts the old values back, Save is one undo step, and a node deleted while the window is open is reported instead of written. No node of this pack uses that yet. Saved workflows are unchanged.

## Shared C2C interface files synced (2026-12-12)

- Nodes 2.0: C2C panels fill their row, a new node keeps the height it is shown with, and the ? help button sits in the node header instead of over the first control (shared files match ComfyUI-CustomNodePacks, L9.516). Saved workflows are unchanged.

## Stop button (2026-12-14, L9.525)

- The Stop button now ends the pose heat-map blur and skeleton drawing loops between frames. Results are unchanged (bit-identical outputs measured before/after).
