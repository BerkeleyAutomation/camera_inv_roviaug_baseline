# RoVi-Aug View Augmentation — Block Stack Data Pipeline

## Context

The camera-invariant project trains a block stacking pi0 policy on data from a single fixed viewpoint ("agentview"). To build a RoVi-Aug baseline comparison, we need to **augment that training data with synthetic novel viewpoints** using ZeroNVS. This plan covers the data augmentation pipeline: take existing LeRobot block stacking data in, produce a new augmented LeRobot dataset out.

The augmented dataset will later be used to train a pi0 policy (same architecture, same hyperparams) to compare viewpoint robustness against the camera-invariant TTT approach.

## What Gets Built

```
camera_inv_roviaug_baseline/
├── rovi_aug/                              # Existing (untouched)
│   └── view_augmentation/
│       ├── view_augmentation.py           # ViewAugmentation class we call directly
│       └── sampler/
│           ├── uniform_view_sampler.py    # SE(3) perturbation sampling
│           └── trajectory_consistent_sampler.py  # Same view per trajectory
├── scripts/
│   └── augment_block_stack.py             # NEW — main augmentation script
├── pipeline_conf_block_stack.yaml         # NEW — config for ZeroNVS paths + view sampling params
└── data/sim/panda_stack_augmented_lerobot/  # OUTPUT — augmented LeRobot v2.1 dataset
```

## Implementation Plan

### Step 1: Create `pipeline_conf_block_stack.yaml`

Config file for the augmentation script. Based on existing `pipeline_conf.yaml` but stripped down to only view augmentation fields:

```yaml
device: cuda:0

view_augmentation:
  sample_img_path: docs/splash_fig.png           # any valid image (required by ZeroNVS init)
  zeronvs_checkpoint_path: weights/zeronvs/zeronvs.ckpt
  zeronvs_config_path: deps/ZeroNVS/zeronvs_config.yaml
  zeronvs_module_path: deps/ZeroNVS
  batch_size: 80                                  # frames per GPU batch
  camera_fov_deg: 45.0                            # match robosuite agentview FOV
  sampler:
    trajectory_consistent_sampling: true           # same novel view within each episode
    extrinsics_setting: "lower"                    # ±0.1 translation, ±0.05 rad rotation

# Input/output dataset paths
input_dataset: ../camera_invarient/data/sim/panda_stack_lerobot
output_dataset: data/sim/panda_stack_augmented_lerobot

# How many augmented copies per original episode
num_augmentations: 1
```

### Step 2: Create `scripts/augment_block_stack.py`

Standalone script that bypasses the TFDS pipeline and calls `ViewAugmentation` directly on LeRobot v2.1 data.

**High-level flow:**

```
For each episode in input dataset:
  1. Copy original episode (parquet + images) to output dataset as-is
  2. For each augmentation copy (1..num_augmentations):
     a. Load all frame images as torch tensor (N, H, W, 3) uint8
     b. Batch through ViewAugmentation.__call__() (batch_size=80)
     c. Save augmented images to output dataset image dir
     d. Create new parquet with updated episode_index + image paths
        (observation.state and action stay IDENTICAL)
  3. Write updated meta/ files (info.json, episodes.jsonl, tasks.jsonl)
```

**Key implementation details:**

1. **Initialize ViewAugmentation** — follow the pattern from `ViewAugmentationMod.load()` (`rovi_aug/mods/view_augmentation_mod.py:57-86`):
   ```python
   import sys, os
   sys.path.append(os.path.expanduser(cfg.view_augmentation.zeronvs_module_path))
   from threestudio.models.guidance import zero123_guidance
   from ldm.models.diffusion import options
   options.LDM_DISTILLATION_ONLY = True

   view_sampler = ViewSampler.from_config(cfg)
   augmenter = ViewAugmentation(
       view_sampler=view_sampler,
       sample_img_path=cfg.view_augmentation.sample_img_path,
       checkpoint_path=cfg.view_augmentation.zeronvs_checkpoint_path,
       zeronvs_config_path=cfg.view_augmentation.zeronvs_config_path,
       zero123_guidance_module=zero123_guidance,
       original_size=480,     # match robosuite resolution
       device=cfg.device,
       camera_fov_deg=cfg.view_augmentation.camera_fov_deg,
   )
   ```

2. **Read input dataset** — parse LeRobot v2.1 format:
   - Read `meta/info.json` for dataset metadata (total_episodes, chunk_size, image_path template)
   - Read `meta/episodes.jsonl` for per-episode info (episode_index, length)
   - For each episode: read its parquet file, load referenced PNG images via PIL

3. **Apply augmentation** — for each episode:
   - Load all frame images into a `(num_frames, H, W, 3)` uint8 torch tensor
   - Process in batches of `batch_size` through `augmenter(batch, traj_id=episode_idx)`
   - The `TrajectoryConsistentSampler` ensures all frames in an episode get the same SE(3) perturbation
   - `ViewAugmentation.__call__()` handles normalization internally (divides by 255 if max > 1, permutes to NCHW, resizes to 256x256 for ZeroNVS, then resizes back and returns NHWC uint8)

4. **Write output dataset** — LeRobot v2.1 format:
   - Original episodes: indices `0` to `N-1` (copied verbatim)
   - Augmented episodes: indices `N` to `2N-1` (same parquet data, different images)
   - Update `meta/info.json`: double `total_episodes` and `total_frames`, update `splits`
   - Update `meta/episodes.jsonl`: add entries for augmented episodes
   - `meta/tasks.jsonl`: unchanged (same task)

5. **CLI interface:**
   ```bash
   conda activate roviaug
   python scripts/augment_block_stack.py --conf pipeline_conf_block_stack.yaml
   # Optional overrides:
   #   --num-augmentations 2    (create 2 augmented copies per episode)
   #   --num-episodes 5         (process only first 5 episodes, for smoke testing)
   #   --save-comparisons 10    (save side-by-side original vs augmented PNGs)
   ```

### Step 3: Output Dataset Format

The output dataset at `data/sim/panda_stack_augmented_lerobot/` has the exact same LeRobot v2.1 schema as the input, so it plugs directly into the existing pi0 training pipeline.

```
data/sim/panda_stack_augmented_lerobot/
  meta/
    info.json              # total_episodes: 800 (400 orig + 400 aug)
    episodes.jsonl         # 800 entries
    tasks.jsonl            # unchanged
  data/
    chunk-000/
      episode_000000.parquet   # original episode 0
      ...
      episode_000399.parquet   # original episode 399
    chunk-004/
      episode_000400.parquet   # augmented episode 0 (same actions/state, different images)
      ...
      episode_000799.parquet   # augmented episode 399
  images/
    observation.image/
      chunk-000/
        frame_000000000.png    # original frames
        ...
      chunk-004/
        frame_XXXXXXXXX.png    # augmented frames (ZeroNVS output)
```

Each augmented episode parquet is identical to its original EXCEPT:
- `episode_index` is offset by 400
- `index` (global frame index) is offset
- `observation.images.camera` paths point to the augmented images

## Prerequisites

Before running (per `INFO.md`):

1. **ZeroNVS checkpoint**: Must be at `weights/zeronvs/zeronvs.ckpt` — download via `gdown` (see `install.sh` line 134)
2. **deps/ZeroNVS**: Must be cloned with submodules (see `install.sh` line 111)
3. **deps/rlds_dataset_mod** and **deps/dlimp**: For rovi_aug package to import
4. **roviaug conda env** (Python 3.8): With PyTorch 2.0.1+cu118, tinycudann, nvdiffrast, nerfacc
5. **Input data**: Block stacking dataset must exist at `../camera_invarient/data/sim/panda_stack_lerobot/` (400 episodes, generated by `camera_invarient/scripts/robosuite/data_collection_stack.py`)

## Verification

1. **Smoke test** (5 episodes):
   ```bash
   python scripts/augment_block_stack.py --conf pipeline_conf_block_stack.yaml \
       --num-episodes 5 --save-comparisons 5
   ```
   Check: output dataset has 10 episodes (5 orig + 5 aug), images look like plausible novel viewpoints

2. **Format validation**: Verify output parquet schema matches input exactly (same columns, dtypes, action dim=24)

3. **Visual QA**: Inspect saved comparison images — augmented frames should show the same scene from a slightly different angle, with the robot and blocks still visible

4. **Full run** (all 400 episodes):
   ```bash
   python scripts/augment_block_stack.py --conf pipeline_conf_block_stack.yaml
   ```
   Check: output has 800 episodes, all images generated successfully

## Key Source Files Referenced

| File | Purpose |
|------|---------|
| `rovi_aug/view_augmentation/view_augmentation.py` | `ViewAugmentation.__call__()` — core augmentation, takes `(N,H,W,3)` uint8 tensors |
| `rovi_aug/view_augmentation/sampler/view_sampler.py` | `ViewSampler.from_config()` — factory for creating samplers from config |
| `rovi_aug/view_augmentation/sampler/uniform_view_sampler.py` | `UniformViewSampler` — SE(3) perturbation sampling |
| `rovi_aug/view_augmentation/sampler/trajectory_consistent_sampler.py` | `TrajectoryConsistentSampler` — caches view per trajectory |
| `rovi_aug/mods/view_augmentation_mod.py:57-86` | Reference for ZeroNVS initialization pattern |
| `pipeline_conf.yaml` | Reference config structure |
| `../camera_invarient/scripts/robosuite/data_collection_stack.py` | LeRobot v2.1 output format to match |
