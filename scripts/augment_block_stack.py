#!/usr/bin/env python3
"""
Augment a LeRobot v2.1 block stacking dataset with synthetic novel viewpoints
using ZeroNVS, bypassing the TFDS pipeline.

Usage:
    conda activate roviaug
    python scripts/augment_block_stack.py --conf pipeline_conf_block_stack.yaml
    python scripts/augment_block_stack.py --conf pipeline_conf_block_stack.yaml --num-episodes 5 --save-comparisons 5
"""

import argparse
import json
import math
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from omegaconf import OmegaConf
from PIL import Image


def parse_args():
    parser = argparse.ArgumentParser(description="Augment block stacking dataset with novel viewpoints")
    parser.add_argument("--conf", required=True, help="Path to pipeline config YAML")
    parser.add_argument("--num-augmentations", type=int, default=None,
                        help="Override num_augmentations from config")
    parser.add_argument("--num-episodes", type=int, default=None,
                        help="Process only first N episodes (for smoke testing)")
    parser.add_argument("--save-comparisons", type=int, default=0,
                        help="Save N side-by-side comparison images per augmented episode")
    return parser.parse_args()


def load_dataset_meta(dataset_path: str):
    """Load LeRobot v2.1 dataset metadata."""
    meta_dir = Path(dataset_path) / "meta"

    with open(meta_dir / "info.json") as f:
        info = json.load(f)

    episodes = []
    with open(meta_dir / "episodes.jsonl") as f:
        for line in f:
            line = line.strip()
            if line:
                episodes.append(json.loads(line))

    tasks = []
    with open(meta_dir / "tasks.jsonl") as f:
        for line in f:
            line = line.strip()
            if line:
                tasks.append(json.loads(line))

    return info, episodes, tasks


def get_chunk_for_episode(episode_index: int, chunks_size: int) -> int:
    """Get the chunk index for a given episode index."""
    return episode_index // chunks_size


def load_episode_images(dataset_path: str, parquet_table: pa.Table) -> list:
    """Load all images for an episode from the parquet's image path column."""
    image_paths = parquet_table.column("observation.images.camera").to_pylist()
    images = []
    for rel_path in image_paths:
        img_path = Path(dataset_path) / rel_path
        img = Image.open(img_path).convert("RGB")
        images.append(np.array(img, dtype=np.uint8))
    return images


def init_augmenter(cfg):
    """Initialize the ViewAugmentation model following the pattern from view_augmentation_mod.py."""
    from rovi_aug.view_augmentation.sampler.view_sampler import ViewSampler
    from rovi_aug.view_augmentation.view_augmentation import ViewAugmentation

    view_sampler = ViewSampler.from_config(cfg)

    # Import ZeroNVS (requires sys.path hack)
    sys.path.append(os.path.expanduser(cfg.view_augmentation.zeronvs_module_path))
    import threestudio.utils.misc as misc
    misc.EXT_DEVICE = cfg.device

    from threestudio.models.guidance import zero123_guidance
    from ldm.models.diffusion import options
    options.LDM_DISTILLATION_ONLY = True

    augmenter = ViewAugmentation(
        view_sampler=view_sampler,
        sample_img_path=cfg.view_augmentation.sample_img_path,
        checkpoint_path=cfg.view_augmentation.zeronvs_checkpoint_path,
        zeronvs_config_path=cfg.view_augmentation.zeronvs_config_path,
        zero123_guidance_module=zero123_guidance,
        original_size=480,  # match robosuite resolution
        device=cfg.device,
        camera_fov_deg=cfg.view_augmentation.camera_fov_deg,
    )

    return augmenter


def augment_episode_images(augmenter, images: list, batch_size: int,
                           traj_id: int, device: str) -> list:
    """Run all images through ViewAugmentation in batches.

    Args:
        augmenter: ViewAugmentation instance
        images: list of (H, W, 3) uint8 numpy arrays
        batch_size: frames per GPU batch
        traj_id: trajectory id for consistent sampling
        device: torch device string

    Returns:
        list of (H, W, 3) uint8 numpy arrays (augmented)
    """
    stacked = np.stack(images, axis=0)  # (N, H, W, 3)
    num_frames = len(images)
    augmented_frames = np.empty_like(stacked)

    num_batches = math.ceil(num_frames / batch_size)
    for i in range(num_batches):
        start = i * batch_size
        end = min((i + 1) * batch_size, num_frames)
        batch_tensor = torch.from_numpy(stacked[start:end]).float().to(device)
        aug_batch = augmenter(batch_tensor, traj_id=traj_id, batch_id=i)
        augmented_frames[start:end] = aug_batch.cpu().numpy().astype(np.uint8)

    return [augmented_frames[i] for i in range(num_frames)]


def save_comparison(original_img: np.ndarray, augmented_img: np.ndarray,
                    save_path: str):
    """Save side-by-side comparison of original and augmented image."""
    h, w = original_img.shape[:2]
    canvas = np.zeros((h, w * 2 + 10, 3), dtype=np.uint8)
    canvas[:, :w] = original_img
    canvas[:, w + 10:] = augmented_img
    Image.fromarray(canvas).save(save_path)


def copy_original_episodes(input_path: str, output_path: str, info: dict,
                           episodes: list, num_episodes: int):
    """Copy original episodes (parquet + images) to the output dataset."""
    input_path = Path(input_path)
    output_path = Path(output_path)
    chunks_size = info["chunks_size"]

    for ep in episodes[:num_episodes]:
        ep_idx = ep["episode_index"]
        chunk = get_chunk_for_episode(ep_idx, chunks_size)

        # Copy parquet
        src_parquet = input_path / f"data/chunk-{chunk:03d}/episode_{ep_idx:06d}.parquet"
        dst_parquet = output_path / f"data/chunk-{chunk:03d}/episode_{ep_idx:06d}.parquet"
        dst_parquet.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_parquet, dst_parquet)

        # Copy images referenced in parquet
        table = pq.read_table(src_parquet)
        image_paths = table.column("observation.images.camera").to_pylist()
        for rel_path in image_paths:
            src_img = input_path / rel_path
            dst_img = output_path / rel_path
            dst_img.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_img, dst_img)


def create_augmented_episode(input_path: str, output_path: str,
                             original_ep: dict, aug_episode_index: int,
                             augmented_images: list, info: dict,
                             global_frame_offset: int):
    """Create an augmented episode: save images and write new parquet.

    Args:
        input_path: path to input dataset root
        output_path: path to output dataset root
        original_ep: dict from episodes.jsonl for the original episode
        aug_episode_index: new episode index for the augmented episode
        augmented_images: list of (H, W, 3) uint8 numpy arrays
        info: dataset info.json dict
        global_frame_offset: starting global frame index for this augmented episode

    Returns:
        int: number of frames written
    """
    input_path = Path(input_path)
    output_path = Path(output_path)
    chunks_size = info["chunks_size"]
    orig_ep_idx = original_ep["episode_index"]

    # Read original parquet to get the schema and data
    orig_chunk = get_chunk_for_episode(orig_ep_idx, chunks_size)
    orig_parquet = input_path / f"data/chunk-{orig_chunk:03d}/episode_{orig_ep_idx:06d}.parquet"
    table = pq.read_table(orig_parquet)
    num_frames = len(table)

    # Save augmented images
    aug_chunk = get_chunk_for_episode(aug_episode_index, chunks_size)
    image_rel_paths = []
    for i, img_arr in enumerate(augmented_images):
        frame_idx = global_frame_offset + i
        rel_path = f"images/observation.image/chunk-{aug_chunk:03d}/frame_{frame_idx:09d}.png"
        img_path = output_path / rel_path
        img_path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(img_arr).save(img_path)
        image_rel_paths.append(rel_path)

    # Build new parquet with updated indices and image paths
    new_columns = {}
    for col_name in table.column_names:
        if col_name == "episode_index":
            new_columns[col_name] = pa.array([aug_episode_index] * num_frames, type=pa.int64())
        elif col_name == "index":
            new_columns[col_name] = pa.array(
                list(range(global_frame_offset, global_frame_offset + num_frames)),
                type=pa.int64()
            )
        elif col_name == "frame_index":
            # frame_index is per-episode, stays the same
            new_columns[col_name] = table.column(col_name)
        elif col_name == "observation.images.camera":
            new_columns[col_name] = pa.array(image_rel_paths, type=pa.large_string())
        else:
            new_columns[col_name] = table.column(col_name)

    new_table = pa.table(new_columns, schema=table.schema)

    # Write parquet
    parquet_path = output_path / f"data/chunk-{aug_chunk:03d}/episode_{aug_episode_index:06d}.parquet"
    parquet_path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(new_table, parquet_path)

    return num_frames


def write_output_meta(output_path: str, info: dict, original_episodes: list,
                      augmented_episode_entries: list, tasks: list,
                      total_orig_frames: int, total_aug_frames: int,
                      num_orig_episodes: int):
    """Write updated meta/ files for the combined output dataset."""
    output_path = Path(output_path)
    meta_dir = output_path / "meta"
    meta_dir.mkdir(parents=True, exist_ok=True)

    total_episodes = num_orig_episodes + len(augmented_episode_entries)
    total_frames = total_orig_frames + total_aug_frames

    # Update info.json
    new_info = dict(info)
    new_info["total_episodes"] = total_episodes
    new_info["total_frames"] = total_frames
    new_info["splits"] = {"train": f"0:{total_episodes}"}

    with open(meta_dir / "info.json", "w") as f:
        json.dump(new_info, f, indent=2)
        f.write("\n")

    # Write episodes.jsonl (original + augmented)
    with open(meta_dir / "episodes.jsonl", "w") as f:
        for ep in original_episodes:
            f.write(json.dumps(ep) + "\n")
        for ep in augmented_episode_entries:
            f.write(json.dumps(ep) + "\n")

    # tasks.jsonl unchanged
    with open(meta_dir / "tasks.jsonl", "w") as f:
        for task in tasks:
            f.write(json.dumps(task) + "\n")


def main():
    args = parse_args()
    cfg = OmegaConf.load(args.conf)
    OmegaConf.resolve(cfg)

    input_path = cfg.input_dataset
    output_path = cfg.output_dataset
    num_augmentations = args.num_augmentations or cfg.num_augmentations
    batch_size = cfg.view_augmentation.batch_size

    # Load input dataset metadata
    info, episodes, tasks = load_dataset_meta(input_path)
    chunks_size = info["chunks_size"]
    total_input_frames = info["total_frames"]

    num_episodes = args.num_episodes or len(episodes)
    episodes_to_process = episodes[:num_episodes]

    print(f"Input dataset: {input_path}")
    print(f"  Episodes: {len(episodes)}, processing: {num_episodes}")
    print(f"  Total frames: {total_input_frames}")
    print(f"Output dataset: {output_path}")
    print(f"  Augmentations per episode: {num_augmentations}")
    print(f"  Expected output episodes: {num_episodes * (1 + num_augmentations)}")
    print()

    # Initialize augmenter
    print("Initializing ViewAugmentation (loading ZeroNVS)...")
    augmenter = init_augmenter(cfg)
    print("ViewAugmentation ready.\n")

    # Step 1: Copy original episodes to output
    print(f"Copying {num_episodes} original episodes to output dataset...")
    copy_original_episodes(input_path, output_path, info, episodes, num_episodes)
    print("Done copying originals.\n")

    # Compute total frames for original episodes being processed
    total_orig_frames = sum(ep["length"] for ep in episodes_to_process)

    # Step 2: Generate augmented episodes
    # Augmented episodes start after original episodes
    aug_base_episode_idx = num_episodes
    # Global frame index for augmented frames starts after all original frames
    global_frame_offset = total_orig_frames

    augmented_episode_entries = []
    total_aug_frames = 0

    comparison_dir = None
    if args.save_comparisons > 0:
        comparison_dir = Path(output_path) / "comparisons"
        comparison_dir.mkdir(parents=True, exist_ok=True)

    for aug_copy in range(num_augmentations):
        print(f"=== Augmentation copy {aug_copy + 1}/{num_augmentations} ===")

        for i, ep in enumerate(episodes_to_process):
            orig_ep_idx = ep["episode_index"]
            aug_ep_idx = aug_base_episode_idx + aug_copy * num_episodes + i
            ep_length = ep["length"]

            print(f"  Episode {orig_ep_idx} -> augmented episode {aug_ep_idx} "
                  f"({ep_length} frames)...", end=" ", flush=True)

            # Load original images
            orig_chunk = get_chunk_for_episode(orig_ep_idx, chunks_size)
            orig_parquet = Path(input_path) / f"data/chunk-{orig_chunk:03d}/episode_{orig_ep_idx:06d}.parquet"
            table = pq.read_table(orig_parquet)
            images = load_episode_images(input_path, table)

            # Augment
            # Use a unique traj_id per augmented episode so trajectory-consistent
            # sampler generates a different view for each aug copy
            traj_id = aug_copy * num_episodes + orig_ep_idx
            augmented_images = augment_episode_images(
                augmenter, images, batch_size, traj_id=traj_id, device=cfg.device
            )

            # Save augmented episode
            frames_written = create_augmented_episode(
                input_path, output_path, ep, aug_ep_idx,
                augmented_images, info, global_frame_offset
            )

            # Save comparison images if requested
            if comparison_dir and args.save_comparisons > 0:
                n_compare = min(args.save_comparisons, len(images))
                for ci in range(n_compare):
                    save_comparison(
                        images[ci], augmented_images[ci],
                        str(comparison_dir / f"ep{orig_ep_idx:04d}_aug{aug_copy}_frame{ci:03d}.png")
                    )

            augmented_episode_entries.append({
                "episode_index": aug_ep_idx,
                "tasks": ep["tasks"],
                "length": ep_length,
            })

            global_frame_offset += frames_written
            total_aug_frames += frames_written
            print("done")

    # Step 3: Write output metadata
    print(f"\nWriting output metadata...")

    # Only include the episodes we actually processed as originals
    orig_episode_entries = episodes_to_process

    write_output_meta(
        output_path, info, orig_episode_entries, augmented_episode_entries,
        tasks, total_orig_frames, total_aug_frames, num_episodes
    )

    total_episodes_out = num_episodes + len(augmented_episode_entries)
    total_frames_out = total_orig_frames + total_aug_frames
    print(f"\nComplete!")
    print(f"  Output: {output_path}")
    print(f"  Episodes: {total_episodes_out} ({num_episodes} orig + {len(augmented_episode_entries)} aug)")
    print(f"  Frames: {total_frames_out} ({total_orig_frames} orig + {total_aug_frames} aug)")


if __name__ == "__main__":
    main()
