  - Created conda env: roviaug (Python 3.8) and installed CUDA toolkit
    11.8.
  - Cloned required repos into deps/:
      - deps/ZeroNVS
      - deps/rlds_dataset_mod
      - deps/dlimp
  - Installed core deps for RoVi-Aug + view augmentation:
      - PyTorch 2.0.1+cu118, torchvision 0.15.2+cu118
      - tinycudann, nvdiffrast, nerfacc, ZeroNVS requirements,
        TensorFlow/TFDS stack
      - Editable installs for zero123, rlds_dataset_mod, dlimp, and
        rovi_aug
  - Patched ZeroNVS local code for compatibility with current wheels:
      - ops.py
      - init.py
      - models/init.py
      - guidance/init.py

  Validation I ran successfully:

  - conda activate roviaug (interactive shell) works.
  - python rovi_aug/data_processing/augment_dataset.py --help works.
  - ZeroNVS guidance import works (from threestudio.models.guidance
    import zero123_guidance).
  - CUDA extension imports work (tinycudann, nvdiffrast, nerfacc).

  Note:

  - pip check shows one version warning: TensorFlow 2.13.1 declares
    typing-extensions<4.6, but we use 4.12.2 to keep the ZeroNVS stack
    functional. Import/runtime smoke tests passed with this setup.

  Natural next steps:

  1. Download the ZeroNVS checkpoint to weights/zeronvs/zeronvs.ckpt
     before running view_augmentation.
  2. Run the block stack view augmentation pipeline (see below).

  Block Stack View Augmentation Pipeline:

  - scripts/augment_block_stack.py: standalone script that augments a
    LeRobot v2.1 block stacking dataset with ZeroNVS novel viewpoints.
    Bypasses the TFDS pipeline and calls ViewAugmentation directly.
  - pipeline_conf_block_stack.yaml: config for the script (paths,
    batch size, sampling params).
  - Input dataset: /home/yashc/ttt-vla/data/sim/panda_stack_lerobot
    (400 episodes, 79365 frames, 480x480 images).
  - Output dataset: data/sim/panda_stack_augmented_lerobot/

  Usage:

    conda activate roviaug

    # Smoke test (5 episodes -> 10 output episodes):
    python scripts/augment_block_stack.py --conf pipeline_conf_block_stack.yaml \
        --num-episodes 5 --save-comparisons 5

    # Full run (400 episodes -> 800 output episodes):
    python scripts/augment_block_stack.py --conf pipeline_conf_block_stack.yaml

  CLI flags:
    --num-episodes N       Process only first N episodes (smoke testing)
    --num-augmentations N  Override augmented copies per episode (default: 1)
    --save-comparisons N   Save N side-by-side original vs augmented PNGs