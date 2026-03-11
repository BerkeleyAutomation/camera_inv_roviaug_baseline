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
  2. When you’re back, run a small end-to-end smoke job on a tiny dataset
     split with --mods view_augmentation.