# Time-Warped Dreams

Research project investigating **Time-Warped Dreams**: replacing the LSTM in the original World Models architecture (Ha & Schmidhuber, 2018) with a **Neural CDE** (Controlled Differential Equation), combined with **ensemble-based uncertainty** to reduce exploitation of learned dream environments.

This repository contains the `CarRacing` baseline rollout collection and **Stage 1** (data sanity checks, Conv-VAE training, and latent trajectory encoding).

## Setup

Create a Python 3.10 virtual environment and install dependencies:

```bash
python3.10 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

*(If `Box2D` fails to build from source on macOS/Linux, install `swig` first, e.g. `brew install swig`, and re-run `pip install -r requirements.txt`.)*

## Usage

1. **Verify the environment** (creates `CarRacing-v3` or falls back to `v2`, steps through, and saves a sample frame):

   ```bash
   python scripts/check_env.py
   ```

2. **Collect baseline random-policy rollouts** (supports resuming interrupted runs and multiprocessing):

   ```bash
   python src/collect_data.py --episodes 1000 --max-steps 1000 --seed 0 --out data/rollouts --num-workers 4
   ```

3. **Inspect a saved rollout** (renders a 4x4 grid of 16 evenly spaced frames):

   ```bash
   python scripts/inspect_rollouts.py data/rollouts/episode_00000.npz
   ```

## Stage 1: Data Sanity, Conv-VAE & Latent Encoding

1. **Run dataset sanity checks** (lengths, NaN/Inf, rewards, early `dones`, HUD/zoom inspection):

   ```bash
   python scripts/dataset_stats.py
   ```

2. **Generate episode-level train/val splits** (`900` train / `100` val -> `data/splits.json`):

   ```bash
   python src/preprocess.py
   ```

3. **Build the preprocessed frame cache** (crops bottom 12 HUD rows, skips 50 zoom-in frames, resizes to `64x64`, saves `uint8` split memmaps to `data/cache/`; use `--frame-stride 2` to halve disk/epoch time):

   ```bash
   python scripts/build_cache.py --frame-stride 2
   ```

4. **Train the Conv-VAE** (`64x64x3`, `z=32`, ~4.35M params):

   - Smoke test (1 epoch on 50 episodes via lazy `.npz` path):
     ```bash
     python scripts/train_vae.py --epochs 1 --max-episodes 50
     ```
   - Full training from the memmap cache (wrapped in `nohup` + `caffeinate`):
     ```bash
     mkdir -p logs
     nohup caffeinate -dims python -u scripts/train_vae.py --epochs 3 --batch-size 128 --lr 1e-4 --beta 1.0 --seed 42 --device mps --out checkpoints/vae > logs/vae_train.log 2>&1 < /dev/null &
     tail -f logs/vae_train.log
     ```

5. **Encode all 1,000 episodes to latent `(mu, logvar)` trajectories** (plus val-set KL diagnostics and worst-8 reconstruction grid):

   ```bash
   python scripts/encode_latents.py --checkpoint checkpoints/vae/vae_best.pt --out data/latents --worst-out checkpoints/vae/recon_worst_val.png
   ```
