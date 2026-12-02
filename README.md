# Time-Warped Dreams

Research project investigating **Time-Warped Dreams**: replacing the LSTM in the original World Models architecture (Ha & Schmidhuber, 2018) with a **Neural CDE** (Controlled Differential Equation), combined with **ensemble-based uncertainty** to reduce exploitation of learned dream environments.

This repository contains the `CarRacing` baseline rollout collection, **Stage 1** (data sanity checks, Conv-VAE training, and latent trajectory encoding), and **Stage 2** (baseline LSTM-MDN world model, evaluation, and `DreamEnv`).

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

## Stage 2: Baseline LSTM-MDN World Model & DreamEnv

1. **Discover active latent dimensions** (`mean KL > 0.05` on val split -> `data/active_dims.json`, `D=12`) and verify `done_terminated` / tile-event reward stats:

   ```bash
   python scripts/find_active_dims.py
   ```

2. **Verify MDN-RNN model & temperature `tau -> 0` unit test** (`312,448` params with `D=12, H=256, K=5` vs. ~422k in Ha & Schmidhuber 2018 with `D=32`):

   ```bash
   python src/models/mdn_rnn.py
   ```

3. **Train the LSTM-MDN world model**:

   - Smoke test (2 epochs on 100 episodes):
     ```bash
     python scripts/train_mdn_rnn.py --epochs 2 --max-episodes 100 --batch-size 64 --lr 1e-3 --seq-len 64 --device mps --seed 42 --out checkpoints/mdn_rnn
     ```
   - Full training (e.g., 25 epochs on all 900 train / 100 val episodes):
     ```bash
     mkdir -p logs
     nohup caffeinate -dims python -u scripts/train_mdn_rnn.py --epochs 25 --batch-size 64 --lr 1e-3 --seq-len 64 --device mps --seed 42 --out checkpoints/mdn_rnn > logs/mdn_rnn_train.log 2>&1 < /dev/null &
     tail -f logs/mdn_rnn_train.log
     ```

4. **Evaluate dynamics** (one-step val NLL, tile-event P/R/F1/AUC, and open-loop rollout drift for `tau=1.0` & `tau=0.5` -> `results/baseline_lstm.json` + `results/open_loop_drift.png`):

   ```bash
   python scripts/eval_dynamics.py
   ```

5. **Sanity-check `DreamEnv`** (20×200 random-action dreams at `tau=0.5/1.0/1.2` + decoded 3×8 filmstrip -> `results/dream_filmstrip.png`):

   ```bash
   python src/dream_env.py
   ```
