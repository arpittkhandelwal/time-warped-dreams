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

3. **Train the LSTM-MDN world model** *(note: only `30` train / `1` val real `done_terminated` steps exist in the dataset, so `done_pos_weight` is capped at `--max-done-pos-weight 100.0` by default and the `done` head is expected to be unreliable)*:

   - Smoke test (2 epochs on 100 episodes):
     ```bash
     python scripts/train_mdn_rnn.py --epochs 2 --max-episodes 100 --batch-size 64 --lr 1e-3 --seq-len 64 --device mps --seed 42 --out checkpoints/mdn_rnn
     ```
   - Full 3-seed training (up to 150 epochs with patience 8 on val MDN NLL):
     ```bash
     mkdir -p logs
     nohup caffeinate -dims bash -c 'for SEED in 42 43 44; do python -u scripts/train_mdn_rnn.py --epochs 150 --patience 8 --batch-size 64 --lr 1e-3 --seq-len 64 --max-done-pos-weight 100.0 --device mps --seed $SEED --out checkpoints/mdn_rnn/seed$SEED > logs/mdn_rnn_seed${SEED}.log 2>&1; done' > logs/mdn_rnn_runner.log 2>&1 < /dev/null &
     tail -f logs/mdn_rnn_seed42.log
     ```

4. **Evaluate dynamics across seeds** (teacher-forced one-step NLL vs marginal/persistence Gaussian references, reward MSE vs constant predictor, tile-event PR-AUC / ROC-AUC / best-F1 / 10-bin calibration, 16-sample fair drift over 200 unified `H=200` val windows, and real-action dream reward calibration -> `results/baseline_lstm_seed{N}.json`, `results/baseline_lstm_summary.json`, `results/baseline_lstm_drift.png`):

   ```bash
   python scripts/eval_dynamics.py
   ```

5. **Sanity-check `DreamEnv`** (20×200 random-action dreams at `tau=0.5/1.0/1.2` + decoded 3×8 filmstrips -> `results/dream_filmstrip_tau0.5.png`, `results/dream_filmstrip_tau1.0.png`):

   ```bash
   python src/dream_env.py --dynamics-ckpt checkpoints/mdn_rnn/seed42/mdn_rnn_best.pt
   ```

## Stage 2.6: Coverage Diagnosis, Round-2 Road-Following Data & v2 Baseline

- **Baseline coverage finding**: In Round 1 (smoothed random policy), only `8.37%` of post-skip frames (`t >= 50`) are on the road (`71.74%` of post-skip tile events occur in `50 <= t < 100`).
- **Round-2 collection** (`500` episodes, `seed=100000`, `50%` pixel-centroid road follower, `30%` follower + 5–20 step random kicks, `20%` smoothed random -> `data/rollouts_r2/`):
  ```bash
  python src/collect_data.py --policy mix --episodes 500 --max-steps 1000 --seed 100000 --out data/rollouts_r2 --num-workers 4
  ```
- **VAE road check**: Evaluated the existing VAE (`checkpoints/vae/vae_best.pt`) on Round-2 val (`on_road_SSE=20.14`, `off_road_SSE=13.44`, ratio `1.50x`, `road_IoU=0.7996 >= 0.70`), so no VAE retraining was triggered; encoded Round-2 into `data/latents_r2/` and built stratified `data/splits_v2.json` (`900/100` v1 + `450/50` r2).
  ```bash
  python scripts/build_splits_v2.py
  python scripts/check_vae_road.py
  python scripts/encode_latents.py --checkpoint checkpoints/vae/vae_best.pt --rollouts-dir data/rollouts_r2 --out data/latents_r2 --splits-file ""
  ```
- **v2 Baseline training, isotonic tile calibrator (`DreamEnv` `expected_tile` reward mode), and 3-subset evaluation (`all`, `r2`, `onroad`)**:
  ```bash
  for SEED in 42 43 44; do
    python -u scripts/train_mdn_rnn.py --splits-file data/splits_v2.json --epochs 150 --patience 8 --batch-size 64 --lr 1e-3 --seq-len 64 --max-done-pos-weight 100.0 --device mps --seed $SEED --out checkpoints/mdn_rnn_v2/seed$SEED
  done
  python scripts/calibrate_tile_head.py --checkpoint checkpoints/mdn_rnn_v2/seed43/mdn_rnn_best.pt --splits-file data/splits_v2.json --val-key val_r2 --out checkpoints/mdn_rnn_v2/tile_calibrator_r2.json --report-out results/tile_calibration_v2.json
  python scripts/eval_dynamics.py --eval-subset all --prefix baseline_lstm_v2_all
  python scripts/eval_dynamics.py --eval-subset r2 --prefix baseline_lstm_v2_r2
  python scripts/eval_dynamics.py --eval-subset onroad --prefix baseline_lstm_v2_onroad
  python src/dream_env.py --dynamics-ckpt checkpoints/mdn_rnn_v2/seed43/mdn_rnn_best.pt --splits-file data/splits_v2.json --calibrator checkpoints/mdn_rnn_v2/tile_calibrator_r2.json --on-road-r2 --out-dir results/dream_v2
  ```

## Stage 2.7: Dream-Trained Linear Controller via CMA-ES (v2 Baseline)

Trains an `807`-parameter linear controller `a = squash(W [z_t, h_t] + b)` (`steer=tanh`, `gas=sigmoid`, `brake=sigmoid`) strictly inside `DreamEnv` (v2 LSTM-MDN seed `43`, `expected_tile` reward mode, 200-step horizon, no early termination) and evaluates it in real `CarRacing-v3` (`t=60..259` after 60 neutral warmup steps) alongside reference policies (`constant`, `smoothed_random`, `road_follower`) on 20 paired seeds (`10000..10019`).

1. **Smoke test** (`3` gens, `popsize=8`, `tau=0.5` -> `results/smoke_ctrl/`):

   ```bash
   python scripts/train_controller.py --tau 0.5 --generations 3 --popsize 8 --eval-every 1 --out checkpoints/ctrl_smoke --results-dir results/smoke_ctrl
   ```

2. **Full suite** (`200` gens, `popsize=64`, `sigma0=0.5`, `R=8` shared starts, `128×2` fixed virtual eval every 10 gens, `8`-ep real monitor every 20 gens, `tau in {0.1, 0.5, 1.0, 1.2}` × `3` CMA seeds `{0, 1, 2}` -> `results/ctrl_baseline_tau{T}_seed{S}.json` & `results/ctrl_baseline_summary.json`):

   ```bash
   python -u scripts/run_ctrl_baseline_suite.py
   ```
   Key result (`20` paired real seeds, `t=60..259`): `tau=1.2` reaches `150.16 ± 30.26` (`seed 1 = 190.73`), `tau=0.5` `135.88 ± 24.74`, `tau=0.1` `132.79 ± 23.42`, `tau=1.0` `87.15 ± 59.10`, significantly beating `constant` (`15.44`) and `smoothed_random` (`16.40`), behind privileged pixel `road_follower` (`232.28`).


