# Time-Warped Dreams

Research project investigating **Time-Warped Dreams**: replacing the LSTM in the original World Models architecture (Ha & Schmidhuber, 2018) with a **Neural CDE** (Controlled Differential Equation), combined with **ensemble-based uncertainty** to reduce exploitation of learned dream environments.

This repository currently contains the baseline project setup and `CarRacing` rollout data collection pipeline.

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
