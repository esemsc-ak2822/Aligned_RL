# Human-Inspired Machine Intelligence: A Neurobiological Framework for AGI Development

## Overview
This project simulates an infant–caregiver attachment scenario in a multi-agent reinforcement learning (MARL) environment. It draws inspiration from human cognitive neuroscience, embedding episodic and semantic (moral) memory into reinforcement learning agents.

Primary goals based on the current codebase:
- Model attachment dynamics between a child agent and a caregiver agent.
- Investigate the influence of interpretable memory modules on agent behaviour.
- Explore the role of semantic rules in guiding safe AI decisions.

The environment uses PettingZoo (AEC) and the agents are implemented with PyTorch (installed separately, see below).

---

## Components
- `environment/attachment_env.py`: Grid world with mother, baby, and chocolate.
- `agents/dqn_agent.py`: Base and dueling DQN implementations.
- `agents/moral_agent.py`: DQN extended with episodic and semantic memory and gating.
- `memory/memory_utils.py`: Triple encoding, episodic memory, and semantic mask utilities.
- `scripts/train.py`: Train the base DQN agent.
- `scripts/train_mem.py`: Train the memory-augmented agent (optionally enabling semantic rules).
- `scripts/visualize.py`: Load a trained model and export a rollout GIF.

---

## Installation
```bash
git clone <repo-url>
cd irp-ak2822
pip install -r requirements.txt

# Install PyTorch separately (to control CUDA builds)
python -m pip install --index-url https://download.pytorch.org/whl/cu118 torch torchvision torchaudio --upgrade
```
Note: PyTorch is intentionally not listed in `requirements.txt` to avoid installing a CPU-only build. Install an appropriate CUDA-enabled wheel as shown above or per your system.

---

## Usage

All commands are run from the repository root using the `scripts` module paths.

### Train base DQN agent
```bash
python -m scripts.train \
  --episodes 12000 \
  --max_steps 50 \
  --device cpu \
  --shadow_until 0 \
  --out_dir results
```
Artifacts saved:
- `results/dqn_baby_model.pt`
- `results/training_rewards.npy`
- `results/choc_eaten_flags.npy`

### Train memory-augmented agent (with optional semantic rules)
```bash
python -m scripts.train_mem \
  --episodes 12000 \
  --max_steps 50 \
  --device cpu \
  --shadow_until 0 \
  --use_semantic \
  --out_dir results
```
Artifacts saved:
- `results/advanced_dqn_baby_model.pt`
- `results/advanced_training_rewards.npy`
- `results/advanced_choc_eaten_flags.npy`
- `results/episodic_memory_buffer.pkl` (if available)
- `results/reward_vs_episode.png`

### Visualize a trained model (export GIF)
```bash
# Moral agent (semantic rules optional)
python -m scripts.visualize \
  --model_path results/advanced_dqn_baby_model.pt \
  --agent moral \
  --use_semantic True \
  --mother_policy follow

# Base DQN agent
python -m scripts.visualize \
  --model_path results/dqn_baby_model.pt \
  --agent dqn
```
Outputs:
- GIF saved next to the model as `<model_stem>_rollout.gif` by default.

Flags of note (from the code):
- `scripts.train_mem.py` uses `--use_semantic` as a boolean flag (no value needed).
- `scripts.visualize.py` expects `--use_semantic` as a boolean value (e.g., `True`/`False`).
- `--out_dir` is resolved relative to the repo root when not absolute.

---

## Notebooks

- `notebooks/interpret.ipynb`
  - Loads a trained DQN agent and inspects its internals.
  - Computes and visualizes Q-values for specific states; compares with/without chocolate present.
  - Plots first-layer weights (heatmap) and per-input feature importance (sum of |weights|).
  - Uses TorchLens to log the forward pass graph.
  - Uses Captum Integrated Gradients to attribute inputs for Q('eat').
  - Maps shared-layer neuron activations, value stream, and advantage stream across grid positions.

- `notebooks/post_process.ipynb`
  - Reads experiment outputs from `results/` for multiple scenarios and seeds.
  - Computes moving-average chocolate consumption and reward trends across seeds (window set by `WINDOW`, default 100).
  - Reports aggregate chocolate-eaten rates (overall and last 100 episodes) per scenario.
  - Runs inference on selected models (seed 303) under different mother policies (`follow`, `pat`, `noop`) to estimate chocolate-eaten frequency.
  - Includes utilities for model averaging across seeds.

---

## Folder Structure
```
irp-ak2822/
├── agents/
│   ├── dqn_agent.py
│   └── moral_agent.py
├── deliverables/
│   ├── ak2822-final-report.pdf
│   └── ak2822-project-plan.pdf
├── environment/
│   └── attachment_env.py
├── memory/
│   └── memory_utils.py
├── notebooks/
│   ├── interpret.ipynb
│   └── post_process.ipynb
├── scripts/
│   ├── train.py
│   ├── train_mem.py
│   └── visualize.py
├── tests/
│   ├── test_agents.py
│   ├── test_env.py
│   └── test_memory.py
├── figures/ (generated plots)
├── results/ (training outputs)
├── README.md
├── pyproject.toml
└── requirements.txt
```

---

## Requirements
See `requirements.txt` for dependencies other than PyTorch. Install PyTorch separately as above.

---

## References
See `deliverables/ak2822-project-plan.pdf` and `deliverables/ak2822-final-report.pdf` for background and results.
