# Human-Inspired Machine Intelligence: A Neurobiological Framework for AGI Development

## Overview
This project simulates an infant–caregiver attachment scenario in a multi-agent reinforcement learning (MARL) environment. It draws inspiration from human cognitive neuroscience, embedding **episodic memory** and **semantic (moral) memory** into reinforcement learning agents.

The primary goals are:
1. Model attachment dynamics between a child agent and a caregiver agent.
2. Investigate the influence of interpretable memory modules on agent behaviour.
3. Explore the role of hard-coded semantic rules in guiding safe AI decisions.

The environment uses **PettingZoo** for MARL and **PyTorch** for implementing Deep Q-Network (DQN) agents.

---

## Features
- **Attachment Environment** (`attachment_env.py`): A grid-based world with mother, child, and chocolate objects.
- **Base DQN Agent** (`dqn_agent.py`): Implements standard and dueling DQN architectures.
- **Moral Agent** (`moral_agent.py`): Augmented with episodic and semantic memory for interpretable decision-making.
- **Memory Utilities** (`memory_utils.py`): Tools for storing, querying, and interpreting episodic memory.
- **Training Scripts**:
  - `train.py`: Train a base DQN agent.
  - `train_mem.py`: Train a memory-augmented agent.
- **Visualization** (`visualize.py`): Plots and heatmaps for interpretability.

---

## Installation
```bash
git clone <repo-url>
cd irp-ak2822
pip install -r requirements.txt
python -m pip install --index-url https://download.pytorch.org/whl/cu118 torch torchvision torchaudio --upgrade
```
Note that the last line is to install a cuda supported pytorch.

---

## Usage

### Training a base agent
```bash
python train.py --episodes 1000 --max_steps 200
```

### Training a moral agent
```bash
python train_mem.py --episodes 1000 --max_steps 200 --use_semantic True
```

### Visualizing agent behaviour
```bash
python visualize.py --model_path models/memory_agent.pt
```

---

## Folder Structure
```
root/
├── agents/
│   ├── dqn_agent.py
│   ├── moral_agent.py
├── environment/
│   └── attachment_env.py
├── memory/
│   └── memory_utils.py
├── scripts/
│   ├── train.py
│   ├── train_mem.py
│   ├── visualize.py
├── models/
│   ├── base_agent.pt
│   ├── memory_agent.pt
├── tests/
│   ├── test_env.py
│   ├── test_agents.py
│   ├── test_memory.py
├── README.md
├── requirements.txt
└── config.ini  (optional – parameters)
```

---

## Requirements
See `requirements.txt` for full dependencies.

---

## References
This work builds on research in reinforcement learning, cognitive neuroscience, and interpretable AI.  
See `ak2822-project-plan.pdf` for detailed literature review.
