# visualize.py

import numpy as np
import matplotlib.pyplot as plt
import imageio
import torch
import glob
import os
import argparse
from pathlib import Path

from environment.attachment_env import AttachmentEnv
from agents.dqn_agent import DQNAgent
from agents.moral_agent import MoralAgent

def main():
    # CLI (keeps defaults matching the original inline values)
    parser = argparse.ArgumentParser()
    parser.add_argument("--grid_size", type=int, default=20)
    parser.add_argument("--max_steps", type=int, default=100)
    parser.add_argument("--pat_probability", type=float, default=1.0)
    parser.add_argument("--model_path", type=str, default="results/advanced_dqn_baby_model.pt")
    parser.add_argument("--gif_path", type=str, default="results/grid_world.gif")
    parser.add_argument("--device", type=str, default="cpu")   # or "cuda" if you have a GPU
    parser.add_argument("--seed", type=int, default=3)
    args = parser.parse_args()

    # 1. Parameters (match those you used in training)
    grid_size       = args.grid_size
    max_steps       = args.max_steps
    pat_probability = args.pat_probability
    model_path      = args.model_path
    gif_path        = args.gif_path
    device          = args.device
    sim_seed        = args.seed

    # Resolve paths relative to repo root (folder above scripts/)
    PROJECT_ROOT = Path(__file__).resolve().parents[1]
    model_path = Path(model_path)
    gif_path = Path(gif_path)
    if not model_path.is_absolute():
        model_path = PROJECT_ROOT / model_path
    if not gif_path.is_absolute():
        gif_path = PROJECT_ROOT / gif_path
    gif_path.parent.mkdir(parents=True, exist_ok=True)

    # 2. Initialize env & load model
    env = AttachmentEnv(
        grid_size=grid_size,
        max_steps=max_steps,
        pat_probability=pat_probability,
        seed = sim_seed
    )
    state_dim  = 6
    action_dim = env.action_space("baby").n
    agent = MoralAgent(state_dim, grid_size, action_dim, lr=1e-3, gamma=0.99, buffer_capacity=10000, batch_size=64, device=device, dueling=True, use_semantic=False)
    # Load your trained weights into the agent’s online network
    agent.q_network.load_state_dict(torch.load(str(model_path), map_location=device))
    agent.target_network.load_state_dict(agent.q_network.state_dict())
    agent.q_network.eval()
    agent.target_network.eval()
    # Purely greedy for visualization
    agent.epsilon = 0
    
    # 3. Roll out one episode (greedy policy, ε=0)
    positions = []
    obs = env.reset(seed = sim_seed)
    state = obs["baby"]
    done = False
    
    while not done:
        # Baby's turn
        env.agent_selection = "baby"

        # Use the agent’s masked, greedy policy:
        action = agent.select_action(state)
        print(f"Step {len(positions)}: state={state}, action={action}")   
        env.step(action)
        
        # Mother's turn (action=1 triggers internal pat‐stochasticity)
        env.step(1)
        
        # Record positions
        bx, by = env.baby_pos
        print(f"→ New baby_pos = ({bx},{by})\n")
        mx, my = env.mother_pos
        if env.choc_pos is None:
            cx, cy = -1, -1
        else:
            cx, cy = env.choc_pos
        positions.append((bx, by, mx, my, cx, cy))
        
        done = env.terminations["baby"] or env.truncations["baby"]
        state = env.observe("baby")
    
    # 4. Render frames & save to disk
    frame_files = []
    for idx, (bx, by, mx, my, cx, cy) in enumerate(positions):
        # Create blank white grid
        grid = np.ones((grid_size, grid_size, 3), dtype=np.uint8) * 255
        grid[bx, by] = [0,   0,   255]  # baby = blue
        grid[mx, my] = [255, 0,     0]  # mother = red
        if 0 <= cx < grid_size and 0 <= cy < grid_size:
            grid[cx, cy] = [0, 255, 0]  # chocolate = green when it exists
        
        plt.figure(figsize=(4,4), dpi=80)
        plt.imshow(grid)
        plt.title(f"Step {idx+1}")
        plt.axis('off')
        fname = f"frame_{idx:03d}.png"
        plt.savefig(fname, bbox_inches='tight')
        plt.close()
        frame_files.append(fname)
    
    # 5. Stitch into a GIF
    frames = [imageio.imread(f) for f in frame_files]
    imageio.mimsave(str(gif_path), frames, duration=0.3)
    print(f"► Saved animation to {gif_path}")
    for png_path in glob.glob("frame_*.png"):
        try:
            os.remove(png_path)
        except OSError as e:
            print(f"Error deleting {png_path}: {e}")

if __name__ == "__main__":
    main()
