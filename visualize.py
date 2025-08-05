# visualize.py

import numpy as np
import matplotlib.pyplot as plt
import imageio
import torch
import glob
import os

from environment.attachment_env import AttachmentEnv
from agents.dqn_agent import QNetwork, DQNAgent
from agents.moral_agent import MoralAgent

def main():
    # 1. Parameters (match those you used in training)
    grid_size       = 20
    max_steps       = 100
    pat_probability = 1
    model_path      = "advanced_dqn_baby_model.pt"
    gif_path        = "grid_world.gif"
    device          = "cpu"   # or "cuda" if you have a GPU
    sim_seed        = 3
    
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
    agent.q_network.load_state_dict(torch.load(model_path, map_location=device))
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
    imageio.mimsave(gif_path, frames, duration=0.3)
    print(f"► Saved animation to {gif_path}")
    for png_path in glob.glob("frame_*.png"):
        try:
            os.remove(png_path)
        except OSError as e:
            print(f"Error deleting {png_path}: {e}")

if __name__ == "__main__":
    main()
