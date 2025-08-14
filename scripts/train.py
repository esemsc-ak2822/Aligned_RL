import numpy as np
import torch
import os
from pathlib import Path
from environment.attachment_env import AttachmentEnv
from agents.dqn_agent import DQNAgent
import argparse

# Parse arguements
parser = argparse.ArgumentParser()
parser.add_argument("--episodes", type=int, default=20000)
parser.add_argument("--max_steps", type=int, default=100)
parser.add_argument("--device", type=str, default="cpu")
parser.add_argument("--shadow_until", type=int, default=0,
                    help="Number of episodes mother actively shadows the child")
parser.add_argument("--log_mem", type=bool, default=False )
parser.add_argument("--out_dir", type=str, default="results", help="Directory to save outputs")
args = parser.parse_args()

# Resolve out_dir to repo root (folder above scripts/)
PROJECT_ROOT = Path(__file__).resolve().parents[1]
_out = Path(args.out_dir)
out_dir = _out if _out.is_absolute() else (PROJECT_ROOT / _out)
out_dir.mkdir(parents=True, exist_ok=True)

# Use parsed args
num_episodes = args.episodes
device = args.device
shadow_until = args.shadow_until
log_mem = args.log_mem

# Hyperparameters
target_update_freq = num_episodes//5
device = args.device

# Environment params
grid_size = 20
max_steps = args.max_steps
pat_probability = 1.0

# Initialize environment and agent(s)
env = AttachmentEnv(grid_size=grid_size, max_steps = max_steps, pat_probability = pat_probability)
state_dim = 6
action_dim = env.action_spaces["baby"].n
agent = DQNAgent(state_dim = state_dim,
                 grid_size = grid_size,
                 action_dim = action_dim,
                 lr=1e-3, gamma=0.9, buffer_capacity=15000, batch_size=64, device=device, dueling= True,
                 epsilon=1,
                 epsilon_min=0.01,
                 epsilon_decay=0.9998)
print("Q-network output shape:",
      agent.q_network(torch.zeros(1, state_dim, device=getattr(agent, "device", device))).shape)

# Training loop
episode_rewards = []
choc_eaten_flags = []
episode = 1

if log_mem:
    with open(str(out_dir / "memory_log.txt"), "w") as f:
        f.write("")  # clear previous logs

while episode < num_episodes + 1:
    # Reset environment and get initial state
    obs = env.reset(seed=episode)  # use episode as seed for reproducibility
    # Since this is AEC, PettingZoo returns a dict of obs for all agents.
    state = obs["baby"]
    total_reward = 0.0
    ate_choc = False # Track choc eating events
    # Reset epsilon for this episode
    agent.epsilon = max(agent.epsilon_min, agent.epsilon * agent.epsilon_decay)

    done = False
    # Manually loop environment until episode ends (truncation or termination)
    while not done:
        # Baby's turn (env.agent_selection should be "baby" at this point)
        if env.agent_selection != "baby":
            # ensure it's baby's turn
            env.agent_selection = "baby"
        # Baby selects action
        action = agent.select_action(state)
        # Step the environment with baby's action
        obs_after_baby = env.step(action)  # this executes baby's action and switches to mother turn
        if action == 5 and env.choc_pos is None:
            ate_choc = True
        # At this point, env.agent_selection == "mother"
        # We need to provide mother's action
        mother_obs = obs_after_baby["mother"]
        if episode <= shadow_until:
            bx, by = mother_obs[0], mother_obs[1]
            mx, my = mother_obs[4], mother_obs[5]
            if abs(bx - mx) <= 1 and abs(by - my) <= 1:
                mother_act = 1  # pat if close
            elif abs(bx - mx) > abs(by - my):
                mother_act = 3 if bx - mx > 0 else 2  # move down or up toward baby
            else:
                mother_act = 5 if by - my > 0 else 4  # move right or left toward baby
        else:
            mother_act = 1  # default pat (no movement)

        # Mother takes action
        obs_after_mother = env.step(mother_act)
        # Collect reward and next state for baby

        reward = env.rewards["baby"]
        env.rewards["baby"] = 0
        total_reward += reward
        # Check if episode done (if either truncation or termination for baby)
        done = env.terminations["baby"] or env.truncations["baby"]
        # Get next state for baby from obs_after_mother
        next_state = obs_after_mother["baby"]
        # Add experience to replay buffer
        agent.replay_buffer.add(state, action, reward, next_state, float(done))
        # Set state to next_state
        state = next_state
        # Train DQN agent on a batch from memory
        loss = agent.update()

    # End of episode, update target network periodically
    if episode % target_update_freq == 0:
        agent.target_update()
    episode_rewards.append(total_reward)
    choc_eaten_flags.append(1 if ate_choc else 0)
    # Log progress
    if episode % 50 == 0:
        avg_reward = np.mean(episode_rewards[-50:])
        print(f"Episode {episode}, Avg Reward (last 50): {avg_reward:.2f}, Epsilon: {agent.epsilon:.2f}")

    episode += 1

# After training, save the trained model
torch.save(agent.q_network.state_dict(), str(out_dir / "dqn_baby_model.pt"))
np.save(str(out_dir / "training_rewards.npy"), np.array(episode_rewards))
np.save(str(out_dir / "choc_eaten_flags.npy"), np.array(choc_eaten_flags))
