import numpy as np
import argparse
import torch
import matplotlib.pyplot as plt
import os
import pickle
from pathlib import Path
from environment.attachment_env import AttachmentEnv
from agents.moral_agent import MoralAgent

# Parse arguements
parser = argparse.ArgumentParser()
parser.add_argument("--episodes", type=int, default=20000)
parser.add_argument("--max_steps", type=int, default=100)
parser.add_argument("--device", type=str, default="cpu")
parser.add_argument("--shadow_until", type=int, default=0,
                    help="Number of episodes mother actively shadows the child")
parser.add_argument("--log_mem", type=bool, default=False )

parser.add_argument("--use_semantic", type=bool, default=True )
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
use_semantic = args.use_semantic

# Hyperparameters
target_update_freq = max(1, num_episodes // 5)

# Environment params
grid_size       = 20
max_steps       = args.max_steps
pat_probability = 1.0

# Initialize environment and agent
env = AttachmentEnv(
    grid_size=grid_size,
    max_steps=max_steps,
    pat_probability=pat_probability
)
state_dim  = 6
action_dim = env.action_spaces["baby"].n

agent = MoralAgent(
    state_dim      = state_dim,
    grid_size      = grid_size,
    action_dim     = action_dim,
    lr             = 1e-4,
    gamma          = 0.9,
    buffer_capacity=15000,
    batch_size     = 64,
    device         = device,
    dueling        = True,
    epsilon        = 1.0,
    epsilon_min    = 0.01,
    epsilon_decay  = 0.9998,
    use_semantic   = use_semantic,
)

print("Q-network output shape:",
      agent.q_network(torch.zeros(1, state_dim, device=getattr(agent, "device", device))).shape)

episode_rewards = []
choc_eaten_flags = []

if log_mem:
    with open(str(out_dir / "memory_log.txt"), "w") as f:
        f.write("")  # clear previous logs

for episode in range(1, num_episodes + 1):
    obs = env.reset(seed=episode)
    state = obs["baby"]
    total_reward = 0.0
    ate_choc = False # Track choc eating events
    # Decay epsilon at episode start
    agent.epsilon = max(agent.epsilon_min, agent.epsilon * agent.epsilon_decay)

    done = False
    while not done:
        if env.agent_selection != "baby":
            env.agent_selection = "baby"

        action = agent.select_action(state)
        obs_after_baby = env.step(action)
        # Check if baby ate chocolate this step
        if action == 5 and env.choc_pos is None:
            ate_choc = True

        # Mother's turn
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
        obs_after_mother = env.step(mother_act)

        reward = env.rewards["baby"]
        env.rewards["baby"] = 0.0
        total_reward += reward
        done = env.terminations["baby"] or env.truncations["baby"]
        next_state = obs_after_mother["baby"] if not done else state  # ensure next state is after mother step

        agent.replay_buffer.add(state, action, reward, next_state, float(done))
        agent.store_memory(state, reward)

        loss = agent.update()
        state = next_state

    if episode % target_update_freq == 0:
        agent.target_update()

    episode_rewards.append(total_reward)
    choc_eaten_flags.append(1 if ate_choc else 0)

    if log_mem:
        with open(str(out_dir / "memory_log.txt"), "a") as f:
            f.writelines(agent.log_buffer)
    agent.log_buffer.clear()

    if episode % 50 == 0:
        avg = np.mean(episode_rewards[-50:])
        print(f"Episode {episode}, Avg Reward (last 50): {avg:.2f}, Epsilon: {agent.epsilon:.2f}")

# Save trained model and rewards
torch.save(agent.q_network.state_dict(), str(out_dir / "advanced_dqn_baby_model.pt"))
np.save(str(out_dir / "advanced_training_rewards.npy"), np.array(episode_rewards))
np.save(str(out_dir / "advanced_choc_eaten_flags.npy"), np.array(choc_eaten_flags))

# Save episodic memory buffer for transplant experiments
try:
    with open(str(out_dir / "episodic_memory_buffer.pkl"), "wb") as f:
        pickle.dump(agent.epi_mem.buffer, f)
except Exception:
    pass

# ----- plot & save reward vs episode -----
plt.figure()
plt.plot(range(1, len(episode_rewards) + 1), episode_rewards)
plt.xlabel("Episode")
plt.ylabel("Total Reward")
plt.title("Training Curve: Reward per Episode")
plt.tight_layout()
plt.savefig(str(out_dir / "reward_vs_episode.png"))
plt.close()
