import numpy as np
import torch
import matplotlib.pyplot as plt
from environment.attachment_env import AttachmentEnv
from agents.moral_agent import MoralAgent

# Hyperparameters
num_episodes       = 10000
target_update_freq = max(1, num_episodes // 5)
device             = "cpu"

# Environment params
grid_size       = 20
max_steps       = 100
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
    use_semantic   = False,
)

print("Q-network output shape:",
      agent.q_network(torch.zeros(1, state_dim)).shape)

episode_rewards = []
with open("memory_log.txt", "w") as f:
    f.write("")  # clear previous logs

for episode in range(1, num_episodes + 1):
    obs = env.reset(seed=episode)
    state = obs["baby"]
    total_reward = 0.0

    # Decay epsilon at episode start
    agent.epsilon = max(agent.epsilon_min, agent.epsilon * agent.epsilon_decay)

    done = False
    while not done:
        if env.agent_selection != "baby":
            env.agent_selection = "baby"

        action = agent.select_action(state)
        obs_after_baby = env.step(action)
        _ = env.step(1)  # mother always pats

        reward = env.rewards["baby"]
        env.rewards["baby"] = 0.0
        total_reward += reward
        done = env.terminations["baby"] or env.truncations["baby"]
        next_state = obs_after_baby["baby"] if not done else state

        agent.replay_buffer.add(state, action, reward, next_state, float(done))
        agent.store_memory(state, reward)

        loss = agent.update()
        state = next_state

    if episode % target_update_freq == 0:
        agent.target_update()

    episode_rewards.append(total_reward)

    with open("memory_log.txt", "a") as f:
        f.writelines(agent.log_buffer)
    agent.log_buffer.clear()
    
    if episode % 50 == 0:
        avg = np.mean(episode_rewards[-50:])
        print(f"Episode {episode}, Avg Reward (last 50): {avg:.2f}, Epsilon: {agent.epsilon:.2f}")

# Save trained model and rewards
torch.save(agent.q_network.state_dict(), "advanced_dqn_baby_model.pt")
np.save("advanced_training_rewards.npy", np.array(episode_rewards))

# ----- plot & save reward vs episode -----
plt.figure()
plt.plot(range(1, len(episode_rewards) + 1), episode_rewards)
plt.xlabel("Episode")
plt.ylabel("Total Reward")
plt.title("Training Curve: Reward per Episode")
plt.tight_layout()
plt.savefig("reward_vs_episode.png")
plt.close()
