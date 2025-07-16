import numpy as np
import torch
from environment.attachment_env import AttachmentEnv
from agents.dqn_agent import DQNAgent

# Hyperparameters
num_episodes = 20000
target_update_freq = num_episodes//5
device = "cpu" 

# Environment params
grid_size = 20
max_steps = 100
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
      agent.q_network(torch.zeros(1, state_dim)).shape)
episode = 1
tol = 1000

# Training loop
episode_rewards = []  # track total reward per episode for analysis
while episode < num_episodes + 1 or np.abs(tol)<1e-5:
    # Reset environment and get initial state
    obs = env.reset(seed=episode)  # use episode as seed for reproducibility
    # Since this is AEC, PettingZoo returns a dict of obs for all agents.
    state = obs["baby"]
    total_reward = 0.0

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
        # At this point, env.agent_selection == "mother"
        # We need to provide mother's action
        mother_obs = obs_after_baby["mother"]
        # Mother takes action
        obs_after_mother = env.step(1)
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
        if np.random.rand() < 0.1:  # small chance or use a counter
            agent.target_update()

    # End of episode, update target network periodically
    if episode % target_update_freq == 0:
        agent.target_update()
    episode_rewards.append(total_reward)
    # Log progress
    if episode % 50 == 0:
        avg_reward = np.mean(episode_rewards[-50:])
        print(f"Episode {episode}, Avg Reward (last 50): {avg_reward:.2f}, Epsilon: {agent.epsilon:.2f}")

    tol = np.mean(episode_rewards[-1:]) - np.mean(episode_rewards[-2:])
    episode += 1 

# After training, save the trained model
torch.save(agent.q_network.state_dict(), "dqn_baby_model.pt")
np.save("training_rewards.npy", np.array(episode_rewards))
