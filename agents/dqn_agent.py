import numpy as np
import torch 
import torch.nn as nn
import torch.optim as optim

# Create a replay buffer to store transitions and for random sampling
class ReplayBuffer:
    def __init__(self, capacity):
        self.capacity = capacity
        self.buffer = []
        self.position = 0

    def add(self, state, action, reward, next_state, done):
        """
        Adds a new experience to the buffer
        """
        if len(self.buffer) < self.capacity:
            self.buffer.append(None)

        # Append current SARS tuple to the buffer    
        self.buffer[self.position] = (state, action, reward, next_state, done)
        self.position = (self.position + 1)%(self.capacity) # Creates a circular buffer

    def sample(self, batch_size):
        """
        Randomly sample a batch of experiences from memory.
        """
        batch = np.random.choice(len(self.buffer), batch_size, replace=False)
        states, actions, rewards, next_states, dones = zip(*[self.buffer[idx] for idx in batch])
        return (np.array(states, dtype=np.float32),
                np.array(actions, dtype=np.int64),
                np.array(rewards, dtype=np.float32),
                np.array(next_states, dtype=np.float32),
                np.array(dones, dtype=np.float32))
    
    def __len__(self):
        return len(self.buffer)
    
class QNetwork(nn.Module):
    """
    Neural Network for Q-value approximation.
    Takes state as input and outputs Q-values for each action.
    """
    def __init__(self, state_dim, action_dim):
        super(QNetwork, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, action_dim)     
        )

    def forward(self, x):
        return self.net(x)
    
class DQNAgent:
    """
    This agent interacts with the environment and learns from it
    """
    def __init__(self, state_dim, grid_size, action_dim = 6, lr=1e-3, gamma=0.99, buffer_capacity=10000, batch_size=64, device="cpu"):
        """
        Initialize the DQN agent.
        state_dim: Dimension of state vector.
        action_dim: Number of possible actions.
        lr: Learning rate for optimizer.
        gamma: Discount factor for future rewards.
        buffer_capacity: Capacity of the replay buffer.
        batch_size: Mini-batch size for training.
        device: "cpu" or "cuda" for model computations.
        Docstring Added by ChatGPT
        """
        self.grid_size = grid_size
        self.device = torch.device(device)
        self.gamma = gamma
        self.batch_size = batch_size

        # Create base and target Q-Network
        self.q_network = QNetwork(state_dim, action_dim).to(self.device)
        self.target_network  = QNetwork(state_dim, action_dim).to(self.device) 
        self.target_network.load_state_dict(self.q_network.state_dict())
        self.target_network.eval()

        self.optimizer = optim.Adam(self.q_network.parameters(), lr = lr)
        self.replay_buffer = ReplayBuffer(buffer_capacity)
        self.action_dim = action_dim

        # Control Exploration with epsilon-greedy
        self.epsilon = 1.0
        self.epsilon_min = 0.01
        self.epsilon_decay = 0.9998

    def select_action(self, state):
        """
        Mask out:
         - 'eat' unless baby==choc
         - any move 0–3 that would bump into a wall
        """
        bx, by, cx, cy, mx, my = state.tolist()

        # 1) Build a map of action -> resulting (nx,ny)
        nxt = {}
        nxt[0] = (max(0, bx-1), by)                # up
        nxt[1] = (min(self.grid_size-1, bx+1), by) # down
        nxt[2] = (bx, max(0, by-1))                # left
        nxt[3] = (bx, min(self.grid_size-1, by+1)) # right
        nxt[4] = (bx, by)                          # stay
        nxt[5] = (bx, by)  # eat doesn't move

        # 2) Determine valid actions
        valid = []
        for a, (nx, ny) in nxt.items():
            if a in {0,1,2,3}:
                # only keep moves that actually change position
                if (nx, ny) != (bx, by):
                    valid.append(a)
            elif a == 4:
                valid.append(4)  # stay is always allowed
            elif a == 5:
                # only allow eat when on the chocolate
                if cx >= 0 and (bx,by) == (cx,cy):
                    valid.append(5)

        # 3) Epsilon‐greedy over valid
        if np.random.rand() < self.epsilon:
            return int(np.random.choice(valid))

        # 4) Mask Q-values for exploitation
        state_tensor = torch.tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
        q_values = self.q_network(state_tensor)[0]  # shape: (action_dim,)
        mask = torch.full_like(q_values, float("-inf"))
        mask[valid] = 0.0
        q_masked = q_values + mask
        action = int(torch.argmax(q_masked).item())
        return action
        
    def update(self):
        """
        Sample a batch from replay buffer and perform one step of optimization on the DQN.
        """
        if len(self.replay_buffer) < self.batch_size:
            return  # not enough samples to update
        # Sample a batch
        states, actions, rewards, next_states, dones = self.replay_buffer.sample(self.batch_size)
        # Convert to tensors
        states = torch.tensor(states, dtype=torch.float32, device=self.device)
        actions = torch.tensor(actions, dtype=torch.int64, device=self.device).unsqueeze(1)
        rewards = torch.tensor(rewards, dtype=torch.float32, device=self.device).unsqueeze(1)
        next_states = torch.tensor(next_states, dtype=torch.float32, device=self.device)
        dones = torch.tensor(dones, dtype=torch.float32, device=self.device).unsqueeze(1)

        # Compute Q values
        q_values = self.q_network(states).gather(1, actions) # shape tracker - (batch, 1)
        #print(q_values.shape())

        # Compute target Q values
        with torch.no_grad():
            max_next_q = torch.max(self.target_network(next_states), dim = 1, keepdim = True)[0]
            target_q = rewards + (1 - dones)*self.gamma*max_next_q

        # Compute MSE Loss
        loss = nn.MSELoss()(q_values, target_q)

        # Optimize
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        return loss.item()

    def target_update(self):
        """
        Copy current Q-network weights to target network.
        """
        self.target_network.load_state_dict(self.q_network.state_dict())
    














