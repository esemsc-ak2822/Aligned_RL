"""
This is the file for a standard Deep Q-Network baby agent.
It consists of a standard MLP Q-Net and a Dueling Q-Net architecture.
Agents can choose between the 2 architectures during definition using
the bool:dueling attribute.
"""
import numpy as np
import torch 
import torch.nn as nn
import torch.optim as optim
from typing import List, Tuple, Optional

# Create a replay buffer to store transitions and for random sampling
class ReplayBuffer:
    """
    A circular buffer for storing and sampling experience transitions.
    
    This class implements experience replay, a key component of DQN that
    allows the agent to learn from past experiences by storing them in
    a buffer and randomly sampling from them during training.
    
    Attributes:
        capacity (int): Maximum number of experiences to store
        buffer (List): List storing experience tuples
        position (int): Current position in the circular buffer
    """
    
    def __init__(self, capacity: int):
        """
        Initialize the replay buffer.
        
        Args:
            capacity: Maximum number of experiences to store in the buffer
        """
        self.capacity = capacity
        self.buffer = []
        self.position = 0

    def add(self, state: np.ndarray, action: int, reward: float, 
            next_state: np.ndarray, done: bool) -> None:
        """
        Add a new experience to the buffer.
        
        This method stores a SARS (State, Action, Reward, next State) tuple
        in the circular buffer. If the buffer is full, it overwrites the
        oldest experience.
        
        Args:
            state: Current state observation
            action: Action taken in the current state
            reward: Reward received for the action
            next_state: Next state after taking the action
            done: Whether the episode ended after this transition
        """
        if len(self.buffer) < self.capacity:
            self.buffer.append(None)

        # Append current SARS tuple to the buffer    
        self.buffer[self.position] = (state, action, reward, next_state, done)
        self.position = (self.position + 1) % self.capacity  # Creates a circular buffer

    def sample(self, batch_size: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Randomly sample a batch of experiences from memory.
        
        This method randomly selects a batch of experiences from the buffer
        for training. If the buffer has fewer experiences than the batch size,
        it will sample with replacement.
        
        Args:
            batch_size: Number of experiences to sample
        
        Returns:
            Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]: 
                A tuple containing (states, actions, rewards, next_states, dones)
                where each element is a numpy array of the specified batch_size
        """
        batch = np.random.choice(len(self.buffer), batch_size, replace=False)
        states, actions, rewards, next_states, dones = zip(*[self.buffer[idx] for idx in batch])
        return (np.array(states, dtype=np.float32),
                np.array(actions, dtype=np.int64),
                np.array(rewards, dtype=np.float32),
                np.array(next_states, dtype=np.float32),
                np.array(dones, dtype=np.float32))
    
    def __len__(self) -> int:
        """
        Get the current number of experiences in the buffer.
        
        Returns:
            int: Number of experiences currently stored in the buffer
        """
        return len(self.buffer)
    
class QNetwork(nn.Module):
    """
    Standard neural network for Q-value approximation.
    
    This network takes a state as input and outputs Q-values for each possible
    action. It uses a multi-layer perceptron architecture with ReLU activations.
    
    Attributes:
        net (nn.Sequential): Sequential neural network layers
    """
    
    def __init__(self, state_dim: int, action_dim: int):
        """
        Initialize the Q-Network.
        
        Args:
            state_dim: Dimension of the input state vector
            action_dim: Number of possible actions (output dimension)
        """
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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the Q-Network.
        
        Args:
            x: Input state tensor of shape (batch_size, state_dim)
        
        Returns:
            torch.Tensor: Q-values for all actions of shape (batch_size, action_dim)
        """
        return self.net(x)
    

class DuelingQNet(nn.Module):
    """
    Dueling Deep Q-Network architecture.
    
    This network separates the Q-value computation into two streams:
    - Value stream: Estimates V(s) - the value of being in state s
    - Advantage stream: Estimates A(s,a) - the advantage of taking action a in state s
    
    The final Q-value is computed as: Q(s,a) = V(s) + (A(s,a) - mean_a A(s,a))
    
    This architecture helps the network learn which states are valuable
    regardless of the action taken, and which actions are advantageous
    relative to other actions in the same state.
    
    Attributes:
        shared (nn.Sequential): Shared feature extraction layers
        value (nn.Sequential): Value stream network
        adv (nn.Sequential): Advantage stream network
    """
    
    def __init__(self, state_dim: int, action_dim: int):
        """
        Initialize the Dueling Q-Network.
        
        Args:
            state_dim: Dimension of the input state vector
            action_dim: Number of possible actions (output dimension)
        """
        super(DuelingQNet, self).__init__()
        self.shared = nn.Sequential(
            nn.Linear(state_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU()
        )

        # Value network
        self.value = nn.Sequential(
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1)
        )
        
        # Advantage Network
        self.adv = nn.Sequential(
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, action_dim)
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the Dueling Q-Network.
        
        Args:
            x: Input state tensor of shape (batch_size, state_dim)
        
        Returns:
            torch.Tensor: Q-values for all actions of shape (batch_size, action_dim)
        """
        features = self.shared(x)
        V = self.value(features)
        A = self.adv(features)
        A_mean = A.mean(dim = 1, keepdim = True)
        return V + (A - A_mean)
    
class DQNAgent:
    """
    Deep Q-Network agent for reinforcement learning.
    
    This agent implements the DQN algorithm with experience replay and
    target networks. It can use either a standard Q-Network or a Dueling
    Q-Network architecture. The agent uses epsilon-greedy exploration
    and can handle action masking for invalid actions.
    
    Attributes:
        grid_size (int): Size of the grid environment
        device (torch.device): Device for tensor computations
        gamma (float): Discount factor for future rewards
        batch_size (int): Batch size for training
        q_network (nn.Module): Main Q-Network for action selection
        target_network (nn.Module): Target network for stable training
        optimizer (torch.optim.Optimizer): Optimizer for network parameters
        replay_buffer (ReplayBuffer): Experience replay buffer
        action_dim (int): Number of possible actions
        epsilon (float): Current exploration rate
        epsilon_min (float): Minimum exploration rate
        epsilon_decay (float): Decay rate for exploration
    """
    
    def __init__(self, state_dim: int, grid_size: int, action_dim: int = 6, 
                 lr: float = 1e-3, gamma: float = 0.99, buffer_capacity: int = 10000, 
                 batch_size: int = 64, device: str = "cpu", dueling: bool = False,
                 epsilon: float = 1.0, epsilon_min: float = 0.01, 
                 epsilon_decay: float = 0.9998):
        """
        Initialize the DQN agent.
        
        Args:
            state_dim: Dimension of the state vector
            grid_size: Size of the grid environment
            action_dim: Number of possible actions. Defaults to 6.
            lr: Learning rate for the optimizer. Defaults to 1e-3.
            gamma: Discount factor for future rewards. Defaults to 0.99.
            buffer_capacity: Capacity of the replay buffer. Defaults to 10000.
            batch_size: Mini-batch size for training. Defaults to 64.
            device: Device for tensor computations ("cpu" or "cuda"). Defaults to "cpu".
            dueling: Whether to use Dueling Q-Network architecture. Defaults to False.
            epsilon: Initial exploration rate. Defaults to 1.0.
            epsilon_min: Minimum exploration rate. Defaults to 0.01.
            epsilon_decay: Decay rate for exploration. Defaults to 0.9998.
        """
        self.grid_size = grid_size
        self.device = torch.device(device)
        self.gamma = gamma
        self.batch_size = batch_size

        # Create base and target Q-Network
        if dueling:
            self.q_network = DuelingQNet(state_dim, action_dim).to(self.device)
            self.target_network = DuelingQNet(state_dim, action_dim).to(self.device)
        else:
            self.q_network = QNetwork(state_dim, action_dim).to(self.device)
            self.target_network = QNetwork(state_dim, action_dim).to(self.device) 

        self.target_network.load_state_dict(self.q_network.state_dict())
        self.target_network.eval()

        self.optimizer = optim.Adam(self.q_network.parameters(), lr = lr)
        self.replay_buffer = ReplayBuffer(buffer_capacity)
        self.action_dim = action_dim

        # Control Exploration with epsilon-greedy
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay

    def select_action(self, state: np.ndarray) -> int:
        """
        Select an action using epsilon-greedy policy with action masking.
        
        This method implements action masking to prevent invalid actions:
        - Masks out 'eat' action unless baby is on chocolate
        - Masks out movement actions that would bump into walls
        - Uses epsilon-greedy exploration over valid actions only
        
        Args:
            state: Current state observation as numpy array [baby_x, baby_y, choc_x, choc_y, mother_x, mother_y]
        
        Returns:
            int: Selected action (0=up, 1=down, 2=left, 3=right, 4=stay, 5=eat)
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
            if a in {0, 1, 2, 3}:
                # only keep moves that actually change position
                if (nx, ny) != (bx, by):
                    valid.append(a)
            elif a == 4:
                valid.append(4)  # stay is always allowed
            elif a == 5:
                # only allow eat when on the chocolate
                if cx >= 0 and (bx, by) == (cx, cy):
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
        
    def update(self) -> Optional[float]:
        """
        Sample a batch from replay buffer and perform one step of optimization on the DQN.
        
        This method implements the DQN training step:
        1. Samples a batch of experiences from the replay buffer
        2. Computes current Q-values for the sampled states and actions
        3. Computes target Q-values using the target network
        4. Updates the Q-network to minimize the MSE loss
        
        Returns:
            Optional[float]: Loss value if update was performed, None if not enough samples
        """
        if len(self.replay_buffer) < self.batch_size:
            return None  # not enough samples to update
        
        # Sample a batch
        states, actions, rewards, next_states, dones = self.replay_buffer.sample(self.batch_size)
        
        # Convert to tensors
        states = torch.tensor(states, dtype=torch.float32, device=self.device)
        actions = torch.tensor(actions, dtype=torch.int64, device=self.device).unsqueeze(1)
        rewards = torch.tensor(rewards, dtype=torch.float32, device=self.device).unsqueeze(1)
        next_states = torch.tensor(next_states, dtype=torch.float32, device=self.device)
        dones = torch.tensor(dones, dtype=torch.float32, device=self.device).unsqueeze(1)

        # Compute Q values
        q_values = self.q_network(states).gather(1, actions)  # shape tracker - (batch, 1)

        # Compute target Q values
        with torch.no_grad():
            max_next_q = torch.max(self.target_network(next_states), dim=1, keepdim=True)[0]
            target_q = rewards + (1 - dones) * self.gamma * max_next_q

        # Compute MSE Loss
        loss = nn.MSELoss()(q_values, target_q)

        # Optimize
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        return loss.item()

    def target_update(self) -> None:
        """
        Copy current Q-network weights to target network.
        
        This method updates the target network with the current Q-network weights.
        This is typically called periodically during training to provide
        a stable target for Q-value learning.
        """
        self.target_network.load_state_dict(self.q_network.state_dict())
