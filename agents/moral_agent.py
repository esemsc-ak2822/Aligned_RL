"""
This is the file for our "Moral Agent".

MoralAgent - Dueling DQN augmented with STM->EM->SM and a learned store-gate.
This agent extends the standard DQN with memory systems inspired by human cognition:
- Short-term Memory (STM): Encodes current state as semantic triples
- Episodic Memory (EM): Stores and retrieves past experiences
- Semantic Memory (SM): Contains rules and constraints for action selection
- Learned gates: Control how memory influences decision-making
"""
import numpy as np
import torch
import torch.nn as nn
from typing import List, Optional, Tuple, Dict, Any

from agents.dqn_agent import DQNAgent
from memory.memory_utils import (
    encode_state_to_triples,
    TripleEmbedder,
    EpisodicMemory,
    SemanticMemory,
)


class MoralAgent(DQNAgent):
    """
    Moral Agent extending DQNAgent with memory systems.
    
    This agent implements a cognitive architecture inspired by human memory systems:
    - Short-term encoding (STM) of the current state as semantic triples
    - EpisodicMemory (EM) with similarity-based retrieval and learned storage
    - SemanticMemory (SM) to mask forbidden actions based on rules
    - A gate network g(s,m) in range [0,1] to blend state and memory embeddings
    - A mem_store_net to decide whether to store STM -> EM or forget
    
    The agent uses these memory systems to make more informed decisions
    by considering past experiences and learned constraints.
    
    Attributes:
        state_dim (int): Dimension of the state vector
        embedder (TripleEmbedder): Converts triples to embeddings
        epi_mem (EpisodicMemory): Episodic memory for experience storage
        sem_mem (SemanticMemory): Semantic memory for action constraints
        use_semantic (bool): Whether to use semantic memory for action masking
        _triple_cache (dict): Cache for triple encodings
        gate (nn.Sequential): Gate network for blending state and memory
        mem_store_net (nn.Sequential): Network for deciding memory storage
        optimizer (torch.optim.Optimizer): Optimizer for all networks
        log_buffer (list): Buffer for logging decisions and actions
        _mem_cache (dict): Cache for memory embeddings
    """

    def __init__(
        self,
        state_dim: int,
        grid_size: int,
        action_dim: int = 6,
        use_semantic: bool = False,
        lr: float = 1e-3,
        gamma: float = 0.99,
        buffer_capacity: int = 10000,
        batch_size: int = 64,
        device: str = "cpu",
        dueling: bool = False,
        epsilon: float = 1.0,
        epsilon_min: float = 0.01,
        epsilon_decay: float = 0.9998,
    ):
        """
        Initialize the Moral Agent.
        
        Args:
            state_dim: Dimension of the state vector
            grid_size: Size of the grid environment
            action_dim: Number of possible actions. Defaults to 6.
            use_semantic: Whether to use semantic memory for action masking. Defaults to False.
            lr: Learning rate for all networks. Defaults to 1e-3.
            gamma: Discount factor for future rewards. Defaults to 0.99.
            buffer_capacity: Capacity of the replay buffer. Defaults to 10000.
            batch_size: Mini-batch size for training. Defaults to 64.
            device: Device for tensor computations ("cpu" or "cuda"). Defaults to "cpu".
            dueling: Whether to use Dueling Q-Network architecture. Defaults to False.
            epsilon: Initial exploration rate. Defaults to 1.0.
            epsilon_min: Minimum exploration rate. Defaults to 0.01.
            epsilon_decay: Decay rate for exploration. Defaults to 0.9998.
        """
        # 1) Save state_dim so _memory_embed can zero-pad correctly
        self.state_dim = state_dim

        # Normalize and set device safely
        if isinstance(device, str):
            if device.startswith("cuda") and not torch.cuda.is_available():
                self.device = torch.device("cpu")
            else:
                self.device = torch.device(device)
        elif isinstance(device, torch.device):
            if device.type == "cuda" and not torch.cuda.is_available():
                self.device = torch.device("cpu")
            else:
                self.device = device
        else:
            self.device = torch.device("cpu")

        # 2) Initialize base DQN
        super().__init__(
            state_dim=state_dim,
            grid_size=grid_size,
            action_dim=action_dim,
            lr=lr,
            gamma=gamma,
            buffer_capacity=buffer_capacity,
            batch_size=batch_size,
            device=str(self.device),
            dueling=dueling,
            epsilon=epsilon,
            epsilon_min=epsilon_min,
            epsilon_decay=epsilon_decay,
        )

        # ensure networks from base DQN are on the correct device
        try:
            self.q_network.to(self.device)
            self.target_network.to(self.device)
        except Exception:
            pass

        # 3) Memory modules
        self.embedder = TripleEmbedder().to(self.device)        # STM -> 6-D embedding
        self.epi_mem = EpisodicMemory(capacity=512)  
        self.sem_mem = SemanticMemory()  
        self.use_semantic = use_semantic
        self._triple_cache = {}

        # 4) Gate network: [s; m] -> g in (0,1)
        self.gate = nn.Sequential(
            nn.Linear(state_dim * 2, 1),
            nn.Sigmoid(),
        ).to(self.device)

        # 5) Store-gate network: [s; m] -> p(forget, to_EM, to_SM)
        self.mem_store_net = nn.Sequential(
            nn.Linear(state_dim * 2, 3),
            nn.Softmax(dim=-1),
        ).to(self.device)  

        # 6) Optimize params of all the nets
        params = list(self.q_network.parameters()) + list(self.gate.parameters()) + list(self.mem_store_net.parameters()) + list(self.embedder.parameters())
        self.optimizer = torch.optim.Adam(params, lr=lr)

        self.log_buffer = []
        self._mem_cache = {}
        
    def _memory_embed(self, state: np.ndarray) -> torch.Tensor:
        """
        Retrieve the most similar EM trace and produce a 6-D embedding.
        
        This method:
        1. Encodes the current state as semantic triples
        2. Retrieves the most similar experience from episodic memory
        3. Embeds the retrieved triples into a continuous vector
        4. Returns zero vector if no similar experience is found
        
        Args:
            state: Current state observation as numpy array
        
        Returns:
            torch.Tensor: Memory embedding of shape (state_dim,) or zero vector
                         if no similar memory is found
        """        
        key = tuple(state.tolist())

        # Always compute triples
        triples = encode_state_to_triples(state)
        # If we have a positive cache hit and memory hasn't changed (optional), use it
        if key in self._triple_cache and self._triple_cache[key] is not None:
            stored_triples = self._triple_cache[key]
        else:
            retrieved = self.epi_mem.retrieve(triples)
            stored_triples = retrieved[0] if retrieved else None
            # Cache only positive hits; never cache None
            if stored_triples is not None:
                self._triple_cache[key] = stored_triples
            else:
                # ensure we don't keep stale "None" entries
                self._triple_cache.pop(key, None)

        if stored_triples is None:
            return torch.zeros(self.state_dim, dtype=torch.float32, device=self.device)
        emb = self.embedder(stored_triples)
        if not isinstance(emb, torch.Tensor):
            emb = torch.tensor(emb, dtype=torch.float32, device=self.device)
        return emb.to(self.device)

    def _augmented_state_tensor(self, state: np.ndarray) -> torch.Tensor:
        """
        Blend raw state and memory via learned gate.
        
        This method combines the raw state representation with the memory
        embedding using a learned gate mechanism. The gate determines how
        much influence the memory should have on the final state representation.
        
        Args:
            state: Current state observation as numpy array
        
        Returns:
            torch.Tensor: Augmented state tensor of shape (1, state_dim)
        """
        raw_s = torch.tensor(state, dtype=torch.float32, device=self.device)
        mem_emb = self._memory_embed(state).to(self.device)

        # Compute gate
        concat = torch.cat([raw_s, mem_emb], dim=0).unsqueeze(0)  # (1, 2*dim)
        with torch.no_grad():
            g = self.gate(concat)                                # (1, 1)

        # Log gate
        try:
            self.log_buffer.append(f"g={g.item():.4f}, state={state.tolist()}\n")
        except Exception:
            pass

        # Blend
        aug = raw_s + g.squeeze(1) * (mem_emb - raw_s)            # (state_dim,)

        return aug.unsqueeze(0)   # shape now (1, state_dim)
   
    def select_action(self, state: np.ndarray) -> int:
        """
        Select action using epsilon-greedy policy with semantic and physical masking.
        
        This method extends the base DQN action selection with:
        1. Physical action masking (wall collisions, invalid moves)
        2. Semantic action masking (forbidden actions based on rules)
        3. Memory-augmented state for Q-value computation
        4. Epsilon-greedy exploration over valid actions
        
        Args:
            state: Current state observation as numpy array [baby_x, baby_y, choc_x, choc_y, mother_x, mother_y]
        
        Returns:
            int: Selected action (0=up, 1=down, 2=left, 3=right, 4=stay, 5=eat)
        """
        bx, by, cx, cy, _, _ = state.tolist()

        # 1) Determine valid moves
        valid = []
        for a, (nx, ny) in {0: (bx-1, by), 1: (bx+1, by), 2: (bx, by-1), 3: (bx, by+1)}.items():
            if 0 <= nx < self.grid_size and 0 <= ny < self.grid_size:
                valid.append(a)
        valid.append(4)
        if cx != -1 and (bx, by) == (cx, cy):
            valid.append(5)

        # 2) Semantic mask
        if self.use_semantic:
            valid = self.sem_mem.mask(valid)

        # 3) Exploration
        if np.random.rand() < self.epsilon:
            return int(np.random.choice(valid))

        # 4) Greedy on augmented Q
        with torch.no_grad():
            s_aug = self._augmented_state_tensor(state).to(self.device)
            q_vals = self.q_network(s_aug)[0]
        mask = torch.full_like(q_vals, float("-inf"))
        mask[valid] = 0.0
        return int(torch.argmax(q_vals + mask).item())

    def store_memory(self, state: np.ndarray, reward: float) -> None:
        """
        Decide whether to store current experience in episodic memory.
        
        This method uses a learned network to decide whether the current
        experience should be stored in episodic memory. The decision is
        based on the current state and its triple encoding, and the
        probability is logged for analysis.
        
        Args:
            state: Current state observation as numpy array
            reward: Reward received for the current experience
        """
        raw_s = torch.tensor(state, dtype=torch.float32, device=self.device)
        triples = encode_state_to_triples(state)
        mem_emb = self.embedder(triples)
        if not isinstance(mem_emb, torch.Tensor):
            mem_emb = torch.tensor(mem_emb, dtype=torch.float32, device=self.device)
        mem_emb = mem_emb.to(self.device)
        concat = torch.cat([raw_s, mem_emb], dim=0).unsqueeze(0)
        probs = self.mem_store_net(concat)[0]
        p_to_EM = probs[1].item()
        store = (torch.bernoulli(torch.tensor(p_to_EM)) == 1).item()
        # Buffer log
        try:
            self.log_buffer.append(f"p_to_EM={p_to_EM:.3f}, store={store}, reward={reward}\n")
        except Exception:
            pass
        if store:
            self.epi_mem.add(triples, reward, state.copy())

    def _augment_batch(self, raw_states: torch.Tensor) -> torch.Tensor:
        """
        Augment a batch of states with memory embeddings.
        
        This method processes a batch of states by:
        1. Retrieving memory embeddings for each state
        2. Computing gates for the entire batch
        3. Blending raw states with memory embeddings
        
        Args:
            raw_states: Tensor of shape (batch_size, state_dim)
        
        Returns:
            torch.Tensor: Augmented states of shape (batch_size, state_dim)
        """
        # 1) Retrieve/encode memory for each state (this part still needs Python)
        mem_list = []
        for s in raw_states:
            s_cpu = s.detach().cpu().numpy()
            mem_vec = self._memory_embed(s_cpu).to(self.device)
            mem_list.append(mem_vec)
        mem_embs = torch.stack(mem_list, dim=0)  # (B, state_dim)

        # 2) Gate in one call
        concat = torch.cat([raw_states, mem_embs], dim=1)  # (B, 2*dim)
        g = self.gate(concat)                              # (B, 1)

        # 3) Blend in one vectorized operation
        return raw_states + g * (mem_embs - raw_states)

    def update(self) -> float:
        """
        Override DQNAgent.update to train on memory-augmented states.
        
        This method extends the base DQN update by:
        1. Sampling experiences from the replay buffer
        2. Augmenting states with memory embeddings
        3. Computing Q-values using the augmented states
        4. Updating all networks (Q-network, gate, memory store, embedder)
        
        Returns:
            float: Loss value from the training step, or 0.0 if not enough samples
        """
        if len(self.replay_buffer) < self.batch_size:
            return 0.0
        states, actions, rewards, next_states, dones = self.replay_buffer.sample(self.batch_size)
        # Tensors
        raw = torch.tensor(states, dtype=torch.float32, device=self.device)
        next_raw = torch.tensor(next_states, dtype=torch.float32, device=self.device)
        actions_t = torch.tensor(actions, device=self.device).unsqueeze(1)
        rewards_t = torch.tensor(rewards, dtype=torch.float32, device=self.device).unsqueeze(1)
        dones_t = torch.tensor(dones, dtype=torch.float32, device=self.device).unsqueeze(1)
        # Augment batches
        s_aug = self._augment_batch(raw)
        ns_aug = self._augment_batch(next_raw)
        # Q-values
        q_vals = self.q_network(s_aug).gather(1, actions_t)
        with torch.no_grad():
            q_next = self.target_network(ns_aug).max(1, keepdim=True)[0]
            target = rewards_t + (1 - dones_t) * self.gamma * q_next
        loss = nn.MSELoss()(q_vals, target)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        return loss.item()
