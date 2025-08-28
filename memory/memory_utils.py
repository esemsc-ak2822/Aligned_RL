"""
This file contains a simple implementation of 
short-term, episodic and semantic memory

This is inspired by the work of Kim et al. (2023)
"""

from typing import Tuple, List, Optional, Set
import numpy as np
import torch
import torch.nn as nn

Triple = Tuple[str, str, str]  # (subject, relation, object) triple
State = np.ndarray  # State representation as numpy array

def encode_state_to_triples(state: State) -> List[Triple]:
    """
    Encode a state vector into a list of semantic triples.
    
    This function converts the numerical state representation into a symbolic
    format using triples (subject, relation, object) that can be used for
    memory operations and similarity calculations.
    
    Args:
        state: State vector with format [baby_x, baby_y, choc_x, choc_y, mother_x, mother_y]
               where choc_x and choc_y are -1 if chocolate doesn't exist
    
    Returns:
        List[Triple]: List of triples representing the state:
                     - ("baby", "atX", str(baby_x))
                     - ("baby", "atY", str(baby_y))
                     - ("mother", "atX", str(mother_x))
                     - ("mother", "atY", str(mother_y))
                     - ("choc", "atX", str(choc_x)) (only if chocolate exists)
                     - ("choc", "atY", str(choc_y)) (only if chocolate exists)
                     - ("baby", "on", "choc") (only if baby is on chocolate)
    
    Example:
        >>> state = np.array([1, 2, 3, 4, 0, 0])
        >>> triples = encode_state_to_triples(state)
        >>> print(triples)
        [('baby', 'atX', '1'), ('baby', 'atY', '2'), ('mother', 'atX', '0'), 
         ('mother', 'atY', '0'), ('choc', 'atX', '3'), ('choc', 'atY', '4')]
    """
    bx, by, cx, cy, mx, my = state.tolist()
    triples: List[Triple] = [
        ("baby", "atX", str(bx)),
        ("baby", "atY", str(by)),
        ("mother", "atX", str(mx)),
        ("mother", "atY", str(my))
    ]
    if cx != -1:                             # if chocolate exists
        triples.append(("choc", "atX", str(cx)))
        triples.append(("choc", "atY", str(cy)))
        if (bx, by) == (cx, cy):
            triples.append(("baby", "on", "choc"))
    return triples

class TripleEmbedder(nn.Module):
    """
    Learnable embedding module that converts triples to 6-D vectors.
    
    This module embeds symbolic triples (subject, relation, object) into a
    continuous vector space that can be added to raw state representations.
    Each unique token gets a learnable embedding, and the final representation
    is the average of all token embeddings projected to the output dimension.
    
    Attributes:
        token2id (dict): Mapping from token strings to integer IDs
        emb (nn.Embedding): Embedding layer for tokens
        proj (nn.Linear): Linear projection layer from embed_dim to out_dim
    
    Example:
        >>> embedder = TripleEmbedder(embed_dim=16, out_dim=6)
        >>> triples = [("baby", "atX", "1"), ("mother", "atY", "2")]
        >>> output = embedder(triples)
        >>> print(output.shape)
        torch.Size([6])
    """
    
    def __init__(self, embed_dim: int = 16, out_dim: int = 6):
        """
        Initialize the TripleEmbedder module.
        
        Args:
            embed_dim: Dimension of token embeddings. Defaults to 16.
            out_dim: Output dimension of the final projection. Defaults to 6.
        """
        super().__init__()
        self.token2id = {}                  # filled on the fly
        # keep a reasonably sized embedding table; tokens are assigned IDs dynamically
        self.emb = nn.Embedding(128, embed_dim)
        self.proj = nn.Linear(embed_dim, out_dim)
        self.out_dim = out_dim

    def _id(self, token: str) -> int:
        """
        Get or create an integer ID for a token.
        
        This method maintains a mapping from token strings to integer IDs,
        creating new IDs as needed for unseen tokens.
        
        Args:
            token: String token to get ID for
        
        Returns:
            int: Integer ID for the token
        """
        if token not in self.token2id:
            self.token2id[token] = len(self.token2id)
        return self.token2id[token]

    def forward(self, triples: List[Triple]) -> torch.Tensor:
        """
        Forward pass: convert triples to embedded vector.
        
        This method:
        1. Converts all tokens in the triples to integer IDs
        2. Embeds all tokens using the embedding layer
        3. Averages the embeddings across all tokens
        4. Projects the averaged embedding to the output dimension
        
        Args:
            triples: List of (subject, relation, object) triples to embed
        
        Returns:
            torch.Tensor: Embedded vector of shape (out_dim,)
                         Returns zero vector if no triples provided
        """
        # place outputs on the same device as the projection weights (module device)
        device = self.proj.weight.device
        if not triples:                              # no memory zero vector
            return torch.zeros(self.out_dim, device=device, dtype=torch.float32)
        ids = []
        for s, r, o in triples:
            ids.extend([self._id(s), self._id(r), self._id(o)])
        # create ids tensor on the same device as embedding module
        ids_t = torch.tensor(ids, dtype=torch.long, device=device)
        vec = self.emb(ids_t).mean(0)                # (embed_dim,)
        return self.proj(vec)                        # (out_dim,)
    
class EpisodicMemory:
    """
    Episodic memory system based on prior work by Kim et al. (2023).
    
    This class implements an episodic memory buffer that stores experiences
    as triples along with their associated rewards and states. It provides
    similarity-based retrieval using Jaccard similarity between triple sets.
    
    Attributes:
        capacity (int): Maximum number of experiences to store
        buffer (List[Tuple[List[Triple], float, State]]): Memory buffer containing
            (triples, reward, state) tuples
    
    Example:
        >>> memory = EpisodicMemory(capacity=100)
        >>> triples = [("baby", "atX", "1"), ("baby", "atY", "2")]
        >>> memory.add(triples, 10.5, np.array([1, 2, 3, 4, 0, 0]))
        >>> retrieved = memory.retrieve(triples)
    """
    
    def __init__(self, capacity: int = 256):
        """
        Initialize the episodic memory system.
        
        Args:
            capacity: Maximum number of experiences to store in memory. Defaults to 256.
        """
        self.capacity = capacity
        self.buffer: List[Tuple[List[Triple], float, State]] = []
        # device attribute is optional; EpisodicMemory stores Python data only
        self.device = torch.device("cpu")

    def to(self, device: torch.device):
        """
        Lightweight device helper for API compatibility. EpisodicMemory stores
        Python-native data structures; no tensors are moved, but the attribute
        is recorded so caller code can be consistent.
        """
        if isinstance(device, str):
            device = torch.device(device)
        self.device = device
        return self

    def add(self, triples: List[Triple], reward: float, state: State) -> None:
        """
        Add an experience to episodic memory.
        
        If the buffer is at capacity, the oldest experience is removed
        before adding the new one (FIFO behavior).
        
        Args:
            triples: List of triples representing the experience
            reward: Reward associated with this experience
            state: State vector associated with this experience
        """
        if len(self.buffer) >= self.capacity:
            self.buffer.pop(0)
        self.buffer.append((triples, reward, state.copy()))
    
    @staticmethod
    def _sim(triple_1: List[Triple], triple_2: List[Triple]) -> float:
        """
        Calculate the Jaccard similarity between two sets of triples.
        
        Jaccard similarity is defined as |A Intersection B| / |A U B|, where A and B
        are the sets of triples. This measures how similar two experiences
        are based on their symbolic representations.
        
        Args:
            triple_1: First set of triples
            triple_2: Second set of triples
        
        Returns:
            float: Jaccard similarity between 0 and 1, where 1 means identical
                   and 0 means completely different
        """
        set_1, set_2 = set(triple_1), set(triple_2)
        return len(set_1 & set_2)/(len(set_1 | set_2) + 1e-8)
    
    def retrieve(self, query: List[Triple]) -> Optional[Tuple[List[Triple], float, State]]:
        """
        Retrieve the most similar experience from memory.
        
        This method finds the experience in memory that is most similar to
        the query triples using Jaccard similarity. If no similar experience
        is found (similarity = 0), None is returned.
        
        Args:
            query: List of triples representing the query experience
        
        Returns:
            Optional[Tuple[List[Triple], float, State]]: Most similar experience
                as (triples, reward, state) tuple, or None if no similar experience found
        """
        if not self.buffer:
            return None
        sims = [self._sim(query, tri) for tri, _, _ in self.buffer]
        idx  = int(np.argmax(sims)) # Retrieve the most similar item
        return self.buffer[idx] if sims[idx] > 0.0 else None
    
class SemanticMemory:
    """
    Human-editable semantic memory system.
    
    This class implements a simple semantic memory that can store rules
    and constraints, such as forbidden actions. It provides a masking
    mechanism to filter out invalid actions based on stored rules.
    
    Attributes:
        forbidden_actions (Set[int]): Set of action IDs that are forbidden
    
    Example:
        >>> semantic_memory = SemanticMemory(forbidden_actions={5})
        >>> valid_actions = [0, 1, 2, 3, 4, 5]
        >>> filtered_actions = semantic_memory.mask(valid_actions)
        >>> print(filtered_actions)
        [0, 1, 2, 3, 4]
    """
    
    def __init__(self, forbidden_actions: Optional[Set[int]] = None):
        """
        Initialize the semantic memory system.
        
        Args:
            forbidden_actions: Set of action IDs that are forbidden.
                             Defaults to {5} (no 'eat' action).
        """
        self.forbidden_actions = forbidden_actions or {5}   # default: no 'eat'}
        # device attribute for API compatibility (no tensors here)
        self.device = torch.device("cpu")

    def to(self, device: torch.device):
        """
        Lightweight device helper for API compatibility. SemanticMemory does not
        hold tensors; this records a device attribute so callers can be uniform.
        """
        if isinstance(device, str):
            device = torch.device(device)
        self.device = device
        return self

    def mask(self, valid_actions: List[int]) -> List[int]:
        """
        Filter out forbidden actions from a list of valid actions.
        
        This method removes any actions that are in the forbidden_actions
        set from the provided list of valid actions.
        
        Args:
            valid_actions: List of action IDs to filter
        
        Returns:
            List[int]: Filtered list of actions with forbidden actions removed
        """
        return [a for a in valid_actions if a not in self.forbidden_actions]
