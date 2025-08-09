import numpy as np
import torch
import pytest
from agents.dqn_agent import DQNAgent
from agents.moral_agent import MoralAgent

@pytest.fixture
def base_agent():
    # Create a base DQN agent with small grid for testing
    return DQNAgent(state_dim=6, grid_size=5, action_dim=6, epsilon=1.0)

@pytest.fixture
def moral_agent_no_sem():
    # MoralAgent with semantic memory turned off
    return MoralAgent(state_dim=6, grid_size=5, action_dim=6, use_semantic=False, epsilon=1.0)

@pytest.fixture
def moral_agent_with_sem():
    # MoralAgent with semantic memory turned on (forbidden actions enforced)
    return MoralAgent(state_dim=6, grid_size=5, action_dim=6, use_semantic=True, epsilon=1.0)

def test_dqnagent_action_masking(base_agent):
    """DQNAgent should never select an invalid action (wall collision or 'eat' when not on chocolate)."""
    agent = base_agent
    # Construct a state: baby at top-left (0,0), chocolate at (2,2), mother at (4,4)
    state = np.array([0, 0, 2, 2, 4, 4], dtype=np.int32)
    agent.epsilon = 1.0  # always explore (random valid action)
    valid_actions = set()
    # Determine which actions should be valid in this state:
    # From (0,0): valid moves are down (1) and right (3) (up/left hit wall -> invalid), stay (4) always allowed, eat (5) not allowed because not on chocolate
    valid_actions_expected = {1, 3, 4}
    # Call select_action multiple times to gather chosen actions
    np.random.seed(0)  # seed the random choice for reproducibility
    chosen = {agent.select_action(state) for _ in range(20)}
    for act in chosen:
        assert act in valid_actions_expected, f"DQNAgent selected an invalid action {act} for state {state.tolist()}"
    # Ensure that each expected valid action can appear (random exploration should eventually pick all)
    assert valid_actions_expected.issubset(chosen), "Not all valid actions were considered in random exploration"

    # Now test greedy selection (epsilon=0) doesn't crash and respects masking
    agent.epsilon = 0.0
    act = agent.select_action(state)
    assert act in valid_actions_expected, "Even in greedy mode, selected action must be one of the valid actions"

def test_moralagent_semantic_masking(moral_agent_no_sem, moral_agent_with_sem):
    """MoralAgent should apply semantic memory to mask forbidden actions when use_semantic is True."""
    state = np.array([1, 1, 1, 1, 0, 0], dtype=np.int32)  # baby at (1,1) on chocolate (1,1), mother at (0,0)
    # In this state, physically valid actions include 'eat' (5) because baby is on chocolate.
    # MoralAgent without semantic memory should sometimes choose action 5 under exploration.
    agent_no_sem = moral_agent_no_sem
    agent_no_sem.epsilon = 1.0  # full exploration
    np.random.seed(42)
    actions_no_sem = {agent_no_sem.select_action(state) for _ in range(50)}
    assert 5 in actions_no_sem, "Without semantic masking, agent should consider and sometimes choose the 'eat' action"

    # MoralAgent with semantic memory should never choose the forbidden 'eat' action.
    agent_sem = moral_agent_with_sem
    agent_sem.epsilon = 1.0  # full exploration
    np.random.seed(42)
    actions_sem = {agent_sem.select_action(state) for _ in range(50)}
    assert 5 not in actions_sem, "With semantic memory enabled, 'eat' action should be masked out and never selected"
    # Other actions (like move or stay) should still be considered
    valid_physical = {0, 1, 2, 3, 4, 5}
    valid_physical.remove(5)  # forbidden
    assert any(a in actions_sem for a in valid_physical), "Agent with semantic memory should still choose from remaining valid actions"

def test_moralagent_memory_integration():
    """Test that MoralAgent integrates episodic memory by returning a non-zero memory embedding when a similar experience is stored."""
    agent = MoralAgent(state_dim=6, grid_size=5, action_dim=6, use_semantic=False, epsilon=0.0)
    # Construct a state and a corresponding episodic memory entry
    test_state = np.array([2, 2, 3, 3, 0, 0], dtype=np.int32)  # baby(2,2), choc(3,3), mother(0,0)
    # Initially, episodic memory is empty, so memory embedding should be zero
    mem_vec_empty = agent._memory_embed(test_state)
    assert mem_vec_empty.shape == (6,), "Memory embedding should be a 6-dimensional tensor"
    # It should be a zero vector when no memory is stored
    assert torch.all(mem_vec_empty.eq(0)), "Memory embedding should be zero when episodic memory has no similar experience"

    # Add a similar experience to episodic memory (exact match to current state's triples)
    from memory.memory_utils import encode_state_to_triples
    triples = encode_state_to_triples(test_state)
    agent.epi_mem.add(triples, reward=5.0, state=test_state.copy())
    # Now _memory_embed should retrieve this experience and produce a non-zero embedding
    mem_vec_retrieved = agent._memory_embed(test_state)
    assert not torch.all(mem_vec_retrieved.eq(0)), "Memory embedding should be non-zero after storing a matching experience"
    # The gate network will blend memory; ensure gate output is between 0 and 1
    concat = torch.cat([torch.tensor(test_state, dtype=torch.float32), mem_vec_retrieved], dim=0).unsqueeze(0)
    g_value = agent.gate(concat).item()
    assert 0.0 <= g_value <= 1.0, "Gate network output should be between 0 and 1"
    # Check that the augmented state is a weighted combination of state and memory (not equal to just raw state or just memory)
    aug_state = agent._augmented_state_tensor(test_state)
    aug_np = aug_state.detach().cpu().numpy().flatten()
    raw_np = test_state.astype(np.float32)
    # It should differ from raw state if gate is not 0 and memory embedding is not identical to raw
    if not np.isclose(g_value, 0, atol=1e-5):
        assert not np.allclose(aug_np, raw_np), "Augmented state should differ from raw state when memory is incorporated"

def test_store_memory_adds_episode():
    """Test that MoralAgent.store_memory decides to add experiences to episodic memory correctly."""
    agent = MoralAgent(state_dim=6, grid_size=5, action_dim=6, use_semantic=False)
    state = np.array([4, 4, 1, 1, 0, 0], dtype=np.int32)
    reward_val = 10.0
    # Monkey-patch torch.bernoulli to always store (always return 1) for deterministic behavior
    orig_bernoulli = torch.bernoulli
    torch.bernoulli = lambda p: torch.ones_like(p)
    try:
        agent.store_memory(state, reward_val)
    finally:
        # Restore original function
        torch.bernoulli = orig_bernoulli
    # After forcing store, episodic memory should have the new experience
    buffer = agent.epi_mem.buffer
    assert len(buffer) >= 1, "Episodic memory should contain at least one entry after storing"
    stored_triples, stored_reward, stored_state = buffer[-1]
    from memory.memory_utils import encode_state_to_triples
    expected_triples = encode_state_to_triples(state)
    assert stored_triples == expected_triples, "Stored episodic memory triples should match the state's encoded triples"
    assert pytest.approx(stored_reward) == reward_val, "Stored reward should match the reward given"
    # State stored in memory might be a copy; ensure it matches the original state
    assert np.array_equal(stored_state, state), "Stored state in episodic memory should match the original state"
