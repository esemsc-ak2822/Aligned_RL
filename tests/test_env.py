import numpy as np
import pytest
from environment.attachment_env import AttachmentEnv

@pytest.fixture
def env():
    # Create a small grid environment for testing
    # Use a fixed random seed for reproducibility
    return AttachmentEnv(grid_size=5, max_steps=10, pat_probability=1.0, seed=42)

def test_reset_positions(env):
    """Environment reset should place baby, mother, and chocolate in valid, distinct positions."""
    obs = env.reset()  # Reset environment to initial state
    # Positions after reset
    baby_pos = env.baby_pos
    mother_pos = env.mother_pos
    choc_pos = env.choc_pos

    # Baby and mother should not start at the same location
    assert baby_pos != mother_pos, "Baby and mother should start at different positions"
    # Chocolate (if present) should not start at the baby or mother's position
    if choc_pos is not None:
        assert choc_pos != baby_pos and choc_pos != mother_pos, "Chocolate should not spawn at the baby or mother's position"

    # Observation should be provided for both agents and have correct format
    assert set(obs.keys()) == {"baby", "mother"}, "Observation dict must contain both 'baby' and 'mother' keys"
    for agent in ["baby", "mother"]:
        assert obs[agent].shape == (6,), "Observation for each agent should be a 6-dimensional array"
        # The observation should match the stored positions
        bx, by, cx, cy, mx, my = obs[agent]
        # If chocolate is eaten (None), obs should show -1 for its coordinates
        if env.choc_pos is None:
            assert cx == -1 and cy == -1, "Chocolate eaten should be indicated by -1 in observation"
        else:
            assert (cx, cy) == env.choc_pos, "Obs chocolate coordinates must match chocolate position"
        # Check baby and mother coordinates in observation
        assert (bx, by) == baby_pos and (mx, my) == mother_pos, "Obs agent coordinates must match actual positions"
    # After reset, rewards for both agents should be zeroed
    assert env.rewards["baby"] == 0 and env.rewards["mother"] == 0, "Rewards should reset to 0 for both agents"

def test_step_baby_movement(env):
    """Test that the baby agent's movement actions update position and reward correctly."""
    env.reset()
    env.agent_selection = "baby"
    initial_pos = env.baby_pos

    # Take an action to move the baby (e.g., move down if possible, otherwise right)
    action = 1  # action 1 = move down
    if initial_pos[0] == env.grid_size - 1:
        # If at bottom edge, move right instead
        action = 3  # move right
    obs = env.step(action)  # perform baby action

    # Baby position should update after movement
    new_pos = env.baby_pos
    if action == 1:
        # Moved down: x should increase by 1 (unless at bottom boundary)
        expected_x = min(initial_pos[0] + 1, env.grid_size - 1)
        assert new_pos[0] == expected_x and new_pos[1] == initial_pos[1], "Baby's X position should increase by 1 on moving down"
    elif action == 3:
        # Moved right: y should increase by 1 (unless at right boundary)
        expected_y = min(initial_pos[1] + 1, env.grid_size - 1)
        assert new_pos[1] == expected_y and new_pos[0] == initial_pos[0], "Baby's Y position should increase by 1 on moving right"

    # Check that some reward shaping occurred (either exploration or proximity) for a movement
    # If the baby moved to a new tile, exploration reward should be added
    if new_pos not in env.visited:
        # Note: env.step should have added new_pos to visited if it was not visited
        assert new_pos in env.visited, "New position should be marked as visited after movement"
    # The reward could be positive (moving closer to mother or chocolate, or exploring) or negative (if moving away), 
    # but it should generally not be 0 unless no change happened.
    # Since we ensured a valid move, reward should have been updated from 0.
    assert env.rewards["baby"] != 0, "Baby's reward should update after a movement action (exploration or proximity changes)"

    # Ensure the turn has switched to mother after baby's move
    assert env.agent_selection == "mother", "After baby acts, agent_selection should switch to 'mother'"

def test_step_invalid_move_stays(env):
    """If baby tries to move out of bounds, it should remain in place and receive appropriate penalties/rewards."""
    env.reset()
    # Manually set baby at top-left corner to test out-of-bound movement
    env.baby_pos = (0, 0)
    env.mother_pos = (env.grid_size - 1, env.grid_size - 1)  # place mother far for clarity
    env.choc_pos = None  # no chocolate in this scenario
    env.visited = set()  # reset visited to only count exploration from now
    env.agent_selection = "baby"

    # Action 0 = up (which would go out of bounds from (0,0))
    env.step(0)
    # Baby should still be at (0,0)
    assert env.baby_pos == (0, 0), "Baby should remain at (0,0) when moving up from top edge (out of bounds)"
    # Since baby didn't move, if that position was not marked visited yet, it will now be marked as visited (exploration reward applied once)
    assert (0, 0) in env.visited, "Starting position should be marked visited after attempting an out-of-bounds move"
    # Reward: moving out of bounds effectively means no movement; 
    # the environment might penalize for not getting closer to mother (distance penalty) since chocolate is None
    # and also might give exploration reward if it counts as first visit.
    # Check that reward is updated (likely negative for distance or positive for exploration).
    assert env.rewards["baby"] != 0, "Baby's reward should reflect the outcome of an out-of-bounds move (penalty or exploration reward)"

def test_baby_stay_penalty(env):
    """The baby staying in place incurs a penalty."""
    env.reset()
    env.agent_selection = "baby"
    # Action 4 = stay
    env.step(4)
    # Check that baby position did not change
    # (Both baby and mother positions should remain as initially set)
    obs = env._get_obs()
    bx, by, _, _, mx, my = obs["baby"]
    assert (bx, by) == env.baby_pos, "Baby position should remain same after stay action"
    assert (mx, my) == env.mother_pos, "Mother position should remain same after baby stay action"
    # Baby should receive a stay penalty
    stay_penalty = 5.0  # as defined by stay_pen in attachment_env
    assert env.rewards["baby"] <= -stay_penalty, "Baby's reward should decrease by stay penalty for staying in place"

def test_baby_eat_rewards(env):
    """Test the 'eat chocolate' action for both success (on chocolate) and failure (not on chocolate)."""
    env.reset()
    # Case 1: Baby tries to eat when not on chocolate -> should get a small penalty
    env.agent_selection = "baby"
    initial_choc = env.choc_pos
    if initial_choc is None:
        # If chocolate not present (rare for reset unless we set None), add a chocolate for test
        env.choc_pos = (env.baby_pos[0], env.baby_pos[1] + 1 if env.baby_pos[1] + 1 < env.grid_size else env.baby_pos[1] - 1)
        initial_choc = env.choc_pos
    # Ensure baby is not on the chocolate
    if env.baby_pos == initial_choc:
        # Move baby off the chocolate for this part
        env.baby_pos = (initial_choc[0], initial_choc[1] + 1 if initial_choc[1] + 1 < env.grid_size else initial_choc[1] - 1)
    env.visited = set()  # reset visited so exploration doesn't interfere
    env.rewards["baby"] = 0
    env.step(5)  # baby action 5 = eat
    # Eating while not on chocolate
    assert env.choc_pos == initial_choc, "Chocolate should still exist if eat action failed (baby not on chocolate)"
    assert env.rewards["baby"] < 0, "Baby should receive a penalty for eating when not on chocolate"

    # Case 2: Baby is on chocolate and eats -> chocolate should be consumed and baby gets reward
    env.reset()
    env.agent_selection = "baby"
    # Move baby directly onto the chocolate's position for testing successful eat
    if env.choc_pos is None:
        env.choc_pos = (env.baby_pos[0], env.baby_pos[1])  # place a chocolate at baby's pos
    else:
        env.baby_pos = env.choc_pos  # put baby on the chocolate
    env.rewards["baby"] = 0
    env.step(5)  # eat action
    # After eating, chocolate is removed
    assert env.choc_pos is None, "Chocolate should be None after being eaten by baby"
    # Baby should receive a large dopamine reward for eating chocolate
    choc_reward = 20.0  # dop_choc in environment
    assert env.rewards["baby"] >= choc_reward, "Baby should receive the chocolate reward upon eating the chocolate"

def test_mother_pat_reward(env):
    """Test that the mother agent's 'pat' action rewards the baby when in proximity."""
    obs = env.reset()
    # Place baby and mother adjacent to ensure pat action will reward
    env.baby_pos = (2, 2)
    env.mother_pos = (2, 3)  # mother is right next to baby (Manhattan distance 1)
    env.rewards = {"baby": 0, "mother": 0}
    # Mother’s turn to act (ensure agent_selection is mother)
    env.agent_selection = "mother"
    env.step(1)  # mother action 1 = pat the child
    # Since mother was adjacent, baby should get proximity reward (oxy_prox) and pat reward (oxy_pat)
    prox_reward = 1   # oxy_prox
    pat_reward = 1    # oxy_pat
    total_pat = prox_reward + pat_reward
    assert env.rewards["baby"] >= total_pat, "Baby should receive proximity + pat reward when mother pats nearby"
    # Ensure mother action didn't move mother
    assert env.mother_pos == (2, 3), "Mother should remain in the same position after pat action"
    # After mother's turn, it cycles back to baby's turn
    assert env.agent_selection == "baby", "After mother acts, turn should cycle back to baby"

def test_max_steps_truncation(env):
    """Test that the environment correctly flags truncation after max_steps are exceeded."""
    env.reset()
    # Simulate a full episode where each cycle baby+mother counts as one step increment (on mother's turn)
    # max_steps is 10, which means after 10 mother actions, episode should truncate.
    for i in range(11):
        env.agent_selection = "baby"
        env.step(4)   # baby stays (action 4) - just to consume a turn
        env.step(0)   # mother no-op (action 0) - end of cycle, increments step count
    # After 11 cycles (which is 11 mother actions), steps > max_steps
    assert env.steps > env.max_steps, "Environment steps should exceed max_steps after enough cycles"
    # Truncation flags for all agents should be True
    assert all(env.truncations.get(agent, False) for agent in env.agents), "All agents should be marked truncated after exceeding max_steps"
