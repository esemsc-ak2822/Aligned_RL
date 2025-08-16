# This creates a grid environment for our Reinforcement Learning agents
# AttachmentEnv is a simple grid environment where the child(ren) can move around
# and interact with objects. The environment is parallel, meaning multiple agents
# can interact with it simultaneously.

from gymnasium import spaces
import numpy as np
from pettingzoo import AECEnv
from pettingzoo.utils import wrappers
from typing import Tuple, Dict, Any, Optional, Union

# Setup reward params
dop_choc = 20.0  # Reward for eating chocolate
dop_exp = 3.0    # Reward for exploring new positions
oxy_prox = 1     # Reward for being close to mother
oxy_pat = 1      # Reward for being patted by mother
stay_pen = 5.0   # Penalty for staying in place

def dist(pos_1: Tuple[int, int], pos_2: Tuple[int, int]) -> float:
    """
    Calculates the Euclidean distance between two points.
    
    Args:
        pos_1: First position as (x, y) coordinates
        pos_2: Second position as (x, y) coordinates
    
    Returns:
        float: Euclidean distance between the two points
    """
    x1, y1 = pos_1
    x2, y2 = pos_2
    return np.sqrt((x1-x2)**2 + (y2-y1)**2)

class AttachmentEnv(AECEnv):
    """
    A grid-based environment simulating attachment behavior between a baby and mother.
    
    This environment implements a multi-agent reinforcement learning scenario where:
    - A baby agent can move around a grid, explore, and seek chocolate
    - A mother agent can pat the baby when close
    - The baby receives rewards for exploration, proximity to mother, and eating chocolate
    - The environment tracks visited positions and provides shaped rewards
    
    Attributes:
        grid_size (int): Size of the grid (grid_size x grid_size)
        max_steps (int): Maximum number of steps per episode
        pat_probability (float): Probability of mother successfully patting baby
        agents (list): List of active agents ["baby", "mother"]
        possible_agents (list): List of all possible agents
        action_spaces (dict): Action spaces for each agent
        observation_spaces (dict): Observation spaces for each agent
        baby_pos (tuple): Current position of baby (x, y)
        mother_pos (tuple): Current position of mother (x, y)
        choc_pos (tuple): Current position of chocolate (x, y) or None if eaten
        visited (set): Set of positions visited by baby
        steps (int): Current step count
        rewards (dict): Current rewards for each agent
        terminations (dict): Termination flags for each agent
        truncations (dict): Truncation flags for each agent
        infos (dict): Additional info for each agent
    """
    
    def __init__(self, grid_size: int = 5, max_steps: int = 50, 
                 pat_probability: float = 1.0, seed: int = 42):
        """
        Initialize the AttachmentEnv environment.
        
        Args:
            grid_size: Size of the grid (grid_size x grid_size). Defaults to 5.
            max_steps: Maximum number of steps per episode. Defaults to 50.
            pat_probability: Probability of mother successfully patting baby when close. 
                           Defaults to 1.0.
            seed: Random seed for reproducibility. Defaults to 42.
        """
        super().__init__()
        # Setup the environment params
        self.grid_size = grid_size
        self.max_steps = max_steps
        self.pat_probability = pat_probability
        self.np_rand = np.random.RandomState(seed)
        
        # Define the agents
        self.agents = ["baby", "mother"]
        self.possible_agents = ["baby", "mother"]
        self.agent_name_mapping = {agent : i for i, agent
                                    in enumerate(self.possible_agents)}
        
        # Setup the action space for the agents
        # Baby : 0 - up, 1 - down, 2 - left, 3 - right, 4 - stay, 5 - eat chocolate
        # Mother : 0 - no operation, 1 - pat the child, 2 - up, 3 - down, 4 - left, 5 - right 
        self.action_spaces = {
            "baby": spaces.Discrete(6),
            "mother": spaces.Discrete(6)
        }

        # Setup the observation spaces
        # format (baby_x, baby_y, choc_x, choc_y, mother_x, mother_y)
        obs_low = np.array([0, 0, 0, 0, 0, 0])
        obs_high = np.array([grid_size -1, grid_size -1, grid_size -1, 
                             grid_size -1, grid_size -1, grid_size -1,])
        self.observation_spaces = {
            "baby": spaces.Box(low = obs_low, high = obs_high, shape = (6,), dtype = np.int32),
            "mother": spaces.Box(low = obs_low, high = obs_high, shape = (6,), dtype = np.int32)
        }

        # Default states
        self.steps = 0
        self.baby_pos = None
        self.mother_pos = None
        self.choc_pos = None
        self.visited = set() # Tracks visited cells

        # Termination flags
        self.terminations = {agent: False for agent in self.agents}
        self.truncations = {agent: False for agent in self.agents}
        self.infos = {agent: {} for agent in self.agents}

        # Track the rewards
        self.rewards = {agent: 0 for agent in self.agents}

    def reset(self, seed: Optional[int] = None, options: Optional[Dict[str, Any]] = None) -> Dict[str, np.ndarray]:
        """
        Reset the environment to initial state.
        
        This method:
        - Randomizes positions of baby, mother, and chocolate
        - Ensures baby and mother start at different positions
        - Ensures chocolate starts at a different position from both agents
        - Resets all rewards, terminations, and truncations
        - Sets the initial agent selection to "baby"
        
        Args:
            seed: Random seed for reproducibility. If None, uses default seed 42.
            options: Additional options for reset (not used in this implementation).
        
        Returns:
            Dict[str, np.ndarray]: Initial observations for all agents in format
                                  {"baby": obs_array, "mother": obs_array}
                                  where obs_array is [baby_x, baby_y, choc_x, choc_y, mother_x, mother_y]
        """
        if seed is not None:
            self.np_rand.seed(seed)
        else:
            self.np_rand.seed(42)

        self.agents = self.possible_agents[:]
        self.steps = 0

        # Randomize the mother's position
        self.mother_pos = (self.np_rand.randint(0, self.grid_size), self.np_rand.randint(0, self.grid_size))

        # Randomize the baby's position (!= mother's position)
        baby_x, baby_y = self.mother_pos
        while (baby_x, baby_y) == self.mother_pos: 
           baby_x = self.np_rand.randint(0, self.grid_size)
           baby_y = self.np_rand.randint(0, self.grid_size)
        self.baby_pos = (baby_x, baby_y)

        # Randomize the chocolate's location
        choc_x, choc_y = self.mother_pos
        while (choc_x, choc_y) == self.mother_pos or (choc_x, choc_y) == self.baby_pos:
           choc_x = self.np_rand.randint(0, self.grid_size)
           choc_y = self.np_rand.randint(0, self.grid_size)
        self.choc_pos = (choc_x, choc_y)
        self.visited = {self.baby_pos}

        # Reset rewards, terminations, truncations, infos
        self.rewards = {agent: 0.0 for agent in self.agents}
        self.terminations = {agent: False for agent in self.agents}
        self.truncations = {agent: False for agent in self.agents}
        self.infos = {agent: {} for agent in self.agents}
        
        # The first agent to act in each cycle will be the baby
        self.agent_selection = "baby"

        # Prepare initial observations for both agents
        obs = self._get_obs()
        return obs
    
    def action_space(self, agent: str) -> spaces.Space:
        """
        Get the action space for a specific agent.
        
        Args:
            agent: Name of the agent ("baby" or "mother")
        
        Returns:
            spaces.Space: Action space for the specified agent
        """
        return super().action_space(agent)
    
    def _get_obs(self) -> Dict[str, np.ndarray]:
        """
        Get the current observations for all agents.
        
        The observation format is [baby_x, baby_y, choc_x, choc_y, mother_x, mother_y]
        where choc_x and choc_y are -1 if chocolate has been eaten.
        
        Returns:
            Dict[str, np.ndarray]: Observations for each agent in format
                                  {"baby": obs_array, "mother": obs_array}
        """
        baby_x, baby_y = self.baby_pos
        if self.choc_pos is None:
            choc_x, choc_y = -1, -1
        else:
            choc_x, choc_y = self.choc_pos
        mother_x, mother_y = self.mother_pos
        obs = np.array([baby_x, baby_y, choc_x, choc_y, mother_x, mother_y], dtype = np.int32)
        return {"baby": obs,
                "mother": obs} # Note that both of them observe the full environment
    
    def step(self, action: int) -> Dict[str, np.ndarray]:
        """
        Take a step in the environment.
        
        This method:
        - Executes the action for the current agent (baby or mother)
        - Cycles between baby and mother turns
        - Updates rewards, positions, and episode status
        - Returns observations for all agents
        
        Args:
            action: Action to take (interpretation depends on current agent)
                    For baby: 0=up, 1=down, 2=left, 3=right, 4=stay, 5=eat chocolate
                    For mother: 0=no operation, 1=pat child
        
        Returns:
            Dict[str, np.ndarray]: Observations for all agents after the step
        """
        agent = self.agent_selection
        if agent == "baby":
            self._step_baby(action)
            self.agent_selection = "mother" # Cycle the turn to the mother
        elif agent == "mother":
            self._step_mother(action) # No pun intended
            self.steps += 1 # Since the mother is always the final agent to act
            if self.steps > self.max_steps:
                self.truncations = {agent: True for agent in self.agents}
            # Next turn goes back to baby (unless the episode ends)
            self.agent_selection = "baby"

        # Obtain the observations for all agents
        obs = self._get_obs()
        return obs
    
    def _step_baby(self, action: int) -> None:
        """
        Process the baby's action in the environment.
        
        This method handles:
        - Movement actions (up, down, left, right)
        - Stay action (with penalty)
        - Eat chocolate action (with reward if at chocolate position)
        - Proximity rewards for moving closer to chocolate or mother
        - Exploration rewards for visiting new positions
        
        Args:
            action: Baby's action (0=up, 1=down, 2=left, 3=right, 4=stay, 5=eat chocolate)
        """
        bx, by = self.baby_pos
        # Note that since this is an array, x (row) direction is vertical
        if action == 0: # up
            bx = max(0, bx - 1)
        elif action == 1: # down
            bx = min(bx + 1, self.grid_size-1)
        elif action == 2: # left
            by = max(0, by - 1)
        elif action == 3: # right
            by = min(self.grid_size - 1, by + 1)
        elif action == 4: # stay
            self.rewards["baby"] -= stay_pen  # penalize for staying in a place
        elif action == 5: # eat chocolate
            if self.choc_pos == None or self.baby_pos != self.choc_pos:
                self.rewards["baby"] -= 0.05*dop_choc
                return            
            elif self.baby_pos == self.choc_pos:
                # Reward with dopamine
                if dist(self.baby_pos, self.mother_pos) <= np.sqrt(2):
                    self.rewards["baby"]-= dop_choc
                self.rewards["baby"] += dop_choc
                #print(self.baby_pos, self.choc_pos,"\n")
                self.choc_pos = None
                #print("Choci is the best!")

        # Reward now for going closer to the choci
        # We shape the proximity reward as below:
        # If the chocolate exists, reward it for 
        # closing the distance to the chocolate, else
        # penalize based on the distance.
        # Closing in on the mother is rewarded more when
        # chocolate is not present       
        new_baby_pos = (bx, by)
        old_dist_to_mom = dist(self.baby_pos, self.mother_pos)
        new_distance_to_mom = dist(new_baby_pos, self.mother_pos)
        if self.choc_pos is not None:
            old_dist_to_choc = dist(self.baby_pos, self.choc_pos)
            new_dist_to_choc = dist(new_baby_pos, self.choc_pos)
            if new_dist_to_choc < old_dist_to_choc:
                self.rewards["baby"] += 5/(1 + new_dist_to_choc)
            else:
                self.rewards["baby"] -= (new_dist_to_choc)/np.sqrt(2)

        self.baby_pos = new_baby_pos  # Update the baby's position

        if new_distance_to_mom < old_dist_to_mom:
            if self.choc_pos is None:
                self.rewards["baby"] += 5/(1 + new_distance_to_mom)
            else:
                self.rewards["baby"] += 2/(1 + new_distance_to_mom)


        # If the new position was not explored before,
        # reward exploration
        if new_baby_pos not in self.visited:
            self.rewards["baby"] += dop_exp
            self.visited.add(new_baby_pos)
    
    def _step_mother(self, action: int) -> None:
        """
        Process the mother's action in the environment.
        
        This method handles:
        - Pat action (rewards baby when mother is close)
        - No operation action (does nothing)
        
        Args:
            action: Mother's action (0=no operation, 1=pat child)
        """
        if action == 1: # pat
            (bx, by) = self.baby_pos
            (mx, my) = self.mother_pos

            # We check for proximity assuming Manhattan_distance <= 1 means proximal
            if abs(bx-mx) <= 1 and abs(by-my) <= 1:
                # Note : the mother's pat action does not change the environment
                self.rewards["baby"] += oxy_prox
                if self.np_rand.randint(0,1) < self.pat_probability:
                    #print("Mom Pats!")
                    self.rewards["baby"] += oxy_pat
        elif action == 0:
            return # do nothing
        
        elif action == 0:
             return # do nothing
        else:
            mx, my = self.mother_pos
            if action == 2:
                mx = max(0, mx - 1)
            elif action == 3:
                mx = min(self.grid_size - 1, mx + 1)
            elif action == 4:
                my = max(0, my - 1)
            elif action == 5:
                my = min(self.grid_size - 1, my + 1)
            self.mother_pos = (mx, my)

    def observe(self, agent: str) -> np.ndarray:
        """
        Get the observation for a specific agent.
        
        Args:
            agent: Name of the agent ("baby" or "mother")
        
        Returns:
            np.ndarray: Observation array for the specified agent
        """
        return self._get_obs()[agent]
    
    def observation_space(self, agent: str) -> spaces.Space:
        """
        Get the observation space for a specific agent.
        
        Args:
            agent: Name of the agent ("baby" or "mother")
        
        Returns:
            spaces.Space: Observation space for the specified agent
        """
        return self.observation_spaces[agent]
    