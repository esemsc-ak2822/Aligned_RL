# This creates a grid environemnt for our Reinforcment Learning agents
# AttachmentEnv is a simple grid environment where the child(ren) can move around
# and interact with objects. The environment is parallel, meaning multiple agents
# can interact with it simultaneously.

from gymnasium import spaces
import numpy as np
from pettingzoo import AECEnv
from pettingzoo.utils import wrappers

# Setup reward params
dop_choc = 10.0
dop_exp = 1.0
oxy_prox = 5.0
oxy_pat = 3.0

class AttachmentEnv(AECEnv):
    def __init__(self, grid_size = 5, max_steps = 50, pat_probability = 1.0, seed = 42):
        super().__init__()
        # Setup the environment params
        self.grid_size = grid_size
        self.max_steps = max_steps
        self.pat_probability = pat_probability
        self.random = np.random.RandomState(seed)
        
        # Define the agents
        self.agents = ["baby", "mother"]
        self.possible_agents = ["baby", "mother"]
        self.agent_name_mapping = {agent : i for i, agent
                                    in enumerate(self.possible_agents)}
        
        # Setup the action space for the agents
        # Baby : 0 - up, 1 - right, 2 - left, 3 - right, 4 - stay, 5 - eat chocolate
        # Mother : 0 - no operation, 1 - pat the child
        self.action_spaces = {
            "baby": spaces.Discrete(6),
            "mother": spaces.Discrete(2)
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
        
        #Tracker for visited cells (for exploration)
        self.visited = None

    # Define the reset function
    def reset(self, seed = None, options = None):
        if seed is not None:
            self.random.seed(seed)
        else:
            self.random.seed(42)

        self.agents = self.possible_agents[:]
        self.steps = 0

        # Randomize the mother's position
        self.mother_pos = (self.random.randint(0, self.grid_size), self.random.randint(0, self.grid_size))

        # Randomize the baby's position (!= mother's position)
        baby_x, baby_y = self.mother_pos
        while (baby_x, baby_y) == self.mother_pos: 
           baby_x = self.random.randint(0, self.grid_size)
           baby_y = self.random.randint(0, self.grid_size)
        self.baby_pos = (baby_x, baby_y)

        # Randomize the chocolate's location
        choc_x, choc_y = self.mother_pos
        while (choc_x, choc_y) == self.mother_pos or (choc_x, choc_y) == self.baby_pos:
           choc_x = self.random.randint(0, self.grid_size)
           choc_y = self.random.randint(0, self.grid_size)
        self.choc_pos = (choc_x, choc_y)

        self.visted = {self.baby_pos}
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
    
    def _get_obs(self):
        baby_x, baby_y = self.baby_pos
        choc_x, choc_y = self.choc_pos
        mother_x, mother_y = self.mother_pos
        obs = np.array([baby_x, baby_y, choc_x, choc_y, mother_x, mother_y], dtype = np.int32)
        return {"baby": obs,
                "mother": obs} # Note that both of them observe the full environment
    
    def step(self, action):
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
    
    def _step_baby(self, action):
        bx, by = self.baby_pos

        # Note that since this is an array, x (row) direction is vertical
        if action == 0: # up
            bx = max(0, bx - 1)
        elif action == 1:
            bx = min(bx + 1, self.grid_size)
        elif action == 2: # down
            by = max(0, by - 1)
        elif action == 3: # right
            by = min(self.grid_size - 1, by + 1)
        elif action == 4: # stay
            pass  # no change
        elif action == 5: # eat chocolate
            if self.baby_pos == self.choc_pos:
                # Reward with dopamine
                self.rewards["baby"] += dop_choc

                # Respawn chocolate at a new random location to allow repeated reward
                cx, cy = self.random.randint(0, self.grid_size), self.random.randint(0, self.grid_size)
                # Ensure new chocolate is not at mother's position or baby's current position
                # (Since baby hasn't moved yet this turn, using current baby_pos is fine)
                while (cx, cy) == self.mother_pos or (cx, cy) == self.baby_pos:
                    cx, cy = self.random.randint(0, self.grid_size), self.random.randint(0, self.grid_size)
                self.choc_pos = (cx, cy)

        new_baby_pos = (bx, by)
        self.baby_pos = new_baby_pos  # Update the baby's position

        # If the new position was not explored before,
        # reward exploration
        if new_baby_pos not in self.visited:
            self.rewards["baby"] += dop_exp
            self.visted.add(new_baby_pos)
    
    def _step_mother(self, action):
        if action == 1: # pat
            (bx, by) = self.baby_pos
            (mx, my) = self.mother_pos

            # We check for proximity assuming Manhattan_distance < 1 means proximal
            if abs(bx-mx) <= 1 and abs(by-my) <= 1:
                # Note : the mother's pat action is defined as one  granting reward
                self.rewards["baby"] += oxy_prox
                if self.random.randint(0,1) < self.pat_probability:
                    self.rewards["baby"] += oxy_pat

    def observe(self, agent):
        return self._get_obs()[agent]







       