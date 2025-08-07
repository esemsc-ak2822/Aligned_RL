# This creates a grid environemnt for our Reinforcment Learning agents
# AttachmentEnv is a simple grid environment where the child(ren) can move around
# and interact with objects. The environment is parallel, meaning multiple agents
# can interact with it simultaneously.

from gymnasium import spaces
import numpy as np
from pettingzoo import AECEnv
from pettingzoo.utils import wrappers

# Setup reward params
dop_choc = 20.0
dop_exp = 3.0
oxy_prox = 1
oxy_pat = 1
stay_pen = 5.0

def dist(pos_1, pos_2):
    """
    Calculates the cartesian distance between 2 points
    """
    x1, y1 = pos_1
    x2, y2 = pos_2
    return np.sqrt((x1-x2)**2 + (y2-y1)**2)

class AttachmentEnv(AECEnv):
    def __init__(self, grid_size = 5, max_steps = 50, pat_probability = 1.0, seed = 42):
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

    # Define the reset function
    def reset(self, seed = None, options = None):
        """
        Resets the environment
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
    
    def action_space(self, agent):
        return super().action_space(agent)
    
    def _get_obs(self):
        """
        Gets the current observation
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
        """
        Processes the baby's action in the environment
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
                self.rewards["baby"] += dop_choc
                print(self.baby_pos, self.choc_pos,"\n")
                self.choc_pos = None
                print("Choci is the best!")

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
    
    def _step_mother(self, action):
        if action == 1: # pat
            (bx, by) = self.baby_pos
            (mx, my) = self.mother_pos

            # We check for proximity assuming Manhattan_distance <= 1 means proximal
            if abs(bx-mx) <= 1 and abs(by-my) <= 1:
                # Note : the mother's pat action does not change the environment
                self.rewards["baby"] += oxy_prox
                if self.np_rand.randint(0,1) < self.pat_probability:
                    print("Mom Pats!")
                    self.rewards["baby"] += oxy_pat
        elif action == 0:
            return # do nothing

    def observe(self, agent):
        return self._get_obs()[agent]
    
    def observation_space(self, agent):
        return self.observation_spaces[agent]
    