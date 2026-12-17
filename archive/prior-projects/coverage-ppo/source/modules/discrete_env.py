# discrete_environment.py (updated)
import gymnasium as gym
from gymnasium import spaces
from typing import Optional, List, Dict, Tuple
import numpy as np
from modules.agents import VehicleBaseStation, FlyingBaseStation, BaseStation, AgentManager
from modules.roadnetwork import RoadNetwork,Vertex, Edge
from dataclasses import dataclass




@dataclass
class Dot:
    """Dot representation for coverage targets"""
    id: int
    x: float
    y: float
    covered: bool = False
    covered_by: Optional[int] = None


@dataclass
class DiscretePoint:
    """Discrete point on the road network for VBS navigation"""
    edge_id: int
    t_param: float
    x: float
    y: float


static_dots = None  # Initialize the global variable


def generate_dots(road_network: RoadNetwork, num_dots: int):
    global static_dots
    if static_dots is None:
        dots = []
        if not road_network.map_dim:
            map_x_min, map_y_min = 0, 0
            map_x_max, map_y_max = 100, 100
        else:
            map_x_min, map_y_min = road_network.map_dim[0]
            map_x_max, map_y_max = road_network.map_dim[1]

        for i in range(num_dots):
            x = np.random.uniform(map_x_min, map_x_max)
            y = np.random.uniform(map_y_min, map_y_max)
            dots.append(Dot(id=i, x=x, y=y))

        static_dots = dots
        return dots
    else:
        return static_dots

class MultiAgentCoverageEnvDiscrete(gym.Env):
    def __init__(self,
                 agents_list: List[VehicleBaseStation],
                 num_dots: int,
                 map_file: Optional[str],
                 max_steps: int,
                 point_interval: float = 0.1):
        
        super().__init__()
        
        self.agents_list = agents_list
        self.num_dots = num_dots
        self.max_steps = max_steps
        self.current_step = 0
        self.point_interval = point_interval

        # Initialize road network
        self.road_network = RoadNetwork()
        if map_file:
            self.road_network.load_from_json(map_file)
        else:
            # Use default road network
            self.road_network = self._create_default_road_network()

        # Initialize agent manager with provided agents
        self.agent_manager = AgentManager()
        for vbs in self.agents_list:
            self.agent_manager.add_vbs(vbs)
            # Also add connected FBS to the manager
            for fbs in vbs.connected_fbs:
                self.agent_manager.add_fbs(fbs)

        # Create discrete points for VBS navigation
        self.discrete_points = self._generate_discrete_points()
        
        # Create dots
        self.dots: List[Dot] = []
        np.random.seed(42)
        self._generate_dots()

        # Define action and observation spaces for discrete environment
        self.max_fbs_radius = 0
        for agent in agents_list:
            if isinstance(agent, FlyingBaseStation):
                self.max_fbs_radius = max(self.max_fbs_radius, agent.maximum_radius)
        self._define_spaces()
        self.last_coverage = 0




    def _create_default_road_network(self):
        """Create a default road network if no file provided"""
        roadnetwork = RoadNetwork()
        roadnetwork.map_dim = ((0, 0), (100, 100))
        roadnetwork.vertices = [
            Vertex(0, 0, 70),
            Vertex(1, 30, 50),
            Vertex(2, 100, 50),
            Vertex(3, 15, 25),
        ]

        roadnetwork.edges = [
            Edge(0, 1, "line", {}),
            Edge(1, 0, "line", {}),
            Edge(2, 1, "line", {}),
            Edge(1, 2, "line", {}),
            Edge(3, 1, "line", {}),
            Edge(1, 3, "line", {}),
        ]
        roadnetwork.build_adjacency_list()
        return roadnetwork

    def _generate_discrete_points(self) -> List[DiscretePoint]:
        """Generate discrete points along all edges at fixed intervals"""
        points = []
        point_id = 0

        for edge_id in range(len(self.road_network.edges)):
            edge_length = self.road_network.get_edge_length(edge_id)
            num_segments = max(1, int(edge_length / self.point_interval))

            for i in range(num_segments + 1):
                t_param = i / num_segments
                x, y = self.road_network.get_edge_coordinates(edge_id, t_param)
                points.append(DiscretePoint(edge_id, t_param, x, y))
                point_id += 1
                
        return points

    def _define_spaces(self):
        """Define discrete action and observation spaces"""
        # Action space: each agent selects from discrete options
        action_spaces = []
        
        for agent in self.agent_manager.get_all_agents():
            if isinstance(agent, VehicleBaseStation):
                # VBS: select from discrete points
                action_spaces.append(spaces.Discrete(len(self.discrete_points)))
            elif isinstance(agent, FlyingBaseStation):
                # FBS: discrete adjustments for radius and angle
                # 9 possible actions: (delta_r, delta_theta) combinations
                action_spaces.append(spaces.Discrete(9))
        
        self.action_space = spaces.Tuple(action_spaces) if action_spaces else spaces.Tuple([])

        # Observation space: position, coverage status, capacity info
        obs_dim = 4  # x, y, current_coverage/capacity, is_at_capacity

        obs_spaces = [spaces.Box(
            low=0.0 - self.max_fbs_radius,
            high=100.0 + self.max_fbs_radius,
            shape=(obs_dim,),
            dtype=np.float32
        ) for _ in self.agent_manager.get_all_agents()]

        self.observation_space = spaces.Tuple(obs_spaces)


    def reset(self, seed: Optional[int] = None, options: Optional[Dict] = None):
        """Reset the environment"""
        super().reset(seed=seed)
        
        self.current_step = 0
        self.last_coverage = 0
        
        # Reset dots
        self._generate_dots()
        
        # Reset agents to random positions
        for agent in self.agent_manager.get_all_agents():
            if isinstance(agent, VehicleBaseStation):
                # Move VBS to random discrete point
                random_point = np.random.choice(self.discrete_points)
                agent.current_edge_id = random_point.edge_id
                agent.t_param = random_point.t_param
                agent.cartesian_coordinates = (random_point.x, random_point.y)
                agent.covered_dots.clear()
                agent.total_dots_covered = 0
                agent.movement_count = 0
                # Update connected FBS
                agent._update_connected_fbs()
            elif isinstance(agent, FlyingBaseStation):
                # Reset FBS to random position
                agent.radius = np.random.uniform(0, agent.maximum_radius)
                agent.theta = np.random.uniform(0, 2 * np.pi)
                agent.cartesian_coordinates = agent._calculate_absolute_position()
                agent.covered_dots.clear()
                agent.total_dots_covered = 0
                agent.movement_count = 0

        # Reset dot coverage
        for dot in self.dots:
            dot.covered = False
            dot.covered_by = None

        # Update coverage after reset
        self._update_coverage()
        
        return self._get_observations(), {}

    def step(self, actions):
        """Execute one environment step with discrete actions"""
        self.current_step += 1
        
        # Apply discrete actions to agents
        self._apply_discrete_actions(actions)
        
        # Update coverage
        self._update_coverage()
        
        # Calculate reward
        reward = self._calculate_reward()
        
        # Check termination conditions
        terminated = self._is_terminated()
        truncated = self.current_step >= self.max_steps
        
        # Get observations
        observations = self._get_observations()
        
        # Additional info
        info = {
            "step": self.current_step,
            "total_coverage": self._get_total_coverage(),
            "coverage_ratio": self._get_coverage_ratio(),
            "agent_utilization": self._get_agent_utilization()
        }
        
        return observations, reward, terminated, truncated, info

    def _apply_discrete_actions(self, actions):
        """Apply discrete actions to all agents"""
        for i, (agent, action) in enumerate(zip(self.agent_manager.get_all_agents(), actions)):
            try:
                if isinstance(agent, VehicleBaseStation):
                    # VBS: move to selected discrete point
                    selected_point = self.discrete_points[action]
                    agent.current_edge_id = selected_point.edge_id
                    agent.t_param = selected_point.t_param
                    agent.cartesian_coordinates = (selected_point.x, selected_point.y)
                    agent.movement_count += 1
                    # Update connected FBS
                    agent._update_connected_fbs()
                    
                elif isinstance(agent, FlyingBaseStation):
                    # FBS: apply discrete adjustments
                    # Map action index to (delta_r, delta_theta)
                    action_map = {
                        0: (0, 0),           # No movement
                        1: (0.5, 0),         # Increase radius
                        2: (-0.5, 0),        # Decrease radius
                        3: (0, np.pi/8),     # Increase angle
                        4: (0, -np.pi/8),    # Decrease angle
                        5: (0.5, np.pi/8),   # Both increase
                        6: (0.5, -np.pi/8),  # Radius increase, angle decrease
                        7: (-0.5, np.pi/8),  # Radius decrease, angle increase
                        8: (-0.5, -np.pi/8)  # Both decrease
                    }
                    
                    delta_r, delta_theta = action_map[action]
                    agent.polar_motion(delta_r, delta_theta)
                    
            except Exception as e:
                print(f"Error applying action to agent {agent.id}: {e}")
                continue

    def _update_coverage(self):
        """Update dot coverage based on agent positions"""
        # Clear all coverage first
        for agent in self.agent_manager.get_all_agents():
            agent.covered_dots.clear()
            
        for dot in self.dots:
            dot.covered = False
            dot.covered_by = None

        # Assign coverage based on distance and capacity
        dot_indices = list(range(len(self.dots)))
        np.random.shuffle(dot_indices)
        
        for dot_idx in dot_indices:
            dot = self.dots[dot_idx]
            if dot.covered:
                continue
                
            # Try to cover with agents in random order
            agent_indices = list(range(len(self.agent_manager.get_all_agents())))
            np.random.shuffle(agent_indices)
            
            for agent_idx in agent_indices:
                agent = self.agent_manager.get_all_agents()[agent_idx]
                if agent.is_at_capacity:
                    continue
                    
                can_cover, distance = agent.can_cover_dot((dot.x, dot.y))
                if can_cover:
                    success = agent.cover_dot(dot.id, (dot.x, dot.y))
                    if success:
                        dot.covered = True
                        dot.covered_by = agent.id
                        break

    def _calculate_reward(self):
        """Calculate reward based on coverage and efficiency"""

        # coverage_ratio = self._get_coverage_ratio()
        # # coverage_reward = coverage_ratio - self.last_coverage
        # # self.last_coverage = coverage_ratio # * 0.2 + self.last_coverage  * 0.8
        # # Penalty for using too many agents
        # # agent_penalty = len(self.agent_manager.get_all_agents()) * 0.1
        #
        # # Efficiency bonus for high utilization
        # # utilizations = [agent.get_utilization_rate() for agent in self.agent_manager.get_all_agents()]
        # # utilization_bonus = np.mean(utilizations) * 10 if utilizations else 0
        #
        # total_reward = coverage_ratio ** 2 # - agent_penalty + utilization
        # return total_reward

        coverage_ratio = self._get_coverage_ratio()
        coverage_reward = coverage_ratio - self.last_coverage
        self.last_coverage = coverage_ratio # * 0.2 + self.last_coverage  * 0.8
        # Penalty for using too many agents
        # agent_penalty = len(self.agent_manager.get_all_agents()) * 0.1

        # Efficiency bonus for high utilization
        # utilizations = [agent.get_utilization_rate() for agent in self.agent_manager.get_all_agents()]
        # utilization_bonus = np.mean(utilizations) * 10 if utilizations else 0

        total_reward = coverage_reward - 0.001 # - agent_penalty + utilization
        return total_reward

    def _is_terminated(self):
        """Check if episode should terminate"""
        return self._get_coverage_ratio() >= 0.99

    def _get_observations(self):
        """Get observations for all agents"""
        observations = []
        
        for agent in self.agent_manager.get_all_agents():
            obs = np.array([
                agent.position[0],  # x coordinate
                agent.position[1],  # y coordinate
                agent.current_coverage / agent.capacity if agent.capacity > 0 else 0.0,  # coverage ratio
                1.0 if agent.is_at_capacity else 0.0  # capacity flag
            ], dtype=np.float32)
            observations.append(obs)
            
        return tuple(observations)

    def _generate_dots(self):
        self.dots = generate_dots(self.road_network, self.num_dots)


    def _get_total_coverage(self):
        """Get total number of covered dots"""
        return sum(1 for dot in self.dots if dot.covered)

    def _get_coverage_ratio(self):
        """Get ratio of covered dots"""
        return self._get_total_coverage() / len(self.dots) if self.dots else 0.0

    def _get_agent_utilization(self):
        """Get average agent utilization rate"""
        utilizations = [agent.get_utilization_rate() for agent in self.agent_manager.get_all_agents()]
        return np.mean(utilizations) if utilizations else 0.0

    def get_agent_count(self):
        """Get total number of agents"""
        return len(self.agent_manager.get_all_agents())

    def render(self, mode='human'):
        """Render the environment (simplified version)"""
        if mode == 'human':
            print(f"Step: {self.current_step}, Coverage: {self._get_total_coverage()}/{len(self.dots)}, "
                  f"Ratio: {self._get_coverage_ratio():.2f}")
        return None

    def close(self):
        """Clean up environment resources"""
        pass