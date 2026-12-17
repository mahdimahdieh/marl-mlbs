# environment_discrete.py
import gymnasium as gym
from gymnasium import spaces
import numpy as np
from typing import Dict, List, Tuple, Optional, Any
import matplotlib.pyplot as plt
from dataclasses import dataclass
import json
import random
from collections import deque
import os

from roadnetwork import RoadNetwork, Vertex, Edge
from agents import VehicleBaseStation, FlyingBaseStation, AgentManager, MovementDirection


@dataclass
class DiscretePoint:
    edge_id: int
    t_param: float
    x: float
    y: float
    id: int = None  # Unique identifier for the point


class MultiAgentCoverageEnv(gym.Env):
    """Multi-Agent Coverage Environment with Discrete Action Space"""

    metadata = {'render_modes': ['human', 'rgb_array'], 'render_fps': 4}

    def __init__(self,
                 num_dots: int = 100,
                 num_steps: int = 50,
                 point_interval: float = 2.0,
                 render_mode: Optional[str] = None,
                 seed: int = 42,
                 config_file: Optional[str] = None,
                 dots_file: Optional[str] = './dots_config.json'):

        super().__init__()

        # Set seeds for reproducibility
        self.seed = seed
        np.random.seed(seed)
        random.seed(seed)

        # Environment parameters
        self.num_dots = num_dots
        self.num_steps = num_steps
        self.point_interval = point_interval
        self.render_mode = render_mode
        self.current_step = 0

        # Initialize road network
        self.road_network = self._create_default_road_network()
        if config_file:
            self.road_network.load_from_json(config_file)

        # Generate discrete points for VBS movement
        self.discrete_points = self._generate_discrete_points()
        self.num_points = len(self.discrete_points)

        # Initialize dots
        self.dots_file = dots_file
        self.dots = self._load_or_generate_dots()

        self.covered_dots = set()

        # Initialize agents (2 VBS, 2 FBS)
        self.agents = AgentManager()
        self._initialize_agents()

        # Define action space
        # We need to create a single action space that SB3 supports
        # Options: MultiDiscrete (for VBS) + Box (for FBS) needs to be combined

        # Since SB3 doesn't support Dict spaces, we'll create a Box space
        # with all actions concatenated and normalize them

        # Action vector: [vbs1_idx_normalized, vbs2_idx_normalized, fbs1_delta_r, fbs1_delta_theta, fbs2_delta_r, fbs2_delta_theta]
        # Normalize VBS indices to [0, 1]
        # FBS actions are already in their ranges

        self.action_space = spaces.Box(
            low=np.array([0.0, 0.0, -1.0, -np.pi / 4, -1.0, -np.pi / 4], dtype=np.float32),
            high=np.array([1.0, 1.0, 1.0, np.pi / 4, 1.0, np.pi / 4], dtype=np.float32),
            dtype=np.float32
        )

        # Define observation space
        # For each agent: position (x, y), coverage_count (normalized), global_coverage_ratio, step_counter (normalized)
        obs_low = np.zeros(14, dtype=np.float32)
        obs_high = np.ones(14, dtype=np.float32)
        obs_high[0:8] = 100.0  # Position coordinates (map is 0-100)
        self.observation_space = spaces.Box(
            low=obs_low,
            high=obs_high,
            dtype=np.float32
        )

        # Initialize rendering
        if self.render_mode == 'human':
            self.fig, self.ax = plt.subplots(figsize=(10, 8))
            self.scatter_dots = None
            self.scatter_covered = None
            self.lines_edges = []
            self.scatter_vbs = None
            self.scatter_fbs = None
            self.text_info = None

        # Tracking
        self.coverage_history = []
        self.reward_history = []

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
            # Edge(1, 0, "line", {}),
            Edge(2, 1, "line", {}),
            # Edge(1, 2, "line", {}),
            Edge(3, 1, "line", {}),
            # Edge(1, 3, "line", {}),
        ]
        roadnetwork.build_adjacency_list()
        return roadnetwork

    def _generate_discrete_points(self) -> List[DiscretePoint]:
        """Generate discrete points along road network edges"""
        points = []
        point_id = 0

        # REDUCE RESOLUTION for easier learning
        target_total_points = 50  # Instead of hundreds/thousands

        # Calculate total road length
        total_length = 0
        for edge_id in range(len(self.road_network.edges)):
            total_length += self.road_network.get_edge_length(edge_id)

        # Generate points proportionally
        for edge_id in range(len(self.road_network.edges)):
            edge_length = self.road_network.get_edge_length(edge_id)
            num_points_on_edge = max(1, int((edge_length / total_length) * target_total_points))

            for i in range(num_points_on_edge):
                t_param = i / max(1, num_points_on_edge - 1)
                x, y = self.road_network.get_edge_coordinates(edge_id, t_param)
                points.append(DiscretePoint(edge_id, t_param, x, y, point_id))
                point_id += 1

        return points

    def _load_or_generate_dots(self) -> List[Tuple[float, float]]:
        """Load dots from file or generate and save"""
        if self.dots_file and os.path.exists(self.dots_file):
            print(f"Loading dots from {self.dots_file}")
            with open(self.dots_file, 'r') as f:
                data = json.load(f)
                # Convert list of lists to list of tuples
                return [tuple(dot) for dot in data]
        else:
            dots = self._generate_dots()
            if self.dots_file:
                os.makedirs(os.path.dirname(self.dots_file), exist_ok=True)
                with open(self.dots_file, 'w') as f:
                    json.dump(dots, f)
                print(f"Saved dots to {self.dots_file}")
            return dots

    def _generate_dots(self) -> List[Tuple[float, float]]:
        """Generate random dots within map boundaries"""
        dots = []
        map_dim = self.road_network.map_dim

        for _ in range(self.num_dots):
            x = np.random.uniform(map_dim[0][0], map_dim[1][0])
            y = np.random.uniform(map_dim[0][1], map_dim[1][1])
            dots.append((x, y))

        return dots

    def _initialize_agents(self):
        """Initialize 2 VBS and 2 FBS agents"""
        # Create VBS agents
        vbs1 = VehicleBaseStation(
            bs_id=0,
            capacity=1000,
            maximum_coverage=15,
            roadnetwork=self.road_network,
            movement_speed=1.0,
            minimum_length_change=0.0,
            maximum_length_change=2.0
        )

        vbs2 = VehicleBaseStation(
            bs_id=1,
            capacity=1000,
            maximum_coverage=15,
            roadnetwork=self.road_network,
            movement_speed=1.0,
            minimum_length_change=0.0,
            maximum_length_change=2.0
        )

        # Create FBS agents (connected to VBS)
        fbs1 = FlyingBaseStation(
            bs_id=2,
            capacity=1000,
            maximum_radius=15,
            maximum_coverage=30,
            vbs_reference_position=vbs1.position,
            max_radius_change=1.0,
            max_angle_change=np.pi / 4
        )

        fbs2 = FlyingBaseStation(
            bs_id=3,
            capacity=1000,
            maximum_radius=15,
            maximum_coverage=30,
            vbs_reference_position=vbs2.position,
            max_radius_change=1.0,
            max_angle_change=np.pi / 4
        )

        # Connect FBS to VBS
        vbs1.connect_fbs(fbs1)
        vbs2.connect_fbs(fbs2)

        # Add agents to manager
        self.agents.add_vbs(vbs1)
        self.agents.add_vbs(vbs2)
        self.agents.add_fbs(fbs1)
        self.agents.add_fbs(fbs2)

    def _get_observation(self) -> np.ndarray:
        """Get current observation vector"""
        obs = []

        # Get agent positions and coverage counts
        agents = self.agents.get_all_agents()
        for agent in agents:
            # Normalize position to [0, 1] range (map is 0-100)
            x_norm = agent.position[0] / 100.0
            y_norm = agent.position[1] / 100.0
            # Normalize coverage count by capacity
            coverage_norm = agent.current_coverage / agent.capacity

            obs.extend([agent.position[0], agent.position[1], coverage_norm])

        # Global coverage ratio
        coverage_ratio = len(self.covered_dots) / self.num_dots
        obs.append(coverage_ratio)

        # Normalized step counter
        step_norm = self.current_step / self.num_steps
        obs.append(step_norm)

        return np.array(obs, dtype=np.float32)

    def _update_coverage(self):
        """Update coverage of all dots by all agents"""
        new_covered_dots = set()

        for dot_id, dot_position in enumerate(self.dots):
            for agent in self.agents.get_all_agents():
                can_cover, distance = agent.can_cover_dot(dot_position)
                if can_cover:
                    agent.cover_dot(dot_id, dot_position)
                    new_covered_dots.add(dot_id)
                    break  # Dot is covered by at least one agent

        # Update global coverage
        self.covered_dots = new_covered_dots

    def reset(self, seed: Optional[int] = None, options: Optional[Dict] = None) -> Tuple[np.ndarray, Dict]:
        """Reset the environment to initial state"""
        super().reset(seed=seed)

        if seed is not None:
            self.seed = seed
            np.random.seed(seed)
            random.seed(seed)

        # Reset step counter
        self.current_step = 0

        # Reset dots - USE CONSISTENT DOTS (do NOT regenerate)
        # self.dots = self._generate_dots()  # REMOVE THIS LINE
        self.covered_dots = set()

        # Reset agents
        self.agents = AgentManager()
        self._initialize_agents()

        # Initialize coverage
        self._update_coverage()

        # Reset tracking
        self.coverage_history = [len(self.covered_dots) / self.num_dots]
        self.reward_history = [0.0]

        # Get initial observation
        observation = self._get_observation()
        info = {
            'coverage_ratio': self.coverage_history[0],
            'agents_state': [agent.get_state_dict() for agent in self.agents.get_all_agents()]
        }

        return observation, info

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        """Execute one time step"""
        self.current_step += 1

        # Store previous coverage for reward calculation
        prev_coverage = len(self.covered_dots)

        # Parse action vector
        # Format: [vbs1_idx_normalized, vbs2_idx_normalized, fbs1_delta_r, fbs1_delta_theta, fbs2_delta_r, fbs2_delta_theta]

        # Convert normalized VBS indices back to discrete indices
        vbs1_idx = int(action[0] * (self.num_points - 1))
        vbs2_idx = int(action[1] * (self.num_points - 1))

        # Clamp to valid range
        vbs1_idx = np.clip(vbs1_idx, 0, self.num_points - 1)
        vbs2_idx = np.clip(vbs2_idx, 0, self.num_points - 1)

        # Get FBS actions
        fbs1_delta_r = action[2]
        fbs1_delta_theta = action[3]
        fbs2_delta_r = action[4]
        fbs2_delta_theta = action[5]

        # Execute VBS actions (teleport to discrete points)
        vbs_list = self.agents.vbs_list
        for i, vbs in enumerate(vbs_list):
            point_id = vbs1_idx if i == 0 else vbs2_idx
            if point_id < len(self.discrete_points):
                point = self.discrete_points[point_id]
                # Update VBS position to discrete point
                vbs.current_edge_id = point.edge_id
                vbs.t_param = point.t_param
                vbs.traveled_distance = point.t_param * vbs.roadnetwork.get_edge_length(point.edge_id)
                vbs.cartesian_coordinates = (point.x, point.y)

                # Update connected FBS reference positions
                vbs._update_connected_fbs()

        # Execute FBS actions (continuous movement)
        fbs_list = self.agents.fbs_list
        for i, fbs in enumerate(fbs_list):
            if i == 0:
                fbs.polar_motion(fbs1_delta_r, fbs1_delta_theta)
            else:
                fbs.polar_motion(fbs2_delta_r, fbs2_delta_theta)

        # Update coverage
        # Update coverage
        self._update_coverage()

        # Calculate reward - FIXED REWARD FUNCTION
        current_coverage = len(self.covered_dots)
        coverage_ratio = current_coverage / self.num_dots


        # Step penalty: very small to encourage efficiency
        step_penalty = -0.00001

        # Total reward
        reward = coverage_ratio + step_penalty



        # Check termination conditions
        terminated = self.current_step >= self.num_steps

        truncated = False

        # Update tracking
        self.coverage_history.append(coverage_ratio)
        self.reward_history.append(reward)

        # Get observation
        observation = self._get_observation()

        # Info dictionary
        info = {
            'coverage_ratio': coverage_ratio,
            'current_step': self.current_step,
            'agents_state': [agent.get_state_dict() for agent in self.agents.get_all_agents()],
            'coverage_history': self.coverage_history,
            'reward_history': self.reward_history,
            'action_used': {
                'vbs1_idx': vbs1_idx,
                'vbs2_idx': vbs2_idx,
                'fbs1_delta_r': fbs1_delta_r,
                'fbs1_delta_theta': fbs1_delta_theta,
                'fbs2_delta_r': fbs2_delta_r,
                'fbs2_delta_theta': fbs2_delta_theta
            }
        }

        print(reward)

        return observation, reward, terminated, truncated, info

    def render(self):
        """Render the environment"""
        if self.render_mode == 'human':
            self.ax.clear()

            # Plot road network
            for edge in self.road_network.edges:
                start = self.road_network.vertices[edge.start_vertex_id]
                end = self.road_network.vertices[edge.end_vertex_id]
                self.ax.plot([start.x, end.x], [start.y, end.y], 'gray', alpha=0.5, linewidth=2)

            # Plot discrete points
            points_x = [p.x for p in self.discrete_points]
            points_y = [p.y for p in self.discrete_points]
            self.ax.scatter(points_x, points_y, c='blue', alpha=0.1, s=10, label='Discrete Points')

            # Plot dots
            dots_x = [d[0] for d in self.dots]
            dots_y = [d[1] for d in self.dots]
            covered_x = [self.dots[i][0] for i in self.covered_dots]
            covered_y = [self.dots[i][1] for i in self.covered_dots]

            self.ax.scatter(dots_x, dots_y, c='red', alpha=0.3, s=20, label='Dots')
            self.ax.scatter(covered_x, covered_y, c='green', alpha=0.7, s=30, label='Covered Dots')

            # Plot agents
            agents = self.agents.get_all_agents()
            for agent in agents:
                if hasattr(agent, 'maximum_coverage'):
                    # Draw coverage circle
                    circle = plt.Circle(agent.position, agent.maximum_coverage,
                                        color='blue' if agent.id < 2 else 'orange',
                                        alpha=0.1, fill=True)
                    self.ax.add_patch(circle)

                # Draw agent
                color = 'blue' if agent.id < 2 else 'orange'
                marker = 's' if agent.id < 2 else '^'  # Square for VBS, triangle for FBS
                self.ax.scatter(agent.position[0], agent.position[1],
                                c=color, marker=marker, s=100, label=f'Agent {agent.id}')

            # Set plot properties
            self.ax.set_xlim(0, 100)
            self.ax.set_ylim(0, 100)
            self.ax.set_aspect('equal')
            self.ax.set_title(
                f'Multi-Agent Coverage Environment\nStep: {self.current_step}, Coverage: {len(self.covered_dots)}/{self.num_dots} ({len(self.covered_dots) / self.num_dots * 100:.1f}%)')
            self.ax.legend(loc='upper right', fontsize='small')
            self.ax.grid(True, alpha=0.3)

            plt.draw()
            plt.pause(0.1)

    def close(self):
        """Close the environment"""
        if self.render_mode == 'human':
            plt.close()

    def get_coverage_statistics(self) -> Dict:
        """Get comprehensive coverage statistics"""
        return self.agents.get_coverage_statistics()