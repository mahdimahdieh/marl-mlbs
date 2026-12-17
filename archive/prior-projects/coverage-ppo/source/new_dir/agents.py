from typing import Tuple, Set, List, Optional, Dict
import math
import random
from enum import Enum

from roadnetwork import RoadNetwork

# --- Constants ---
DEFAULT_MAX_RADIUS_CHANGE = math.pi / 20
DEFAULT_VBS_SPEED = 1.0
DEFAULT_VBS_MIN_LENGTH_CHANGE = 0.0

# --- Helper Methods ---

def clip(value, lower, upper):
    return max(lower, min(value, upper))

def sign(x) -> float:
    return (x > 0) - (x < 0)

# --- Helper Class ---
class MovementDirection(Enum):
    FORWARD = 1
    BACKWARD = -1


class BaseStation:
    """Parent class for all base stations"""

    def __init__(self,
                 bs_id: int,
                 capacity: int,
                 maximum_coverage: float,
                 cartesian_coordinates: Tuple[float, float]):
        self.id = bs_id
        self.cartesian_coordinates = cartesian_coordinates
        self.capacity = capacity
        self.maximum_coverage = maximum_coverage
        self.covered_dots: Set[int] = set()

        # Tracking
        self.total_dots_covered = 0
        self.movement_count = 0

    @staticmethod
    def euclidean_distance(pos1: Tuple[float, float],
                           pos2: Tuple[float, float]
                           ) -> float:
        """Calculate Euclidean distance between two points"""
        x1, y1 = pos1
        x2, y2 = pos2
        return math.sqrt((x1 - x2) ** 2 + (y1 - y2) ** 2)

    def can_cover_dot(self,
                      dot_position: Tuple[float, float]
                      ) -> Tuple[bool, float]:
        """Check if dot can be covered considering capacity and distance"""
        if len(self.covered_dots) >= self.capacity:
            return False, float('inf')

        distance = self.euclidean_distance(self.cartesian_coordinates, 
                                           dot_position)
        return distance <= self.maximum_coverage, distance

    def cover_dot(self, dot_id: int, 
                  dot_position: Tuple[float, float]
                  ) -> bool:
        """Attempt to cover a dot, returns success status"""
        can_cover, distance = self.can_cover_dot(dot_position)

        if can_cover and dot_id not in self.covered_dots:
            self.covered_dots.add(dot_id)
            self.total_dots_covered += 1
            return True
        return False

    def uncover_dot(self, dot_id: int) -> bool:
        """Remove a dot from coverage, returns success status"""
        if dot_id in self.covered_dots:
            self.covered_dots.remove(dot_id)
            return True
        return False

    def get_coverage_efficiency(self) -> float:
        """Calculate coverage efficiency (0 to 1)"""
        if self.capacity > 0:
            return len(self.covered_dots) / self.capacity
        else:
            return 0.0

    # Property accessors
    @property
    def position(self) -> Tuple[float, float]:
        return self.cartesian_coordinates

    @property
    def current_coverage(self) -> int:
        return len(self.covered_dots)

    @property
    def is_at_capacity(self) -> bool:
        return len(self.covered_dots) >= self.capacity

    def get_state_dict(self) -> Dict:
        """Get complete state dictionary for serialization"""
        return {
            'id': self.id,
            'position': self.cartesian_coordinates,
            'capacity': self.capacity,
            'max_coverage': self.maximum_coverage,
            'covered_dots': list(self.covered_dots),
            'coverage_count': len(self.covered_dots),
        }


class FlyingBaseStation(BaseStation):
    """Flying Base Station"""

    def __init__(self,
                 bs_id: int,
                 capacity: int,
                 maximum_radius: float,
                 maximum_coverage: float,
                 vbs_reference_position: Tuple[float, float],
                 max_radius_change: Optional[float] = None,
                 max_angle_change: Optional[float] = DEFAULT_MAX_RADIUS_CHANGE,
                 ):

        # Initialize polar coordinates relative to VBS
        self.maximum_radius = maximum_radius
        self.minimum_radius = 0
        self.radius = random.uniform(0, maximum_radius)
        self.theta = random.uniform(0, 2 * math.pi)

        self.vbs_reference = vbs_reference_position

        # Calculate absolute position
        absolute_position = self._calculate_absolute_position()
        super().__init__(bs_id,
                         capacity,
                         maximum_coverage,
                         absolute_position)

        # Movement constraints
        if max_radius_change is not None:
            self.max_delta_r = max_radius_change
        else:
            self.max_delta_r = maximum_radius / 10
            
        self.max_delta_theta = max_angle_change

    def _calculate_absolute_position(self) -> Tuple[float, float]:
        """Calculate absolute position from polar coordinates"""
        x = self.vbs_reference[0] + self.radius * math.cos(self.theta)
        y = self.vbs_reference[1] + self.radius * math.sin(self.theta)
        return x, y

    def update_reference_position(self,
                                  new_vbs_position: Tuple[float, float]
                                  ) -> None:
        """Update reference position when VBS moves"""
        self.vbs_reference = new_vbs_position
        self.cartesian_coordinates = self._calculate_absolute_position()
        self._validate_covered_dots()

    def polar_motion(self, delta_r: float, delta_theta: float) -> Tuple[float, float]:
        """Execute movement in polar coordinates with constraints"""
        # Apply movement constraints
        delta_r = clip(delta_r,
                       -self.max_delta_r,
                       self.max_delta_r)

        # Update position
        self.radius = clip(self.radius + delta_r,
                           self.minimum_radius,
                           self.maximum_radius)
        self.theta = (self.theta + delta_theta) % (2 * math.pi)

        # Update absolute position
        self.cartesian_coordinates = self._calculate_absolute_position()

        # Validate current coverage
        self._validate_covered_dots()

        self.movement_count += 1
        return self.get_polar_coordinates()

    def _validate_covered_dots(self) -> None:
        for dot in self.covered_dots:
            if not self.can_cover_dot(dot):
                self.uncover_dot(dot)

    def get_polar_coordinates(self) -> Tuple[float, float]:
        return self.radius, self.theta

    def get_relative_position(self) -> Tuple[float, float]:
        """Get position relative to VBS"""
        return self.radius * math.cos(self.theta), self.radius * math.sin(self.theta)

    def get_state_dict(self) -> Dict:
        """Enhanced state dictionary with FBS-specific info"""
        base_state = super().get_state_dict()
        base_state.update({
            'polar_coordinates': (self.radius, self.theta),
            'relative_position': self.get_relative_position(),
            'maximum_radius': self.maximum_radius,
            'vbs_reference': self.vbs_reference
        })
        return base_state


class VehicleBaseStation(BaseStation):
    """Vehicle Base Station"""

    def __init__(self,
                 bs_id: int,
                 capacity: int,
                 maximum_coverage: float,
                 roadnetwork: RoadNetwork,
                 maximum_length_change: float,
                 minimum_length_change: Optional[float] = DEFAULT_VBS_MIN_LENGTH_CHANGE,
                 movement_speed: Optional[float] = DEFAULT_VBS_SPEED
                 ):

        self.roadnetwork = roadnetwork
        self.movement_speed = movement_speed
        self.minimum_length_change = minimum_length_change
        self.maximum_length_change = maximum_length_change

        self.direction = MovementDirection.FORWARD

        # Initialize random position on road network
        self._initialize_random_position()

        # Update VBS position
        self.cartesian_coordinates = self._get_current_position()

        super().__init__(bs_id, capacity, maximum_coverage, self.cartesian_coordinates)

        # Connected FBS stations
        self.connected_fbs: List[FlyingBaseStation] = []

        # Navigation state
        self.visited_edges: Set[int] = {self.current_edge_id}
        self.total_distance_traveled = 0.0
        self.t_param: int = 0

    def _initialize_random_position(self) -> None:
        """Initialize at random position on road network"""
        if not self.roadnetwork.edges:
            raise ValueError("Road network has no edges")

        self.current_edge_id = random.randint(0, len(self.roadnetwork.edges))
        self.traveled_distance = random.uniform(0, self.roadnetwork.get_edge_length(self.current_edge_id))

        # Normalize to [0, 1] range for parametric coordinates
        edge_length = self.roadnetwork.get_edge_length(self.current_edge_id)
        self.t_param = self.traveled_distance / edge_length if edge_length > 0 else 0.0

    def _get_current_position(self) -> Tuple[float, float]:
        """Get current world coordinates"""
        return self.roadnetwork.get_edge_coordinates(self.current_edge_id, self.t_param)

    def linear_motion(self, delta_t: float) -> Tuple[float, float]:
        """
        Movement along road network with proper edge transitions
        Supports both forward and backward movement
        """
        movement_direction = sign(delta_t)
        remaining_movement = abs(delta_t) * self.movement_speed
        remaining_movement = clip(remaining_movement, self.minimum_length_change, self.maximum_length_change)

        while remaining_movement > 0:
            edge_length = self.roadnetwork.get_edge_length(self.current_edge_id)

            # Calculate remaining distance on current edge
            if movement_direction > 0:  # Forward
                remaining_on_edge = (1 - self.t_param) * edge_length
            else:  # Backward
                remaining_on_edge = self.t_param * edge_length

            if remaining_movement <= remaining_on_edge:
                # Movement completed within current edge
                self.t_param += movement_direction * (remaining_movement / edge_length)
                self.traveled_distance += movement_direction * remaining_movement
                self.total_distance_traveled += remaining_movement
                break
            else:
                # Move to edge boundary and transition to next edge
                self.t_param = 1.0 if movement_direction > 0 else 0.0
                self.traveled_distance += movement_direction * remaining_on_edge
                self.total_distance_traveled += remaining_on_edge
                remaining_movement -= remaining_on_edge

                # Transition to next edge
                if not self.transition_to_next_edge(movement_direction):
                    # No valid transition, stop at boundary
                    break

        # Update position and validate coverage
        self.cartesian_coordinates = self._get_current_position()
        self._update_connected_fbs()
        self._validate_covered_dots()

        self.movement_count += 1
        self.visited_edges.add(self.current_edge_id)

        return self.cartesian_coordinates

    def transition_to_next_edge(self, direction: float) -> bool:
        """
        Transition to adjacent edge, returns success status
        Must implemented by environment
        """
        pass
        # current_edge = self.roadnetwork.edges[self.current_edge_id]
        #
        # if direction > 0:  # Moving forward
        #     next_vertex_id = current_edge.end_vertex_id
        # else:  # Moving backward
        #     next_vertex_id = current_edge.start_vertex_id
        #
        # # Get connected edges (excluding current edge)
        # connected_edges = self.roadnetwork.get_connected_edges(next_vertex_id)
        # connected_edges = [e for e in connected_edges if e != self.current_edge_id]
        #
        # if not connected_edges:
        #     return False  # Dead end
        #
        # next_edge = self._choose_random_edge(connected_edges)
        #
        # # Set up new edge
        # self.current_edge_id = next_edge
        # new_edge_length = self.roadnetwork.get_edge_length(next_edge)
        #
        # if direction > 0:  # Continuing forward
        #     self.t_param = 0.0
        #     self.traveled_distance = 0.0
        # else:  # Continuing backward (now moving forward on new edge)
        #     self.t_param = 1.0
        #     self.traveled_distance = new_edge_length
        #
        # return True

    @staticmethod
    def _choose_random_edge(connected_edges: List[int]) -> int:
        return random.choice(connected_edges)

    def _update_connected_fbs(self) -> None:
        """Update reference positions for all connected FBS"""
        for fbs in self.connected_fbs:
            fbs.update_reference_position(self.cartesian_coordinates)

    def _validate_covered_dots(self) -> None:
        """Remove dots that are no longer covered due to movement"""
        # This should be implemented with actual dot validation from environment
        pass

    def connect_fbs(self, fbs: FlyingBaseStation) -> bool:
        """Connect a Flying Base Station to this VBS"""
        if fbs not in self.connected_fbs:
            self.connected_fbs.append(fbs)
            fbs.update_reference_position(self.cartesian_coordinates)
            return True
        return False

    def disconnect_fbs(self, fbs: FlyingBaseStation) -> bool:
        """Disconnect a Flying Base Station"""
        if fbs in self.connected_fbs:
            self.connected_fbs.remove(fbs)
            return True
        return False

    def get_navigation_state(self) -> Dict:
        """Get navigation-related state information"""
        return {
            'current_edge_id': self.current_edge_id,
            't_parameter': self.t_param,
            'traveled_distance': self.traveled_distance,
            'total_distance_traveled': self.total_distance_traveled,
            'visited_edges_count': len(self.visited_edges),
            'direction': self.direction.name
        }

    def get_state_dict(self) -> Dict:
        """Enhanced state dictionary with VBS-specific info"""
        base_state = super().get_state_dict()
        base_state.update({
            'navigation': self.get_navigation_state(),
            'connected_fbs_count': len(self.connected_fbs),
            'connected_fbs': [fbs.id for fbs in self.connected_fbs]
        })
        return base_state


class AgentManager:
    """Manager class for coordinating multiple agents"""

    def __init__(self):
        self.vbs_list: List[VehicleBaseStation] = []
        self.fbs_list: List[FlyingBaseStation] = []
        self.agent_dict: Dict[int, BaseStation] = {}

    def add_vbs(self, vbs: VehicleBaseStation) -> None:
        """Add a Vehicle Base Station"""
        self.vbs_list.append(vbs)
        self.agent_dict[vbs.id] = vbs

    def add_fbs(self, fbs: FlyingBaseStation) -> None:
        """Add a Flying Base Station"""
        self.fbs_list.append(fbs)
        self.agent_dict[fbs.id] = fbs

    def get_agent(self, agent_id: int) -> Optional[BaseStation]:
        """Get agent by ID"""
        return self.agent_dict.get(agent_id)

    def get_all_agents(self) -> List[BaseStation]:
        """Get all agents"""
        return list(self.agent_dict.values())

    def get_coverage_statistics(self) -> Dict:
        """Get comprehensive coverage statistics"""
        total_coverage = sum(agent.current_coverage for agent in self.get_all_agents())
        total_capacity = sum(agent.capacity for agent in self.get_all_agents())

        return {
            'total_agents': len(self.get_all_agents()),
            'total_vbs': len(self.vbs_list),
            'total_fbs': len(self.fbs_list),
            'total_coverage': total_coverage,
            'total_capacity': total_capacity,
            'coverage_ratio': total_coverage / total_capacity if total_capacity > 0 else 0.0,
        }