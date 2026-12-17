from modules.roadnetwork import Vertex, Edge, RoadNetwork
from modules.discrete_grok import MultiAgentCoverageEnv
from modules.environment import FlyingBaseStation, VehicleBaseStation, AgentManager
from modules.roadnetwork import RoadNetwork
import numpy as np


def create_sample_environment():
    """Create a sample environment with custom agents"""
    # Create road network
    road_network = RoadNetwork()
    road_network.map_dim = ((0, 0), (100, 100))
    road_network.vertices = [
    Vertex(0, 0, 70),
    Vertex(1, 30, 50),
    Vertex(2, 100, 50),
    Vertex(3, 15, 25),
    ]
    road_network.edges = [
    Edge(0, 1, "line", {}),
    Edge(1, 0, "line", {}),
    Edge(2, 1, "line", {}),
    Edge(1, 2, "line", {}),
    Edge(3, 1, "line", {}),
    Edge(1, 3, "line", {}),
    ]
    road_network.build_adjacency_list()

    # Create agent manager and add agents
    agent_manager = AgentManager()

    # Create VBS agents
    vbs1 = VehicleBaseStation(
        bs_id=0,
        capacity=20,
        maximum_coverage=15,
        roadnetwork=road_network,
        movement_speed=1.0,
        minimum_length_change=0.0,
        maximum_length_change=2.0
    )

    vbs2 = VehicleBaseStation(
        bs_id=1,
        capacity=25,
        maximum_coverage=12,
        roadnetwork=road_network,
        movement_speed=1.0,
        minimum_length_change=0.0,
        maximum_length_change=2.0
    )

    agent_manager.add_vbs(vbs1)
    agent_manager.add_vbs(vbs2)

    # Create FBS agents and connect to VBS
    fbs1 = FlyingBaseStation(
        bs_id=2,
        capacity=15,
        maximum_radius=10,
        maximum_coverage=8,
        max_radius_change=1.0,
        max_angle_change=np.pi / 4,
        vbs_reference_position=vbs1.position
    )

    fbs2 = FlyingBaseStation(
        bs_id=3,
        capacity=20,
        maximum_radius=12,
        maximum_coverage=10,
        max_radius_change=1.5,
        max_angle_change=np.pi / 6,
        vbs_reference_position=vbs2.position
    )

    agent_manager.add_fbs(fbs1)
    agent_manager.add_fbs(fbs2)
    vbs1.connect_fbs(fbs1)
    vbs2.connect_fbs(fbs2)

    # Create environment
    env = MultiAgentCoverageEnv(
        num_dots=100,
        road_network=road_network,
        agent_manager=agent_manager,
        max_steps=500
    )

    return env
