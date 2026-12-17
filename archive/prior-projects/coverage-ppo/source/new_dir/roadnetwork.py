from typing import List, Dict, Tuple
from dataclasses import dataclass
import json
import math


@dataclass
class Vertex:
    id: int
    x: float
    y: float


@dataclass
class Edge:
    start_vertex_id: int
    end_vertex_id: int
    type: str
    params: Dict[str, float]


class RoadNetwork:
    def __init__(self):
        self.map_dim = None
        self.vertices: List[Vertex] = []
        self.edges: List[Edge] = []
        self.adjacency_list: Dict[int, List[int]] = {}
        

    def load_from_json(self, filepath: str):
        """Load road network from JSON file"""
        with open(filepath, 'r') as f:
            data = json.load(f)

        # defining the map
        self.map_dim = data["map_dim"]

        # Load vertices
        self.vertices = [Vertex(v["id"], v["x"], v["y"]) for v in data["vertices"]]

        # Load edges
        self.edges = [
            Edge(e["start_vertex_id"], e["end_vertex_id"], e["type"], e["params"])
            for e in data["edges"]
        ]

        # Build adjacency list
        self.build_adjacency_list()

    def save_to_json(self, filepath: str):
        """Save road network to JSON file"""
        data = {
            "map_dim": self.map_dim,
            "vertices": [{"id": v.id, "x": v.x, "y": v.y} for v in self.vertices],
            "edges": [
                {
                    "start_vertex_id": e.start_vertex_id,
                    "end_vertex_id": e.end_vertex_id,
                    "type": e.type,
                    "params": e.params
                }
                for e in self.edges
            ]
        }

        with open(filepath, 'w') as f:
            json.dump(data, f, indent=4)

    def build_adjacency_list(self):
        """Build adjacency list for graph navigation"""
        self.adjacency_list = {}
        for edge in self.edges:
            if edge.start_vertex_id not in self.adjacency_list:
                self.adjacency_list[edge.start_vertex_id] = []
            self.adjacency_list[edge.start_vertex_id].append(edge.end_vertex_id)

    def get_edge_coordinates(self, edge_id: int, traveled: float) -> Tuple[float, float]:
        """Get world coordinates from edge ID and progress parameter t"""
        if 0 > traveled > 1:
            raise ValueError('"traveled" must be between 0.0 to 1.0')
        edge = self.edges[edge_id]
        start_vertex = self.vertices[edge.start_vertex_id]
        end_vertex = self.vertices[edge.end_vertex_id]

        if edge.type == "line":
            # Linear interpolation
            x = start_vertex.x + traveled * (end_vertex.x - start_vertex.x)
            y = start_vertex.y + traveled * (end_vertex.y - start_vertex.y)
            position = (x, y)
            return position
        else:
            # For future extension to curves
            raise NotImplementedError(f"Edge type {edge.type} not implemented")

    @staticmethod
    def euclidean_distance(v1:Vertex, v2:Vertex) -> float:
        """Euclidean distance between two points"""
        return math.sqrt((v1.x - v2.x) ** 2 + (v1.y - v2.y) ** 2)

    def get_edge_length(self,edge_id: int) -> float:
        """Get length of edge with ID"""
        edge = self.edges[edge_id]
        start_vertex = self.vertices[edge.start_vertex_id]
        end_vertex = self.vertices[edge.end_vertex_id]

        if edge.type == "line":
        # Linear interpolation
            length = self.euclidean_distance(start_vertex, end_vertex)
            return length
        else:
            # For future extension to curves
            raise NotImplementedError(f"Edge type {edge.type} not implemented")

    def get_connected_edges(self, vertex_id: int) -> List[int]:
        """Get all edge IDs connected to a vertex"""
        connected_edges = []
        for i, edge in enumerate(self.edges):
            if edge.start_vertex_id == vertex_id:
                connected_edges.append(i)
        return connected_edges
