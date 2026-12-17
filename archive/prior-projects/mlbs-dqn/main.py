import numpy as np
import math
import random
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
import json
import os
from collections import deque
from typing import Dict, List, Tuple

class GraphCoverageEnv:
    def __init__(self, 
                 map_data: Dict, 
                 dots_data: List[List[float]], 
                 discretization_step: float = 1.0,
                 max_steps: int = 50):
        
        self.map_data = map_data
        self.raw_dots = np.array(dots_data)
        self.max_steps = max_steps
        self.step_count = 0
        
        # Map Parsing & Discretization
        self.vertices = {v['id']: (v['x'], v['y']) for v in map_data['vertices']}
        self.edges = map_data['edges']
        self.adj = {} 
        self.edge_waypoints = [] 
        self.map_w = 100.0
        self.map_h = 100.0
        
        self._build_graph_and_discretize(discretization_step)
        
        # Agent Configs
        self.fbs_r_step = 2.0
        self.fbs_theta_step = np.pi / 16
        self.fbs_max_radius = 30.0
        
        # Coverage Configs
        self.vbs_coverage_radius = 15.0
        self.fbs_coverage_radius = 25.0 
        
        # State Tracking
        self.vbs_edge_idx = 0
        self.vbs_point_idx = 0
        self.vbs_direction = 1 # 1 or -1
        self.fbs_r = 0.0
        self.fbs_theta = 0.0

    def _build_graph_and_discretize(self, step_size):
        # Build Adjacency List
        temp_adj = {}
        for i, edge in enumerate(self.edges):
            u, v = edge['start_vertex_id'], edge['end_vertex_id']
            if u not in temp_adj: temp_adj[u] = []
            if v not in temp_adj: temp_adj[v] = []
            temp_adj[u].append(i) 
            temp_adj[v].append(i) 
        self.adj = {k: sorted(v) for k, v in temp_adj.items()}

        # Discretize Edges (Strictly Interior Points)
        for edge in self.edges:
            p1 = np.array(self.vertices[edge['start_vertex_id']])
            p2 = np.array(self.vertices[edge['end_vertex_id']])
            dist = np.linalg.norm(p2 - p1)
            
            # Calculate number of interior points
            # We want at least 1 point per edge.
            num_interior = max(1, int(dist / step_size))
            
            # Generate (num_interior + 2) points, so we can strip the 2 endpoints
            # Example: if num_interior=1, we gen 3 points: Start, Mid, End. We keep Mid.
            all_points = np.linspace(p1, p2, num_interior + 2)
            interior_points = all_points[1:-1]
            
            self.edge_waypoints.append(interior_points)

    def reset(self):
        self.step_count = 0
        
        # Randomize VBS start
        self.vbs_edge_idx = np.random.randint(len(self.edges))
        num_points = len(self.edge_waypoints[self.vbs_edge_idx])
        self.vbs_point_idx = np.random.randint(num_points)
        
        # Initialize Direction based on placement
        # If placed at the very end of the array, assume we are facing "backwards" (-1)
        if self.vbs_point_idx == num_points - 1:
            self.vbs_direction = -1
        else:
            self.vbs_direction = 1
            
        # Randomize FBS
        self.fbs_r = np.random.uniform(5.0, self.fbs_max_radius)
        self.fbs_theta = np.random.uniform(0, 2*np.pi)
        
        return self._get_obs()

    def _get_obs(self):
        vbs_pos = self.edge_waypoints[self.vbs_edge_idx][self.vbs_point_idx]
        fbs_x = vbs_pos[0] + self.fbs_r * np.cos(self.fbs_theta)
        fbs_y = vbs_pos[1] + self.fbs_r * np.sin(self.fbs_theta)
        
        obs = np.array([
            vbs_pos[0] / self.map_w,
            vbs_pos[1] / self.map_h,
            fbs_x / self.map_w,
            fbs_y / self.map_h,
            self.fbs_r / self.fbs_max_radius,
            self.fbs_theta / (2*np.pi)
        ], dtype=np.float32)
        return obs

    def step(self, action_idx):
        self.step_count += 1
        
        # Decode Action
        vbs_action = action_idx // 4  # 0=Back, 1=Stay, 2=Fwd
        fbs_action = action_idx % 4   
        
        # --- VBS Movement Logic ---
        current_edge_pts = self.edge_waypoints[self.vbs_edge_idx]
        max_idx = len(current_edge_pts) - 1
        
        if vbs_action == 2: # Forward (Move in current direction)
            new_idx = self.vbs_point_idx + self.vbs_direction
            
            # Check for Transition
            if new_idx > max_idx or new_idx < 0:
                # We are attempting to move OFF the edge.
                # Identify the vertex we are approaching.
                curr_edge = self.edges[self.vbs_edge_idx]
                if self.vbs_direction == 1:
                    pivot_vertex = curr_edge['end_vertex_id']
                else:
                    pivot_vertex = curr_edge['start_vertex_id']
                
                self._transition_edge(pivot_vertex)
            else:
                self.vbs_point_idx = new_idx
                
        elif vbs_action == 0: # Backward (Retreat)
            new_idx = self.vbs_point_idx - self.vbs_direction
            
            # Clamp to edge limits (cannot retreat off the edge backwards in this logic)
            if new_idx > max_idx:
                self.vbs_point_idx = max_idx
            elif new_idx < 0:
                self.vbs_point_idx = 0
            else:
                self.vbs_point_idx = new_idx

        # --- FBS Movement ---
        if fbs_action == 0: self.fbs_r = min(self.fbs_r + self.fbs_r_step, self.fbs_max_radius)
        elif fbs_action == 1: self.fbs_r = max(self.fbs_r - self.fbs_r_step, 0.0)
        elif fbs_action == 2: self.fbs_theta = (self.fbs_theta + self.fbs_theta_step) % (2*np.pi)
        elif fbs_action == 3: self.fbs_theta = (self.fbs_theta - self.fbs_theta_step) % (2*np.pi)
            
        # --- Reward Calculation ---
        vbs_pos = self.edge_waypoints[self.vbs_edge_idx][self.vbs_point_idx]
        fbs_global = vbs_pos + np.array([self.fbs_r * np.cos(self.fbs_theta), self.fbs_r * np.sin(self.fbs_theta)])
        
        dists_vbs = np.linalg.norm(self.raw_dots - vbs_pos, axis=1)
        dists_fbs = np.linalg.norm(self.raw_dots - fbs_global, axis=1)
        
        covered_mask = (dists_vbs <= self.vbs_coverage_radius) | (dists_fbs <= self.fbs_coverage_radius)
        coverage_pct = np.mean(covered_mask)
        
        reward = coverage_pct * 10 - 0.00001
        done = self.step_count >= self.max_steps
        
        return self._get_obs(), reward, done, {}

    def _transition_edge(self, pivot_vertex_id):
        connected_edges = self.adj[pivot_vertex_id]
        
        # Cycle to next edge
        try:
            curr_idx = connected_edges.index(self.vbs_edge_idx)
            next_edge_idx = connected_edges[(curr_idx + 1) % len(connected_edges)]
        except ValueError:
            next_edge_idx = connected_edges[0]
            
        self.vbs_edge_idx = next_edge_idx
        next_edge_def = self.edges[next_edge_idx]
        
        # Set Position and Direction on new edge
        # If pivot is START of new edge, we start at idx 0, Direction +1
        if next_edge_def['start_vertex_id'] == pivot_vertex_id:
            self.vbs_point_idx = 0
            self.vbs_direction = 1 
        # If pivot is END of new edge, we start at idx MAX, Direction -1
        else:
            self.vbs_point_idx = len(self.edge_waypoints[next_edge_idx]) - 1
            self.vbs_direction = -1
            
    def get_covered_mask(self):
        vbs_pos = self.edge_waypoints[self.vbs_edge_idx][self.vbs_point_idx]
        fbs_global = vbs_pos + np.array([self.fbs_r * np.cos(self.fbs_theta), self.fbs_r * np.sin(self.fbs_theta)])
        dists_vbs = np.linalg.norm(self.raw_dots - vbs_pos, axis=1)
        dists_fbs = np.linalg.norm(self.raw_dots - fbs_global, axis=1)
        return (dists_vbs <= self.vbs_coverage_radius) | (dists_fbs <= self.fbs_coverage_radius)

# --- 2. Agent ---
class DQN(nn.Module):
    def __init__(self, input_dim, output_dim):
        super(DQN, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 256), # Widened layer for better capacity
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, output_dim)
        )
    def forward(self, x): return self.net(x)

class DQNAgent:
    def __init__(self, state_dim, action_dim):
        self.model = DQN(state_dim, action_dim)
        self.target_model = DQN(state_dim, action_dim)
        self.target_model.load_state_dict(self.model.state_dict())
        
        # Optimized Learning Rate
        self.optimizer = optim.Adam(self.model.parameters(), lr=5e-4)
        self.criterion = nn.MSELoss()
        
        self.gamma = 0.95
        self.epsilon = 1.0
        self.epsilon_min = 0.1
        self.epsilon_decay = 0.9999
        
        self.memory = deque(maxlen=10000) # Increased memory
        self.batch_size = 64
        self.action_dim = action_dim

    def act(self, state):
        if np.random.rand() <= self.epsilon: return np.random.randint(self.action_dim)
        with torch.no_grad(): 
            return torch.argmax(self.model(torch.FloatTensor(state).unsqueeze(0))).item()

    def remember(self, s, a, r, ns, d): 
        self.memory.append((s, a, r, ns, d))

    def replay(self):
        if len(self.memory) < self.batch_size: return
        batch = random.sample(self.memory, self.batch_size)
        s, a, r, ns, d = zip(*batch)
        
        s = torch.FloatTensor(np.array(s))
        a = torch.LongTensor(a).unsqueeze(1)
        r = torch.FloatTensor(r).unsqueeze(1)
        ns = torch.FloatTensor(np.array(ns))
        d = torch.FloatTensor(d).unsqueeze(1)
        
        curr_q = self.model(s).gather(1, a)
        with torch.no_grad():
            next_q = self.target_model(ns).max(1)[0].unsqueeze(1)
            target_q = r + (1 - d) * self.gamma * next_q
        
        loss = self.criterion(curr_q, target_q)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        
        if self.epsilon > self.epsilon_min: self.epsilon *= self.epsilon_decay
    
    def update_target(self): 
        self.target_model.load_state_dict(self.model.state_dict())

# --- 3. Visualization & Runners ---

def run_step_by_step_test(agent, env):
    """Visualizes a single test run with enhanced plots"""
    state = env.reset()
    done = False
    
    coverage_history = []
    vbs_path_x, vbs_path_y = [], []
    fbs_path_x, fbs_path_y = [], []
    
    print("\n--- Running Evaluation Episode ---")
    while not done:
        with torch.no_grad():
            action = torch.argmax(agent.model(torch.FloatTensor(state).unsqueeze(0))).item()
        next_state, reward, done, _ = env.step(action)
        
        # Reward is 0-10, we want percentage 0-100
        coverage_history.append(reward * 10) 
        
        # De-normalize
        vbs_x, vbs_y = next_state[0] * env.map_w, next_state[1] * env.map_h
        fbs_x, fbs_y = next_state[2] * env.map_w, next_state[3] * env.map_h
        
        vbs_path_x.append(vbs_x); vbs_path_y.append(vbs_y)
        fbs_path_x.append(fbs_x); fbs_path_y.append(fbs_y)
        state = next_state

    # --- Plotting ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 7))
    
    # Plot 1: Coverage over Time
    ax1.plot(coverage_history, linewidth=2, color='#2ca02c')
    ax1.set_title("Coverage Optimization", fontsize=12, fontweight='bold')
    ax1.set_xlabel("Time Step")
    ax1.set_ylabel("Users Covered (%)")
    ax1.grid(True, linestyle='--', alpha=0.7)
    ax1.set_ylim(0, 105)
    
    # Plot 2: Final Map State
    # Draw Edges
    for edge in env.edges:
        p1 = env.vertices[edge['start_vertex_id']]
        p2 = env.vertices[edge['end_vertex_id']]
        ax2.plot([p1[0], p2[0]], [p1[1], p2[1]], 'k-', lw=2, alpha=0.3)
    
    # Draw Paths
    ax2.plot(vbs_path_x, vbs_path_y, color='blue', linestyle='--', linewidth=1, alpha=0.5, label='VBS Path')
    ax2.plot(fbs_path_x, fbs_path_y, color='red', linestyle='--', linewidth=1, alpha=0.5, label='FBS Path')

    # Draw Final Positions
    final_vbs_pos = (vbs_path_x[-1], vbs_path_y[-1])
    final_fbs_pos = (fbs_path_x[-1], fbs_path_y[-1])
    
    # Draw Coverage Circles
    vbs_circle = plt.Circle(final_vbs_pos, env.vbs_coverage_radius, color='blue', alpha=0.15)
    fbs_circle = plt.Circle(final_fbs_pos, env.fbs_coverage_radius, color='red', alpha=0.15)
    vbs_border = plt.Circle(final_vbs_pos, env.vbs_coverage_radius, color='blue', fill=False, ls='--')
    fbs_border = plt.Circle(final_fbs_pos, env.fbs_coverage_radius, color='red', fill=False, ls='--')
    
    ax2.add_patch(vbs_circle); ax2.add_patch(vbs_border)
    ax2.add_patch(fbs_circle); ax2.add_patch(fbs_border)
    
    # Draw Users (Color coded)
    covered_mask = env.get_covered_mask()
    dots = env.raw_dots
    ax2.scatter(dots[~covered_mask, 0], dots[~covered_mask, 1], c='gray', s=20, alpha=0.6, label='Uncovered')
    ax2.scatter(dots[covered_mask, 0], dots[covered_mask, 1], c='#2ca02c', s=35, marker='*', label='Covered')
    
    # Draw Agents
    ax2.plot(final_vbs_pos[0], final_vbs_pos[1], 'bo', markersize=8, markeredgecolor='white', label='VBS')
    ax2.plot(final_fbs_pos[0], final_fbs_pos[1], 'ro', markersize=8, markeredgecolor='white', label='FBS')

    ax2.set_title(f"Final Configuration (Coverage: {coverage_history[-1]:.1f}%)", fontsize=12, fontweight='bold')
    ax2.legend(loc='lower left', fontsize=8)
    ax2.set_xlim(0, 100); ax2.set_ylim(0, 100)
    ax2.set_aspect('equal') # CRITICAL for correct circle rendering
    
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":

    # Load Data
    with open('map.json', 'r') as f: map_data = json.load(f)
    with open('dots.json', 'r') as f: dots_data = json.load(f)

    # Init
    env = GraphCoverageEnv(map_data, dots_data)
    agent = DQNAgent(state_dim=6, action_dim=12)
    
    # Training Loop
    episodes = 500
    rewards_history = []
    avg_rewards = []
    
    print(f"Training on {len(dots_data)} users for {episodes} episodes...")
    
    for e in range(episodes):
        state = env.reset()
        total_reward = 0
        done = False
        
        while not done:
            action = agent.act(state)
            next_state, reward, done, _ = env.step(action)
            agent.remember(state, action, reward, next_state, done)
            state = next_state
            total_reward += reward
            agent.replay()
            
        agent.update_target()
        rewards_history.append(total_reward)
        
        # Calculate Moving Average
        avg_r = np.mean(rewards_history[-20:]) if len(rewards_history) > 20 else np.mean(rewards_history)
        avg_rewards.append(avg_r)
        
        if e % 20 == 0: 
            print(f"Episode {e:3d} | Avg Reward: {avg_r:.1f} | Epsilon: {agent.epsilon:.2f}")

    # Plot Training Curve
    plt.figure(figsize=(10, 5))
    plt.plot(rewards_history, alpha=0.3, color='gray', label='Raw Reward')
    plt.plot(avg_rewards, color='blue', linewidth=2, label='Moving Avg (20 eps)')
    plt.title("Training Progress")
    plt.xlabel("Episode"); plt.ylabel("Total Reward Score")
    plt.legend(); plt.grid(True, alpha=0.3)
    plt.show()

    # Run Test
    run_step_by_step_test(agent, env)
