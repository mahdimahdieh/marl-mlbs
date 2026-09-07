import json
import torch
import argparse
from typing import Dict, List, Any
import os
import datetime
from collections import deque
import numpy as np

# Core & Infrastructure
from core.entities.agents import AgentManager, VehicleBaseStation, FlyingBaseStation
from infrastructure.graph.networkx_engine import NetworkXRoadEngine
from infrastructure.simulation.pywisim_adapter import PyWiSimAdapter
from infrastructure.tracking.tensorboard_tracker import TensorBoardTracker
from infrastructure.training.determinism import lock_determinism

# RL Layers
from rl.envs.pettingzoo_env import CoverageParallelEnv
from rl.agents.ppo_module import HeterogeneousPPOManager


def bootstrap_environment(config_path: str, graph_path: str):
    """Parses static configurations into the instantiated OOP engines."""
    graph_engine = NetworkXRoadEngine()
    graph_engine.load_from_json(graph_path)

    with open(config_path, "r") as f:
        config = json.load(f)

    manager = AgentManager()

    for v_cfg in config["vbs_agents"]:
        vbs = VehicleBaseStation(
            id=v_cfg["id"],
            capacity=v_cfg["capacity"],
            coverage_radius=v_cfg["coverage_radius"]
        )
        manager.register_vbs(vbs)
    manager.assign_home_branches(
        num_branches=3)  # hardcoded, bind to config["graph_settings"] if branch count becomes configurable

    for f_cfg in config["fbs_agents"]:
        fbs = FlyingBaseStation(
            id=f_cfg["id"],
            host_vbs_id=f_cfg["host_vbs_id"],
            capacity=f_cfg["capacity"],
            coverage_radius=f_cfg["coverage_radius"],
            maximum_distance=f_cfg["maximum_distance"],
        )
        manager.register_fbs(fbs)

    # Identity slots must be assigned only after both registries are complete.
    # Assigning them before FBS registration leaves every FBS at the dataclass
    # default (identity_index=0), making their one-hot identity observations
    # indistinguishable under the shared FBS policy.
    manager.assign_identity_indices()

    sim_adapter = PyWiSimAdapter(
        num_users=config["env_settings"]["num_users"],
        map_dimensions=graph_engine.get_map_dimension()
    )

    env_config = {
        "agent_manager": manager,
        "graph_engine": graph_engine,
        "sim_adapter": sim_adapter,
        "max_cycles": config["env_settings"]["max_cycles"],
        "termination_goal": config["env_settings"]["termination_goal"],
        "center_node_id": config.get("graph_settings", {}).get("center_node_id", 0),
        "max_slot_per_branch": config.get("graph_settings", {}).get("max_slots_per_branch", 10),
        "overlap_penalty_weight": config["hyperparameters"].get("overlap_penalty_weight", 0.20),
    }
    # Optional per-type local-sensing multipliers (env supplies defaults).
    env_settings = config["env_settings"]
    for key in ("vbs_sensing_radius_multiplier", "fbs_sensing_radius_multiplier"):
        if key in env_settings:
            env_config[key] = env_settings[key]

    return env_config, config["hyperparameters"], config


def _broadcast_bootstrap(vals: List[float], n_agents: int) -> List[float]:
    """Normalize a per-agent bootstrap-value list to exactly n_agents entries
    (covers the pre-reset case where get_value returns no agent values)."""
    if len(vals) == n_agents:
        return vals
    if len(vals) == 0:
        return [0.0] * n_agents
    return [vals[0]] * n_agents


def compute_gae(rewards: List[float], values: List[float], next_value: float, gamma: float = 0.99, lam: float = 0.95):
    """Calculates Generalized Advantage Estimation for stable Critic targets.

    next_value MUST be 0.0 only for a true terminal (absorbing) state; for a
    time-limit truncation pass the critic's own V(s_T) estimate, otherwise
    every max_cycles episode's value target is biased toward zero.
    """
    advantages = []
    last_gae_lam = 0

    # Append next_value for bootstrap calculation at terminal state
    values_extended = values + [next_value]

    for step in reversed(range(len(rewards))):
        delta = rewards[step] + gamma * values_extended[step + 1] - values_extended[step]
        last_gae_lam = delta + gamma * lam * last_gae_lam
        advantages.insert(0, last_gae_lam)

    returns = [adv + val for adv, val in zip(advantages, values)]
    return advantages, returns


def _save_models(ppo: "HeterogeneousPPOManager", save_dir: str, episode: int) -> None:
    os.makedirs(save_dir, exist_ok=True)

    torch.save(ppo.vbs_actor.state_dict(), os.path.join(save_dir, "vbs_actor.pt"))
    torch.save(ppo.fbs_actor.state_dict(), os.path.join(save_dir, "fbs_actor.pt"))
    torch.save(ppo.critic.state_dict(), os.path.join(save_dir, "critic.pt"))

    torch.save(ppo.vbs_actor.state_dict(), os.path.join(save_dir, f"vbs_actor_ep{episode}.pt"))
    torch.save(ppo.fbs_actor.state_dict(), os.path.join(save_dir, f"fbs_actor_ep{episode}.pt"))
    torch.save(ppo.critic.state_dict(), os.path.join(save_dir, f"critic_ep{episode}.pt"))

    print(f"Checkpoint saved {save_dir}/*.pt  [ep {episode}]")


def _save_best_models(ppo: "HeterogeneousPPOManager", save_dir: str,
                      episode: int, validation_coverage: float) -> None:
    """Persist the validation-selected policy separately from the last model."""
    torch.save(ppo.vbs_actor.state_dict(), os.path.join(save_dir, "best_vbs_actor.pt"))
    torch.save(ppo.fbs_actor.state_dict(), os.path.join(save_dir, "best_fbs_actor.pt"))
    torch.save(ppo.critic.state_dict(), os.path.join(save_dir, "best_critic.pt"))
    with open(os.path.join(save_dir, "best_checkpoint.json"), "w") as f:
        json.dump({"episode": episode, "validation_coverage": validation_coverage}, f, indent=2)
    print(f"New best checkpoint [ep {episode}] validation={validation_coverage:.2%}")


def _dump_metrics_history(save_dir: str, metrics_history: List[Dict[str, float]]) -> None:
    """A/B harness artifact: per-episode metrics so tools/ab_compare.py can
    diff two runs without TensorBoard."""
    with open(os.path.join(save_dir, "metrics_history.json"), "w") as f:
        json.dump(metrics_history, f)


def _evaluate_deterministic_coverage(env: CoverageParallelEnv,
                                     ppo: HeterogeneousPPOManager,
                                     seed_start: int, episodes: int,
                                     fixed_seed: bool = False) -> float:
    """Checkpoint validation using deterministic actors on a dedicated env."""
    coverages = []
    for index in range(episodes):
        seed = seed_start if fixed_seed else seed_start + index
        obs_dict, infos_dict = env.reset(seed=seed)
        while env.agents:
            actions = {}
            for agent_id in env.agents:
                if "vbs" not in agent_id:
                    continue
                obs = torch.tensor(obs_dict[agent_id], dtype=torch.float32)
                mask = torch.tensor(infos_dict[agent_id]["action_mask"], dtype=torch.float32)
                actions[agent_id] = ppo.get_deterministic_action(obs, "vbs", action_mask=mask)
            for agent_id in env.agents:
                if "fbs" not in agent_id:
                    continue
                host_id = env.agent_manager.fbs_registry[env._get_raw_id(agent_id)].host_vbs_id
                next_x, next_y = env.preview_vbs_world_coords(
                    f"vbs_{host_id}", actions[f"vbs_{host_id}"])
                obs = torch.tensor(
                    env.augment_fbs_obs(obs_dict[agent_id], next_x, next_y),
                    dtype=torch.float32,
                )
                mask = torch.tensor(infos_dict[agent_id]["action_mask"], dtype=torch.float32)
                actions[agent_id] = ppo.get_deterministic_action(obs, "fbs", action_mask=mask)
            obs_dict, _, terminations, truncations, infos_dict = env.step(actions)
            if ((terminations and all(terminations.values()))
                    or (truncations and all(truncations.values()))):
                break
        coverages.append(float(env.last_true_coverage))
    return float(np.mean(coverages)) if coverages else 0.0


def main():
    parser = argparse.ArgumentParser(description="Train VBS/FBS Base Stations")
    parser.add_argument("--config", type=str, default="config/simulation_config.json")
    parser.add_argument("--graph", type=str, default="config/graph_map.json")
    parser.add_argument("--episodes", type=int, default=2000)
    parser.add_argument("--save-dir", type=str, default="models")
    parser.add_argument("--save-every", type=int, default=250)
    parser.add_argument("--log-every", type=int, default=10,
                        help="Console print cadence. TensorBoard logs EVERY episode.")
    parser.add_argument("--seed", type=int, default=42,
                        help="seed for full reproducibility / overfitting baseline.")
    parser.add_argument("--overfit", action="store_true",
                        help="freeze the spatial distribution")
    parser.add_argument("--validation-seed-start", type=int, default=8000)
    parser.add_argument("--validation-episodes", type=int, default=20)
    parser.add_argument("--validation-every", type=int, default=100)
    parser.add_argument("--early-stop-min-episodes", type=int, default=750)
    parser.add_argument("--early-stop-patience", type=int, default=4,
                        help="Validation checks without a material improvement before stopping.")
    parser.add_argument("--early-stop-min-delta", type=float, default=0.002,
                        help="Minimum absolute validation-coverage gain (default: 0.2 percentage point).")
    parser.add_argument("--no-early-stopping", action="store_true")
    args = parser.parse_args()
    if args.validation_episodes < 1 or args.validation_every < 1:
        raise SystemExit("--validation-episodes and --validation-every must be >= 1")
    if args.early_stop_min_episodes < 1 or args.early_stop_patience < 1:
        raise SystemExit("early-stopping episode and patience values must be >= 1")
    if args.early_stop_min_delta < 0.0:
        raise SystemExit("--early-stop-min-delta must be non-negative")

    lock_determinism(args.seed)

    env_config, hp, raw_config = bootstrap_environment(args.config, args.graph)
    env = CoverageParallelEnv(env_config)
    validation_env_config, _, _ = bootstrap_environment(args.config, args.graph)
    validation_env = CoverageParallelEnv(validation_env_config)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Booting Training Loop on: {device.upper()}")

    # Derive ALL network I/O dimensions from the live env at startup so config
    # changes cascade automatically instead of crashing PPO's forward pass.
    vbs_agent_id = next(a for a in env.possible_agents if "vbs" in a)
    fbs_agent_id = next(a for a in env.possible_agents if "fbs" in a)

    vbs_obs_dim = env.observation_space(vbs_agent_id).shape[0]
    fbs_obs_dim = env.observation_space(fbs_agent_id).shape[0]
    vbs_action_dim = env.action_space(vbs_agent_id).n
    fbs_action_dim = env.action_space(fbs_agent_id).n
    global_extra_dim = env.global_extra_dim

    print(
        f"Network I/O | VBS: obs={vbs_obs_dim} act={vbs_action_dim}"
        f" | FBS: obs={fbs_obs_dim} act={fbs_action_dim} | Global: {global_extra_dim}"
    )

    ppo = HeterogeneousPPOManager(
        vbs_obs_dim=vbs_obs_dim,
        fbs_obs_dim=fbs_obs_dim,
        vbs_action_dim=vbs_action_dim,
        fbs_action_dim=fbs_action_dim,
        global_extra_dim=global_extra_dim,
        lr=hp["learning_rate"],
        device=device,
        critic_arch=hp.get("critic_arch", "deepsets"),
    )

    tracker = TensorBoardTracker(
        project_name="MARL-Network-Sim",
        config=raw_config,
        run_name="PPO-Y-Graph-MVP"
    )

    data_time = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    save_dir = os.path.join(args.save_dir, data_time)
    os.makedirs(save_dir, exist_ok=True)

    # Rolling windows, appended every episode below.
    reward_window = deque(maxlen=100)
    coverage_window = deque(maxlen=100)
    solve_window = deque(maxlen=100)  # 1.0 if the episode reached the true-coverage goal
    metrics_history: List[Dict[str, float]] = []
    validation_history: List[Dict[str, float]] = []
    best_validation_coverage = float("-inf")
    validations_without_improvement = 0
    stopped_early = False
    stop_reason = "maximum episodes reached"
    last_episode = 0

    # 2. Training Loop
    for episode in range(1, args.episodes + 1):
        last_episode = episode
        # Linear annealing prevents late-stage PPO updates from destroying an
        # already useful discrete placement policy.
        start_lr = float(hp["learning_rate"])
        final_lr = float(hp.get("final_learning_rate", start_lr))
        progress = (episode - 1) / max(args.episodes - 1, 1)
        current_lr = start_lr + progress * (final_lr - start_lr)
        ppo.set_learning_rate(current_lr)
        distribution_seed = args.seed if args.overfit else episode
        obs_dict, infos_dict = env.reset(seed=distribution_seed)

        # Per-agent GAE bookkeeping: the critic's per-agent values (below) are
        # captured at the same granularity as each agent's own rewards. Agent
        # order is captured once because env.get_global_state()'s stacking
        # order is fixed for the whole episode.
        vbs_agent_order = [a for a in env.agents if "vbs" in a]
        fbs_agent_order = [a for a in env.agents if "fbs" in a]

        # Task 4: maps every FBS row in get_global_state()'s fbs_feats to its
        # host VBS's row index in vbs_feats (fixed for the whole episode).
        fbs_host_vbs_indices = env.get_fbs_host_vbs_indices()

        # Isolated Buffers to prevent weight contamination
        buffers = {
            "vbs": {agent: {"obs": [], "actions": [], "logprobs": [], "rewards": [], "masks": [], "values": []} for
                    agent in env.agents if "vbs" in agent},
            "fbs": {agent: {"obs": [], "actions": [], "logprobs": [], "rewards": [], "masks": [], "values": []} for
                    agent in env.agents if "fbs" in agent}
        }
        episode_reward = 0.0

        # --- ROLLOUT PHASE ---
        joint_buffer = {
            "vbs_feats": [],
            "fbs_feats": [],
            "global_extra": [],
            "team_values": [],
            "team_rewards": [],
            "fbs_host_vbs_indices": fbs_host_vbs_indices,
        }
        terminations: Dict[str, bool] = {}
        truncations: Dict[str, bool] = {}

        while env.agents:
            actions = {}

            # VBS agents are processed FIRST so their committed action for this
            # step is known before FBS's get_action() call, letting each FBS
            # observe its host's NEXT position via env.preview_vbs_world_coords().
            for agent_id in env.agents:
                if "vbs" not in agent_id:
                    continue
                t_obs = torch.tensor(obs_dict[agent_id], dtype=torch.float32)
                t_mask = torch.tensor(infos_dict[agent_id]["action_mask"], dtype=torch.float32)

                action, logprob = ppo.get_action(t_obs, "vbs", action_mask=t_mask)
                actions[agent_id] = action

                buffers["vbs"][agent_id]["obs"].append(t_obs)
                buffers["vbs"][agent_id]["masks"].append(t_mask)
                buffers["vbs"][agent_id]["actions"].append(action)
                buffers["vbs"][agent_id]["logprobs"].append(logprob)

            for agent_id in env.agents:
                if "fbs" not in agent_id:
                    continue
                host_vbs_id = env.agent_manager.fbs_registry[env._get_raw_id(agent_id)].host_vbs_id
                next_x, next_y = env.preview_vbs_world_coords(f"vbs_{host_vbs_id}", actions[f"vbs_{host_vbs_id}"])

                t_obs = torch.tensor(
                    env.augment_fbs_obs(obs_dict[agent_id], next_x, next_y), dtype=torch.float32
                )
                t_mask = torch.tensor(infos_dict[agent_id]["action_mask"], dtype=torch.float32)

                action, logprob = ppo.get_action(t_obs, "fbs", action_mask=t_mask)
                actions[agent_id] = action

                buffers["fbs"][agent_id]["obs"].append(t_obs)
                buffers["fbs"][agent_id]["masks"].append(t_mask)
                buffers["fbs"][agent_id]["actions"].append(action)
                buffers["fbs"][agent_id]["logprobs"].append(logprob)

            vbs_feats, fbs_feats, global_extra = env.get_global_state()
            step_values = ppo.get_value(
                torch.tensor(vbs_feats, dtype=torch.float32).unsqueeze(0),
                torch.tensor(fbs_feats, dtype=torch.float32).unsqueeze(0),
                torch.tensor(global_extra, dtype=torch.float32).unsqueeze(0),
                fbs_host_vbs_indices=fbs_host_vbs_indices,
            )
            joint_buffer["vbs_feats"].append(vbs_feats)
            joint_buffer["fbs_feats"].append(fbs_feats)
            joint_buffer["global_extra"].append(global_extra)
            joint_buffer["team_values"].append(step_values["team"])

            # Per-agent value, at the SAME granularity as the per-agent reward
            # each agent will receive this same step.
            for i, agent_id in enumerate(vbs_agent_order):
                buffers["vbs"][agent_id]["values"].append(step_values["vbs"][i])
            for i, agent_id in enumerate(fbs_agent_order):
                buffers["fbs"][agent_id]["values"].append(step_values["fbs"][i])

            next_obs_dict, rewards_dict, terminations, truncations, next_infos_dict = env.step(actions)

            for agent_id in actions.keys():
                agent_type = "vbs" if "vbs" in agent_id else "fbs"
                buffers[agent_type][agent_id]["rewards"].append(rewards_dict[agent_id])
                episode_reward += rewards_dict[agent_id]

            joint_buffer["team_rewards"].append(float(np.mean(list(rewards_dict.values()))))

            obs_dict = next_obs_dict
            infos_dict = next_infos_dict

        # --- OPTIMIZATION PHASE ---
        # env.last_true_coverage is the unique-user set-union metric (the RL
        # objective); agent_manager.get_total_efficiency() is a different,
        # capacity-saturation diagnostic that double-counts users.
        final_efficiency = env.last_true_coverage

        # Distinguish a true terminal from a time-limit truncation: truncated
        # episodes bootstrap with the critic's V(s_T), terminated with 0.0.
        episode_terminated = bool(terminations) and all(terminations.values())
        episode_truncated = bool(truncations) and all(truncations.values()) and not episode_terminated

        if episode_truncated:
            f_vbs, f_fbs, f_extra = env.get_global_state()
            bootstrap_value = ppo.get_value(
                torch.tensor(f_vbs, dtype=torch.float32).unsqueeze(0),
                torch.tensor(f_fbs, dtype=torch.float32).unsqueeze(0),
                torch.tensor(f_extra, dtype=torch.float32).unsqueeze(0),
                fbs_host_vbs_indices=fbs_host_vbs_indices,
            )
        else:
            bootstrap_value = {
                "team": 0.0,
                "vbs": [0.0] * len(vbs_agent_order),
                "fbs": [0.0] * len(fbs_agent_order),
            }
        bootstrap_vbs = _broadcast_bootstrap(bootstrap_value["vbs"], len(vbs_agent_order))
        bootstrap_fbs = _broadcast_bootstrap(bootstrap_value["fbs"], len(fbs_agent_order))

        batch_vbs = {"obs": [], "actions": [], "logprobs": [], "advantages": [], "masks": []}
        batch_fbs = {"obs": [], "actions": [], "logprobs": [], "advantages": [], "masks": []}

        # GAE per agent, each baselined by its own value trajectory; the
        # (returns, values) lists are transposed into (T, n_agents) matrices
        # below for the critic update.
        vbs_returns_by_agent, vbs_values_by_agent = [], []
        for i, agent_id in enumerate(vbs_agent_order):
            data = buffers["vbs"][agent_id]
            if len(data["rewards"]) == 0:
                continue
            advs, rets = compute_gae(data["rewards"], data["values"], next_value=bootstrap_vbs[i])
            batch_vbs["obs"].extend(data["obs"])
            batch_vbs["masks"].extend(data["masks"])
            batch_vbs["actions"].extend(data["actions"])
            batch_vbs["logprobs"].extend(data["logprobs"])
            batch_vbs["advantages"].extend(advs)
            vbs_returns_by_agent.append(rets)
            vbs_values_by_agent.append(data["values"])

        fbs_returns_by_agent, fbs_values_by_agent = [], []
        for i, agent_id in enumerate(fbs_agent_order):
            data = buffers["fbs"][agent_id]
            if len(data["rewards"]) == 0:
                continue
            advs, rets = compute_gae(data["rewards"], data["values"], next_value=bootstrap_fbs[i])
            batch_fbs["obs"].extend(data["obs"])
            batch_fbs["masks"].extend(data["masks"])
            batch_fbs["actions"].extend(data["actions"])
            batch_fbs["logprobs"].extend(data["logprobs"])
            batch_fbs["advantages"].extend(advs)
            fbs_returns_by_agent.append(rets)
            fbs_values_by_agent.append(data["values"])

        actor_diagnostics = {"vbs": {}, "fbs": {}}
        if len(batch_vbs["obs"]) > 0:
            actor_diagnostics["vbs"] = ppo.update_actor(
                batch_vbs, "vbs", clip_coef=hp["clip_coef"], ent_coef=hp["ent_coef"],
                ppo_epochs=hp["ppo_epochs"], batch_size=hp["batch_size"],
                target_kl=hp.get("target_kl"))
        if len(batch_fbs["obs"]) > 0:
            actor_diagnostics["fbs"] = ppo.update_actor(
                batch_fbs, "fbs", clip_coef=hp["clip_coef"], ent_coef=hp["ent_coef"],
                ppo_epochs=hp["ppo_epochs"], batch_size=hp["batch_size"],
                target_kl=hp.get("target_kl"))

        # Critic: team_head keeps its own scalar-per-step GAE pass; vbs/fbs
        # returns and values are transposed from (n_agents, T) to (T, n_agents)
        # so each row lines up with the corresponding per-step feats rows.
        _, team_returns = compute_gae(joint_buffer["team_rewards"], joint_buffer["team_values"],
                                      next_value=bootstrap_value["team"])
        vbs_returns = [list(row) for row in zip(*vbs_returns_by_agent)] if vbs_returns_by_agent else []
        vbs_values = [list(row) for row in zip(*vbs_values_by_agent)] if vbs_values_by_agent else []
        fbs_returns = [list(row) for row in zip(*fbs_returns_by_agent)] if fbs_returns_by_agent else []
        fbs_values = [list(row) for row in zip(*fbs_values_by_agent)] if fbs_values_by_agent else []

        critic_diagnostics = ppo.update_critic({
            "vbs_feats": joint_buffer["vbs_feats"],
            "fbs_feats": joint_buffer["fbs_feats"],
            "global_extra": joint_buffer["global_extra"],
            "team_values": joint_buffer["team_values"], "team_returns": team_returns,
            "vbs_values": vbs_values, "vbs_returns": vbs_returns,
            "fbs_values": fbs_values, "fbs_returns": fbs_returns,
            "fbs_host_vbs_indices": fbs_host_vbs_indices,
        }, vf_coef=hp["vf_coef"], ppo_epochs=hp["ppo_epochs"], batch_size=hp["batch_size"])

        # --- LOGGING PHASE ---
        # Windows and TensorBoard update EVERY episode; console printing stays
        # at --log-every to avoid flooding stdout.
        reward_window.append(episode_reward)
        coverage_window.append(final_efficiency)
        solve_window.append(1.0 if episode_terminated else 0.0)

        roll_reward_mean = sum(reward_window) / len(reward_window)
        roll_coverage_mean = sum(coverage_window) / len(coverage_window)
        roll_solve_rate = sum(solve_window) / len(solve_window)

        validation_coverage = None
        should_validate = episode % args.validation_every == 0 or episode == args.episodes
        if should_validate:
            validation_coverage = _evaluate_deterministic_coverage(
                validation_env, ppo,
                seed_start=(args.seed if args.overfit else args.validation_seed_start),
                episodes=(1 if args.overfit else args.validation_episodes),
                fixed_seed=args.overfit,
            )
            validation_history.append({
                "episode": episode,
                "coverage": validation_coverage,
                "seed_start": args.seed if args.overfit else args.validation_seed_start,
                "episodes": 1 if args.overfit else args.validation_episodes,
            })
            improvement = validation_coverage - best_validation_coverage
            if validation_coverage > best_validation_coverage:
                best_validation_coverage = validation_coverage
                _save_best_models(ppo, save_dir, episode, validation_coverage)
            if improvement > args.early_stop_min_delta:
                validations_without_improvement = 0
            else:
                validations_without_improvement += 1

            if (not args.no_early_stopping
                    and episode >= args.early_stop_min_episodes
                    and validations_without_improvement >= args.early_stop_patience):
                stopped_early = True
                stop_reason = (
                    f"validation coverage improved by no more than "
                    f"{args.early_stop_min_delta:.4f} for "
                    f"{validations_without_improvement} checks"
                )

        metrics = {
            "Reward/Episode": episode_reward,
            # Raw episode_reward sums over a variable-length rollout, so
            # Per_Step gives a length-normalized view alongside it.
            "Reward/Per_Step": (episode_reward / env.step_count) if env.step_count else 0.0,
            "Reward/Rolling100": roll_reward_mean,
            "Coverage/Episode": final_efficiency,
            "Coverage/Rolling100": roll_coverage_mean,
            "Coverage/SolveRate_Rolling100": roll_solve_rate,
            "Diagnostics/Episode_Length": env.step_count,
            "Diagnostics/Capacity_Utilization": env_config["agent_manager"].get_capacity_utilization(),
            "Diagnostics/Truncated": 1.0 if episode_truncated else 0.0,
            "Optimization/Learning_Rate": current_lr,
            "Policy/VBS_Normalized_Entropy": actor_diagnostics["vbs"].get("normalized_entropy", 0.0),
            "Policy/FBS_Normalized_Entropy": actor_diagnostics["fbs"].get("normalized_entropy", 0.0),
            "Policy/VBS_Entropy": actor_diagnostics["vbs"].get("entropy", 0.0),
            "Policy/FBS_Entropy": actor_diagnostics["fbs"].get("entropy", 0.0),
            "Policy/VBS_MaxProbability": actor_diagnostics["vbs"].get("max_probability", 0.0),
            "Policy/FBS_MaxProbability": actor_diagnostics["fbs"].get("max_probability", 0.0),
            "Policy/VBS_ApproxKL": actor_diagnostics["vbs"].get("approx_kl", 0.0),
            "Policy/FBS_ApproxKL": actor_diagnostics["fbs"].get("approx_kl", 0.0),
            "Policy/VBS_ClipFraction": actor_diagnostics["vbs"].get("clip_fraction", 0.0),
            "Policy/FBS_ClipFraction": actor_diagnostics["fbs"].get("clip_fraction", 0.0),
            "Optimization/VBS_EpochsRun": actor_diagnostics["vbs"].get("epochs_run", 0.0),
            "Optimization/FBS_EpochsRun": actor_diagnostics["fbs"].get("epochs_run", 0.0),
            "Critic/Loss": critic_diagnostics.get("loss", 0.0),
            "EarlyStopping/ChecksWithoutImprovement": float(validations_without_improvement),
        }
        if validation_coverage is not None:
            metrics["Validation/Coverage"] = validation_coverage
        tracker.log_episode(metrics, step=episode)
        metrics_history.append(metrics)

        if episode % args.log_every == 0:
            print(
                f"Episode: {episode:4d} | "
                f"Coverage: {final_efficiency:.2%} (avg100: {roll_coverage_mean:.2%}) | "
                f"Reward: {episode_reward:.2f} (avg100: {roll_reward_mean:.2f}) | "
                f"Solve100: {roll_solve_rate:.1%} | "
                f"Length: {env.step_count}"
            )
        should_save = episode % args.save_every == 0 or episode == args.episodes or stopped_early
        if should_save:
            _save_models(ppo, save_dir, episode)
            _dump_metrics_history(save_dir, metrics_history)
            with open(os.path.join(save_dir, "validation_history.json"), "w") as f:
                json.dump(validation_history, f, indent=2)

        if stopped_early:
            print(
                f"Early stopping at episode {episode}: {stop_reason}. "
                f"Best deterministic validation coverage={best_validation_coverage:.2%}"
            )
            break

    if not stopped_early and last_episode % args.save_every != 0:
        _save_models(ppo, save_dir, last_episode)  # Stable final aliases.
    _dump_metrics_history(save_dir, metrics_history)
    with open(os.path.join(save_dir, "training_summary.json"), "w") as f:
        json.dump({
            "completed": True,
            "status": "early_stopped" if stopped_early else "max_episodes",
            "episodes_completed": last_episode,
            "episodes_requested": args.episodes,
            "best_validation_coverage": best_validation_coverage,
            "stop_reason": stop_reason,
        }, f, indent=2)
    print("Training Complete. Models saved. Run inference.py to visualize.")
    tracker.close()
    print("Training Complete. Models ready for PyWiSim Evaluation.")


if __name__ == "__main__":
    main()
