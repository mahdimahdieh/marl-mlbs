#!/usr/bin/env python
"""
Baseline (reference) animation generation.

Runs the SAME experiment matrix used for the trained-model animations, but
drives the environment with non-learning baseline policies instead of a
checkpoint. This produces the reference videos/screenshots the trained-model
animations are compared against.

Policies
--------
random
    Uniform i.i.d. action per agent on every step (the "totally random"
    lower bound). Agents teleport around the placement space with no memory.

hill_climb
    Greedy coordinate ascent over the absolute placement space (VBS
    (branch, slot) x FBS offset zone) -- the same search
    `tools/ceiling_probe.py` uses for its ceiling estimate. Two modes:
      * incremental (default): one best single-agent move per environment
        step, so the climb is visible frame by frame.
      * round: a full single-agent + joint (host VBS, FBS) sweep per step
        (matches the probe's batched behaviour, converges almost instantly).
    Either way the rollout stops early once the placement stops changing.

Each rollout writes into animation/output_baselines/<policy>/<name>/:
    step_0000.png                    -- initial (unsolved) frame
    <name>_final.png                 -- terminal (solved/truncated/converged) frame
    <name>_seed<seed>.<fmt>          -- frame-by-frame solving video

Usage (from the repo root, using the project interpreter):
    /media/code/coverage-ppo/gym/bin/python animation/generate_baseline_animations.py \
        --runs all --policies random,hill_climb
"""

import argparse
import json
import os
import shutil
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")  # MUST be set before pygame import

import numpy as np  # noqa: E402

from animation.generate_animations import (  # noqa: E402
    EXPERIMENTS,
    assemble_video,
    patched_config_path,
)
from infrastructure.training.determinism import lock_determinism  # noqa: E402
from main import bootstrap_environment  # noqa: E402
from rl.envs.pettingzoo_env import CoverageParallelEnv  # noqa: E402
from tools.ceiling_probe import (  # noqa: E402
    _apply_placement,
    _current_rows,
    _row_for,
)


OUTPUT_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output_baselines")
RESULTS_DIR = os.path.join(ROOT, "results", "animations")
SUPPORTED_POLICIES = ("random", "hill_climb")


# --------------------------------------------------------------------------- #
# Environment construction (no checkpoint needed for baselines)
# --------------------------------------------------------------------------- #

def load_env(config_path, graph_path):
    env_config, _, _ = bootstrap_environment(config_path, graph_path)
    env = CoverageParallelEnv(env_config)
    env.sim_adapter.set_evaluation_mode(True)
    return env


# --------------------------------------------------------------------------- #
# Policies
# --------------------------------------------------------------------------- #

def random_actions(env, rng):
    """Totally random baseline: a fresh uniform action for every agent."""
    return {a: int(rng.integers(env.action_space(a).n)) for a in env.agents}


def _slots_per_branch(env):
    return int(env.max_slot_per_branch) + 1


def current_action(env, agent_id):
    """Encodes an agent's CURRENT placement back into its action index."""
    obj, is_vbs = env._get_agent_obj(agent_id)
    if is_vbs:
        if obj.current_slot_index == 0:
            return 0
        return (obj.current_branch_id - 1) * _slots_per_branch(env) + obj.current_slot_index
    return int(obj.current_offset_zone)


def greedy_round(env, cache):
    """One coordinate-ascent sweep over all agents' absolute placements.

    Mirrors tools/ceiling_probe.hill_climb's Phase 1 (single-agent moves, a VBS
    move carrying its tethered FBS) and Phase 2 (joint host+FBS moves), but
    returns the resulting action dict instead of running to convergence, so the
    caller can apply it as a single environment step. `cache` must be reset per
    episode because user coordinates change between resets.
    """
    agent_ids = list(env.agents)
    radii = np.array(
        [env._get_agent_obj(a)[0].coverage_radius for a in agent_ids], dtype=np.float32
    )
    num_users = env.sim_adapter.num_users
    idx_of = {a: i for i, a in enumerate(agent_ids)}

    placements = {a: current_action(env, a) for a in agent_ids}
    _apply_placement(env, placements)
    rows = _current_rows(env, agent_ids, radii)

    hosted_fbs = {}
    for a in agent_ids:
        obj, is_vbs = env._get_agent_obj(a)
        if not is_vbs:
            hosted_fbs.setdefault(f"vbs_{obj.host_vbs_id}", []).append(a)

    # -- Phase 1: single-agent best moves --------------------------------- #
    for agent_id in agent_ids:
        obj, is_vbs = env._get_agent_obj(agent_id)
        n_actions = env.action_space(agent_id).n
        affected = [agent_id] + (hosted_fbs.get(agent_id, []) if is_vbs else [])
        affected_idx = [idx_of[a] for a in affected]

        others_union = np.zeros(num_users, dtype=bool)
        for j, r in enumerate(rows):
            if j not in affected_idx:
                others_union |= r
        current_union = others_union.copy()
        for j in affected_idx:
            current_union |= rows[j]
        best_count = int(np.count_nonzero(current_union))
        best_action = placements[agent_id]
        best_rows = None

        for action in range(n_actions):
            if action == placements[agent_id]:
                continue
            cand_rows = [_row_for(env, agent_id, action, cache=cache)]
            if is_vbs:
                for f in hosted_fbs.get(agent_id, []):
                    cand_rows.append(
                        _row_for(env, f, placements[f], host_action_override=action, cache=cache)
                    )
            u = others_union.copy()
            for r in cand_rows:
                u |= r
            c = int(np.count_nonzero(u))
            if c > best_count:
                best_count, best_action, best_rows = c, action, cand_rows

        if best_action != placements[agent_id]:
            placements[agent_id] = best_action
            _apply_placement(env, placements)
            for a, r in zip(affected, best_rows):
                rows[idx_of[a]] = r

    # -- Phase 2: joint (host VBS, tethered FBS) pair moves --------------- #
    for vbs_id, fbs_list in hosted_fbs.items():
        if not fbs_list:
            continue
        affected = [vbs_id] + fbs_list
        affected_idx = [idx_of[a] for a in affected]

        others_union = np.zeros(num_users, dtype=bool)
        for j, r in enumerate(rows):
            if j not in affected_idx:
                others_union |= r
        current_union = others_union.copy()
        for j in affected_idx:
            current_union |= rows[j]
        best_count = int(np.count_nonzero(current_union))
        best_assignment = None

        n_vbs_actions = env.action_space(vbs_id).n
        n_fbs_actions = env.action_space(fbs_list[0]).n

        for v_act in range(n_vbs_actions):
            v_row = _row_for(env, vbs_id, v_act, cache=cache)
            base_f_rows = {
                f: _row_for(env, f, placements[f], host_action_override=v_act, cache=cache)
                for f in fbs_list
            }

            u = others_union | v_row
            for r in base_f_rows.values():
                u |= r
            c = int(np.count_nonzero(u))
            if c > best_count:
                best_count = c
                best_assignment = (v_act, {f: placements[f] for f in fbs_list})

            for f in fbs_list:
                for zone in range(n_fbs_actions):
                    if zone == placements[f]:
                        continue
                    u = others_union | v_row
                    for f2 in fbs_list:
                        u |= base_f_rows[f2] if f2 != f else _row_for(
                            env, f, zone, host_action_override=v_act, cache=cache
                        )
                    c = int(np.count_nonzero(u))
                    if c > best_count:
                        best_count = c
                        zones = {f2: placements[f2] for f2 in fbs_list}
                        zones[f] = zone
                        best_assignment = (v_act, zones)

        if best_assignment is not None:
            v_act, zones = best_assignment
            placements[vbs_id] = v_act
            for f, z in zones.items():
                placements[f] = z
            _apply_placement(env, placements)
            rows = _current_rows(env, agent_ids, radii)

    return placements


def greedy_best_move(env, cache):
    """Single best coordinate move across ALL agents (incremental hill climb).

    Unlike greedy_round (a full batched sweep), this examines every agent's
    candidate moves, applies only the one with the largest union-coverage gain,
    and returns. Because only the winning agent moves, coverage is strictly
    non-decreasing -- a monotone coordinate-ascent trajectory that animates the
    climb step by step.
    """
    agent_ids = list(env.agents)
    radii = np.array(
        [env._get_agent_obj(a)[0].coverage_radius for a in agent_ids], dtype=np.float32
    )
    num_users = env.sim_adapter.num_users
    idx_of = {a: i for i, a in enumerate(agent_ids)}

    placements = {a: current_action(env, a) for a in agent_ids}
    _apply_placement(env, placements)
    rows = _current_rows(env, agent_ids, radii)

    hosted_fbs = {}
    for a in agent_ids:
        obj, is_vbs = env._get_agent_obj(a)
        if not is_vbs:
            hosted_fbs.setdefault(f"vbs_{obj.host_vbs_id}", []).append(a)

    best = None  # (count, agent_id, action, affected, cand_rows)
    for agent_id in agent_ids:
        obj, is_vbs = env._get_agent_obj(agent_id)
        n_actions = env.action_space(agent_id).n
        affected = [agent_id] + (hosted_fbs.get(agent_id, []) if is_vbs else [])
        affected_idx = [idx_of[a] for a in affected]

        others_union = np.zeros(num_users, dtype=bool)
        for j, r in enumerate(rows):
            if j not in affected_idx:
                others_union |= r
        current_union = others_union.copy()
        for j in affected_idx:
            current_union |= rows[j]
        best_count = int(np.count_nonzero(current_union))

        for action in range(n_actions):
            if action == placements[agent_id]:
                continue
            cand_rows = [_row_for(env, agent_id, action, cache=cache)]
            if is_vbs:
                for f in hosted_fbs.get(agent_id, []):
                    cand_rows.append(
                        _row_for(env, f, placements[f], host_action_override=action, cache=cache)
                    )
            u = others_union.copy()
            for r in cand_rows:
                u |= r
            c = int(np.count_nonzero(u))
            if c > best_count and (best is None or c > best[0]):
                best = (c, agent_id, action, affected, cand_rows)

    if best is not None:
        _, agent_id, action, _affected, _cand = best
        placements[agent_id] = action
        _apply_placement(env, placements)

    return placements


# --------------------------------------------------------------------------- #
# One episode, saving every dashboard frame
# --------------------------------------------------------------------------- #

def run_episode_frames(env, policy, seed, frame_dir, hill_mode="incremental"):
    import pygame

    from visualization.pygame_renderer import PygameRenderer

    rng = np.random.default_rng(seed)
    cache = {} if policy == "hill_climb" else None
    move_fn = greedy_best_move if hill_mode == "incremental" else greedy_round

    obs_dict, infos_dict = env.reset(seed=seed)
    step = 0
    terminations, truncations = {}, {}
    total_reward = 0.0
    prev_actions = None
    converged = False

    renderer = PygameRenderer(map_dim=env.map_dim)
    renderer._last_rendered_step = -1  # force fresh sparkline for this episode

    def dump(step_idx):
        pygame.image.save(renderer.screen, os.path.join(frame_dir, f"step_{step_idx:04d}.png"))

    # Step 0: initial state, everything unsolved.
    renderer.render(env, 0, episode_done=False)
    dump(0)

    while env.agents:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                env.agents = []
                break
        if not env.agents:
            break

        if policy == "random":
            actions = random_actions(env, rng)
        else:
            actions = move_fn(env, cache)
            if prev_actions is not None and actions == prev_actions:
                # Placement fixed point reached. Keep stepping (no-op moves) to
                # max_cycles so the video matches the trained-model convention
                # of always showing the full 100-cycle budget when unsolved.
                converged = True
        prev_actions = actions

        pre_step_agents = list(env.agents)
        obs_dict, rewards_dict, terminations, truncations, infos_dict = env.step(actions)
        total_reward += float(np.mean(list(rewards_dict.values()))) if rewards_dict else 0.0
        step += 1

        episode_done = (bool(terminations) and all(terminations.values())) or (
            bool(truncations) and all(truncations.values())
        )
        if episode_done:
            env.agents = pre_step_agents  # keep agents visible for a final frame
        renderer.render(env, step, episode_done=episode_done)
        dump(step)
        if episode_done:
            break

    pygame.quit()
    terminated = bool(terminations) and all(terminations.values())
    truncated = bool(truncations) and all(truncations.values()) and not terminated
    return {
        "policy": policy,
        "hill_mode": hill_mode if policy == "hill_climb" else None,
        "seed": seed,
        "steps": step,
        "true_coverage": float(env.last_true_coverage),
        "total_reward": float(total_reward),
        "mean_reward_per_step": total_reward / step if step else 0.0,
        "terminated": terminated,
        "truncated": truncated,
        "converged": converged,
    }


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #

def main():
    ap = argparse.ArgumentParser(description="Generate baseline (random / hill-climb) animations")
    ap.add_argument("--runs", default="all", help="Comma-separated experiment names, or 'all'")
    ap.add_argument("--policies", default="random,hill_climb",
                    help="Comma-separated policies: %s, or 'all'" % ",".join(SUPPORTED_POLICIES))
    ap.add_argument("--formats", default="mp4", help="Comma-separated: mp4,gif")
    ap.add_argument("--hill-climb-mode", default="incremental",
                    choices=("incremental", "round"),
                    help="incremental: one best move per step (visual climb); "
                         "round: full sweep per step (fast convergence)")
    ap.add_argument("--fps", type=float, default=2.0, help="Output video framerate")
    args = ap.parse_args()

    names = sorted(EXPERIMENTS) if args.runs == "all" else [
        n.strip() for n in args.runs.split(",") if n.strip()]
    for n in names:
        if n not in EXPERIMENTS:
            raise SystemExit(f"Unknown experiment '{n}'. Known: {sorted(EXPERIMENTS)}")

    if args.policies == "all":
        policies = list(SUPPORTED_POLICIES)
    else:
        policies = [p.strip() for p in args.policies.split(",") if p.strip()]
    for p in policies:
        if p not in SUPPORTED_POLICIES:
            raise SystemExit(f"Unknown policy '{p}'. Known: {SUPPORTED_POLICIES}")

    formats = [f for f in args.formats.split(",") if f]
    os.makedirs(OUTPUT_ROOT, exist_ok=True)
    summary_all = {}

    for policy in policies:
        for name in names:
            exp = EXPERIMENTS[name]
            print(f"\n=== [{policy}] {name} :: {exp['comment']} ===")
            for seed in exp["seeds"]:
                lock_determinism(seed)
                cfg_path = patched_config_path(exp["config"], exp["users"])
                env = load_env(cfg_path, exp["graph"])

                out_dir = os.path.join(OUTPUT_ROOT, policy, name)
                os.makedirs(out_dir, exist_ok=True)
                frame_dir = os.path.join(out_dir, "_frames")
                os.makedirs(frame_dir, exist_ok=True)

                result = run_episode_frames(env, policy, seed, frame_dir, args.hill_climb_mode)
                print(f"  seed={seed} steps={result['steps']} coverage={result['true_coverage']:.2%} "
                      f"terminated={result['terminated']} truncated={result['truncated']} "
                      f"converged={result['converged']}")

                first_frame, last_frame = assemble_video(
                    frame_dir,
                    os.path.join(out_dir, f"{name}_seed{seed}.{{fmt}}"),
                    args.fps, formats,
                )
                shutil.copy(os.path.join(frame_dir, first_frame),
                            os.path.join(out_dir, "step_0000.png"))
                shutil.copy(os.path.join(frame_dir, last_frame),
                            os.path.join(out_dir, f"{name}_final.png"))
                shutil.rmtree(frame_dir)

                result["video"] = f"{name}_seed{seed}.mp4"
                result["formats"] = formats
                summary_all[f"{policy}/{name}/seed{seed}"] = result
                del env

    os.makedirs(RESULTS_DIR, exist_ok=True)
    summary_path = os.path.join(RESULTS_DIR, "baseline_animation_summary.json")
    with open(summary_path, "w") as f:
        json.dump(summary_all, f, indent=2)
    print(f"\nDone. Summary -> {summary_path}")
    print(f"Outputs under   -> {OUTPUT_ROOT}")


if __name__ == "__main__":
    main()
