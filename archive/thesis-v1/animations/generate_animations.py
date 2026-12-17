#!/usr/bin/env python
"""
Batch animation generation for inference visualizations.

For each (model config, seed, user count) combination it:
  1. Runs a single deterministic inference episode with the pygame dashboard
     running off-screen (SDL dummy driver, no window needed).
  2. Captures EVERY step frame (including step 0 = unsolved).
  3. Saves two key screenshots: step 0 (unsolved) and the final step
     (solved/truncated).
  4. Encodes all frames into a silent MP4 (plus optional GIF) so the full
     "solving process from start to solved step" can be watched as a video.

Usage (from the repo root):
    /media/code/coverage-ppo/gym/bin/python animation/generate_animations.py \
        --runs all
    ... or ...
    /media/code/coverage-ppo/gym/bin/python animation/generate_animations.py \
        --runs general_5_seed42,scale_7_seed42

Each entry writes into animation/output/<name>/:
    step_0000.png          -- initial (unsolved) dashboard frame
    <name>_final.png       -- terminal (solved/truncated) dashboard frame
    <name>_seed<seed>.mp4  -- step-by-step video of the solving process
    summary.json           -- per-episode metrics (solved? steps, coverage)
"""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")  # MUST be set before pygame import

import numpy as np
import torch

from infrastructure.training.determinism import lock_determinism
from rl.agents.ppo_module import HeterogeneousPPOManager
from rl.envs.pettingzoo_env import CoverageParallelEnv


OUTPUT_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")
MODELLS_BASE = os.path.join(ROOT, "models", "report_matrix", "stable-final")
RESULTS_DIR = os.path.join(ROOT, "results", "animations")

# Model dir selection: each model has one run except a few with multiple. The
# "selected_checkpoint" chosen is the one referenced in the `run` file.
MODEL_RUN_DIRS = {
    "general_5_seed42": "general_5_pairs_seed42/20260905-153923",
    "general_5_seed142": "general_5_pairs_seed142/20260905-160646",
    "general_5_seed242": "general_5_pairs_seed242/20260905-164112",
    "overfit_5_seed42": "overfit_5_pairs_seed42/20260905-151809",
    "scale_2_seed42": "scale_2_pairs_seed42/20260905-170838",
    "scale_3_seed42": "scale_3_pairs_seed42/20260905-172003",
    "scale_4_seed42": "scale_4_pairs_seed42/20260905-173508",
    "scale_6_seed42": "scale_6_pairs_seed42/20260905-175419",
    "scale_7_seed42": "scale_7_pairs_seed42/20260905-200624",
}


def model_dir(name: str) -> str:
    if name in MODEL_RUN_DIRS:
        rel = MODEL_RUN_DIRS[name]
    else:
        # allow experiments to specify a model_key that references MODEL_RUN_DIRS
        exp = EXPERIMENTS.get(name)
        key = (exp or {}).get("model_key")
        if key and key in MODEL_RUN_DIRS:
            rel = MODEL_RUN_DIRS[key]
        else:
            raise FileNotFoundError(
                f"No model mapping for experiment '{name}'. "
                f"Add it to MODEL_RUN_DIRS or add a 'model_key' to the experiment spec."
            )
    path = os.path.join(MODELLS_BASE, rel, "selected_checkpoint")
    if not os.path.isdir(path):
        raise FileNotFoundError(f"Missing model checkpoint: {path}")
    return path


# --------------------------------------------------------------------------- #
# Experiment matrix
# --------------------------------------------------------------------------- #
# name -> dict with:
#   config : base config json (or a callable returning a config path)
#   graph  : graph topology json
#   seeds  : environment seeds to run
#   users  : num_users override (None => keep config value)
# 'run' entries are copied from the run file's model/config pairs.
EXPERIMENTS = {
    # --- default 5-pair config, three different seeds (different user draws) ---
    "general_5_seed42": {
        "config": os.path.join(ROOT, "config", "simulation_config.json"),
        "graph": os.path.join(ROOT, "config", "graph_map.json"),
        "seeds": [42],
        "users": None,
        "comment": "general 5 VBS/FBS pairs, seed 42, 1000 users",
    },
    "general_5_seed142": {
        "config": os.path.join(ROOT, "config", "simulation_config.json"),
        "graph": os.path.join(ROOT, "config", "graph_map.json"),
        "seeds": [142],
        "users": None,
        "comment": "general 5 VBS/FBS pairs, seed 142, 1000 users",
    },
    "general_5_seed242": {
        "config": os.path.join(ROOT, "config", "simulation_config.json"),
        "graph": os.path.join(ROOT, "config", "graph_map.json"),
        "seeds": [242],
        "users": None,
        "comment": "general 5 VBS/FBS pairs, seed 242, 1000 users",
    },
    # --- same model, different user count (100 vs 1000) ---
    "general_5_users100": {
        "config": os.path.join(ROOT, "config", "simulation_config.json"),
        "graph": os.path.join(ROOT, "config", "graph_map.json"),
        "seeds": [42],
        "users": 100,
        "model_key": "general_5_seed42",
        "comment": "general 5 VBS/FBS pairs, seed 42, 100 users",
    },
    "general_5_users1000": {
        "config": os.path.join(ROOT, "config", "simulation_config.json"),
        "graph": os.path.join(ROOT, "config", "graph_map.json"),
        "seeds": [42],
        "users": 1000,
        "model_key": "general_5_seed42",
        "comment": "general 5 VBS/FBS pairs, seed 42, 1000 users",
    },
    # --- different number of agents (scalability matrix) ---
    "scale_2_seed42": {
        "config": os.path.join(ROOT, "config", "scaling", "scale_2_pairs.json"),
        "graph": os.path.join(ROOT, "config", "graph_map.json"),
        "seeds": [42],
        "users": None,
        "comment": "2 VBS/FBS pairs (4 agents), seed 42, 1000 users",
    },
    "scale_3_seed42": {
        "config": os.path.join(ROOT, "config", "scaling", "scale_3_pairs.json"),
        "graph": os.path.join(ROOT, "config", "graph_map.json"),
        "seeds": [42],
        "users": None,
        "comment": "3 VBS/FBS pairs (6 agents), seed 42, 1000 users",
    },
    "scale_4_seed42": {
        "config": os.path.join(ROOT, "config", "scaling", "scale_4_pairs.json"),
        "graph": os.path.join(ROOT, "config", "graph_map.json"),
        "seeds": [42],
        "users": None,
        "comment": "4 VBS/FBS pairs (8 agents), seed 42, 1000 users",
    },
    "scale_6_seed42": {
        "config": os.path.join(ROOT, "config", "scaling", "scale_6_pairs.json"),
        "graph": os.path.join(ROOT, "config", "graph_map.json"),
        "seeds": [42],
        "users": None,
        "comment": "6 VBS/FBS pairs (12 agents), seed 42, 1000 users",
    },
    "scale_7_seed42": {
        "config": os.path.join(ROOT, "config", "scaling", "scale_7_pairs.json"),
        "graph": os.path.join(ROOT, "config", "graph_map.json"),
        "seeds": [42],
        "users": None,
        "comment": "7 VBS/FBS pairs (14 agents), seed 42, 1000 users",
    },
    # --- overfit (best coverage) variant ---
    "overfit_5_seed42": {
        "config": os.path.join(ROOT, "config", "simulation_config.json"),
        "graph": os.path.join(ROOT, "config", "graph_map.json"),
        "seeds": [42],
        "users": None,
        "comment": "overfit 5 VBS/FBS pairs, fixed seed 42, 1000 users",
    },
}


def load_policy(ppo, model_dir, device):
    vbs_path = os.path.join(model_dir, "vbs_actor.pt")
    fbs_path = os.path.join(model_dir, "fbs_actor.pt")
    ppo.vbs_actor.load_state_dict(torch.load(vbs_path, map_location=device, weights_only=True))
    ppo.fbs_actor.load_state_dict(torch.load(fbs_path, map_location=device, weights_only=True))


# --------------------------------------------------------------------------- #
# Config patching (num_user override)
# --------------------------------------------------------------------------- #

def patched_config_path(config_path, num_users):
    """Returns a temp config file with env_settings.num_users forced to a value."""
    if num_users is None:
        return config_path
    with open(config_path) as f:
        cfg = json.load(f)
    cfg["env_settings"]["num_users"] = int(num_users)
    tmp_dir = os.path.join(OUTPUT_ROOT, "_tmp_configs")
    os.makedirs(tmp_dir, exist_ok=True)
    tmp_path = os.path.join(tmp_dir, f"num_users_{int(num_users)}_{os.path.basename(config_path)}")
    with open(tmp_path, "w") as f:
        json.dump(cfg, f, indent=2)
    return tmp_path


def load_env_and_ppo(config_path, graph_path, model_dir):
    from main import bootstrap_environment

    env_config, _, _ = bootstrap_environment(config_path, graph_path)
    env = CoverageParallelEnv(env_config)
    env.sim_adapter.set_evaluation_mode(True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    vbs_agent_id = next(a for a in env.possible_agents if "vbs" in a)
    fbs_agent_id = next(a for a in env.possible_agents if "fbs" in a)
    ppo = HeterogeneousPPOManager(
        vbs_obs_dim=env.observation_space(vbs_agent_id).shape[0],
        fbs_obs_dim=env.observation_space(fbs_agent_id).shape[0],
        vbs_action_dim=env.action_space(vbs_agent_id).n,
        fbs_action_dim=env.action_space(fbs_agent_id).n,
        global_extra_dim=env.global_extra_dim,
        lr=0.0,
        device=device,
    )
    load_policy(ppo, model_dir, device)
    return env, ppo, device


# --------------------------------------------------------------------------- #
# One deterministic episode, saving every dashboard frame
# --------------------------------------------------------------------------- #

def run_episode_frames(env, ppo, device, seed, frame_dir):
    """Replicates inference.run_episode's deterministic rollout but additionally
    renders & saves step 0 (unsolved) and every post-action step."""
    import pygame

    obs_dict, infos_dict = env.reset(seed=seed)
    step = 0
    terminations, truncations = {}, {}
    total_reward = 0.0

    from visualization.pygame_renderer import PygameRenderer
    renderer = PygameRenderer(map_dim=env.map_dim)
    renderer._last_rendered_step = -1  # force fresh sparkline for this episode

    def dump(step_idx):
        pygame.image.save(renderer.screen, os.path.join(frame_dir, f"step_{step_idx:04d}.png"))

    # Step 0: initial state, everything red (unsolved).
    renderer.render(env, 0, episode_done=False)
    dump(0)

    while env.agents:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                break

        actions = {}
        for agent_id in env.agents:
            if "vbs" not in agent_id:
                continue
            t_obs = torch.tensor(obs_dict[agent_id], dtype=torch.float32).to(device)
            t_mask = torch.tensor(infos_dict[agent_id]["action_mask"], dtype=torch.float32).to(device)
            actions[agent_id] = ppo.get_deterministic_action(t_obs, "vbs", action_mask=t_mask)

        for agent_id in env.agents:
            if "fbs" not in agent_id:
                continue
            host_vbs_id = env.agent_manager.fbs_registry[env._get_raw_id(agent_id)].host_vbs_id
            next_x, next_y = env.preview_vbs_world_coords(f"vbs_{host_vbs_id}", actions[f"vbs_{host_vbs_id}"])
            t_obs = torch.tensor(env.augment_fbs_obs(obs_dict[agent_id], next_x, next_y), dtype=torch.float32).to(device)
            t_mask = torch.tensor(infos_dict[agent_id]["action_mask"], dtype=torch.float32).to(device)
            actions[agent_id] = ppo.get_deterministic_action(t_obs, "fbs", action_mask=t_mask)

        pre_step_agents = list(env.agents)
        obs_dict, rewards_dict, terminations, truncations, infos_dict = env.step(actions)
        total_reward += float(np.mean(list(rewards_dict.values()))) if rewards_dict else 0.0
        step += 1

        episode_done = (bool(terminations) and all(terminations.values())) or (
            bool(truncations) and all(truncations.values()))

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
        "seed": seed,
        "steps": step,
        "true_coverage": float(env.last_true_coverage),
        "total_reward": float(total_reward),
        "mean_reward_per_step": total_reward / step if step else 0.0,
        "terminated": terminated,
        "truncated": truncated,
    }


# --------------------------------------------------------------------------- #
# ffmpeg assembly
# --------------------------------------------------------------------------- #

def assemble_video(frame_dir, out_video, fps, formats):
    frames = sorted(
        f for f in os.listdir(frame_dir)
        if re.fullmatch(r"step_\d{4}\.png", f)
    )
    if not frames:
        raise RuntimeError(f"No frames found in {frame_dir}")
    pattern = os.path.join(frame_dir, "step_%04d.png")
    for fmt in formats:
        out = out_video.format(fmt=fmt)
        os.makedirs(os.path.dirname(out), exist_ok=True)
        cmd = ["ffmpeg", "-y", "-framerate", str(fps), "-i", pattern]
        if fmt == "mp4":
            cmd += ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-movflags", "+faststart"]
        elif fmt == "gif":
            cmd += ["-vf", "split[s0][s1];[s0]palettegen[p];[s1][p]paletteuse",
                    "-loop", "0"]
        cmd += [out]
        print(f"    ffmpeg -> {out} ({len(frames)} frames @ {fps}fps)")
        subprocess.run(cmd, check=True, capture_output=True)
    return frames[0], frames[-1]


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #

def main():
    ap = argparse.ArgumentParser(description="Generate inference animations & key screenshots")
    ap.add_argument("--runs", default="all",
                    help="Comma-separated experiment names, or 'all'")
    ap.add_argument("--formats", default="mp4", help="Comma-separated: mp4,gif")
    ap.add_argument("--fps", type=float, default=2.0, help="Output video framerate")
    args = ap.parse_args()

    if args.runs == "all":
        names = sorted(EXPERIMENTS)
    else:
        names = [n.strip() for n in args.runs.split(",") if n.strip()]
        for n in names:
            if n not in EXPERIMENTS:
                raise SystemExit(f"Unknown experiment '{n}'. Known: {sorted(EXPERIMENTS)}")

    formats = [f for f in args.formats.split(",") if f]
    summary_all = {}

    os.makedirs(OUTPUT_ROOT, exist_ok=True)

    for name in names:
        exp = EXPERIMENTS[name]
        print(f"\n=== {name} :: {exp['comment']} ===")
        model = model_dir(name)
        for seed in exp["seeds"]:
            lock_determinism(seed)
            cfg_path = patched_config_path(exp["config"], exp["users"])
            env, ppo, device = load_env_and_ppo(cfg_path, exp["graph"], model)

            out_dir = os.path.join(OUTPUT_ROOT, name)
            os.makedirs(out_dir, exist_ok=True)
            frame_dir = os.path.join(out_dir, "_frames")
            os.makedirs(frame_dir, exist_ok=True)

            result = run_episode_frames(env, ppo, device, seed, frame_dir)
            print(f"  seed={seed} steps={result['steps']} coverage={result['true_coverage']:.2%} "
                  f"terminated={result['terminated']} truncated={result['truncated']}")

            first_frame, last_frame = assemble_video(
                frame_dir,
                os.path.join(out_dir, f"{name}_seed{seed}.{'{fmt}'}"),
                args.fps, formats,
            )

            shutil.copy(os.path.join(frame_dir, first_frame), os.path.join(out_dir, "step_0000.png"))
            shutil.copy(os.path.join(frame_dir, last_frame), os.path.join(out_dir, f"{name}_final.png"))
            shutil.rmtree(frame_dir)

            result["video"] = f"{name}_seed{seed}.mp4"
            result["formats"] = formats
            summary_all[f"{name}/seed{seed}"] = result
            del env, ppo

    os.makedirs(RESULTS_DIR, exist_ok=True)
    summary_path = os.path.join(RESULTS_DIR, "animation_summary.json")
    with open(summary_path, "w") as f:
        json.dump(summary_all, f, indent=2)
    print(f"\nDone. Summary -> {summary_path}")
    print(f"Outputs under   -> {OUTPUT_ROOT}")


if __name__ == "__main__":
    main()