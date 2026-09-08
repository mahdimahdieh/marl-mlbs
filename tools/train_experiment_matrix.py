"""Run the complete unattended experiment matrix used by report chapter 4.

Pipeline:
  1. generate fair 2..7-pair JSON configurations from one frozen base config;
  2. train the fixed-seed overfit baseline;
  3. train three five-pair general-policy replicates;
  4. train scalability policies, reusing general_seed42 for the five-pair point;
  5. run deterministic inference on 100 unseen user distributions;
  6. write per-threshold (0.90/0.95/0.99) scalability summaries.

Run from the repository root:
    /media/code/coverage-ppo/gym/bin/python -u \
        tools/train_experiment_matrix.py \
        --matrix-config config/report_experiment_matrix.json

Use --dry-run to validate and print every command without training.  A batch
can be resumed using the printed batch name and --resume-batch NAME; completed
jobs are detected by their job_complete.json marker and are not repeated.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from generate_scaling_configs import write_configs


@dataclass(frozen=True)
class TrainingJob:
    name: str
    config: Path
    seed: int
    episodes: int
    overfit: bool
    pair_count: int
    purpose: str


def load_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def dump_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write("\n")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate_matrix(matrix: dict[str, Any]) -> None:
    required = {
        "base_config", "graph", "generated_config_dir", "models_root", "results_root",
        "episodes", "training_termination_goal", "save_every", "log_every",
        "validation_seed_start", "validation_episodes",
        "validation_every", "early_stop_min_episodes", "early_stop_patience",
        "early_stop_min_delta",
        "general_pair_count", "general_seeds",
        "include_overfit", "overfit_seed", "scaling_pair_counts", "scaling_seed",
        "evaluation_seed_start", "evaluation_episodes", "coverage_thresholds",
    }
    missing = sorted(required - matrix.keys())
    if missing:
        raise SystemExit(f"Matrix config is missing keys: {', '.join(missing)}")
    if (int(matrix["episodes"]) < 1 or int(matrix["validation_episodes"]) < 1
            or int(matrix["evaluation_episodes"]) < 1):
        raise SystemExit("episodes, validation_episodes and evaluation_episodes must be positive")
    pairs = [int(v) for v in matrix["scaling_pair_counts"]]
    if any(v < 1 for v in pairs):
        raise SystemExit("scaling_pair_counts must be positive")
    if int(matrix["general_pair_count"]) not in pairs:
        raise SystemExit("general_pair_count must appear in scaling_pair_counts")
    thresholds = [float(v) for v in matrix["coverage_thresholds"]]
    if any(not 0.0 < v <= 1.0 for v in thresholds):
        raise SystemExit("coverage_thresholds must be in (0, 1]")
    training_goal = float(matrix["training_termination_goal"])
    if not 0.0 < training_goal <= 1.0:
        raise SystemExit("training_termination_goal must be in (0, 1]")
    if training_goal < max(thresholds):
        raise SystemExit("training_termination_goal must cover the largest evaluation threshold")


def build_jobs(matrix: dict[str, Any], config_dir: Path) -> list[TrainingJob]:
    episodes = int(matrix["episodes"])
    general_pairs = int(matrix["general_pair_count"])
    general_seeds = [int(v) for v in matrix["general_seeds"]]
    if int(matrix["scaling_seed"]) not in general_seeds:
        raise SystemExit("scaling_seed must be one of general_seeds so its general model can be reused")

    jobs: list[TrainingJob] = []
    if bool(matrix["include_overfit"]):
        jobs.append(TrainingJob(
            name=f"overfit_{general_pairs}_pairs_seed{int(matrix['overfit_seed'])}",
            config=config_dir / f"scale_{general_pairs}_pairs.json",
            seed=int(matrix["overfit_seed"]), episodes=episodes, overfit=True,
            pair_count=general_pairs, purpose="fixed user distribution overfit baseline",
        ))
    jobs.extend(
        TrainingJob(
            name=f"general_{general_pairs}_pairs_seed{seed}",
            config=config_dir / f"scale_{general_pairs}_pairs.json",
            seed=seed, episodes=episodes, overfit=False, pair_count=general_pairs,
            purpose="general policy replicate; user distribution changes every episode",
        )
        for seed in general_seeds
    )
    for pairs in sorted(set(int(v) for v in matrix["scaling_pair_counts"])):
        if pairs == general_pairs:
            continue
        jobs.append(TrainingJob(
            name=f"scale_{pairs}_pairs_seed{int(matrix['scaling_seed'])}",
            config=config_dir / f"scale_{pairs}_pairs.json",
            seed=int(matrix["scaling_seed"]), episodes=episodes, overfit=False,
            pair_count=pairs, purpose="scalability policy; user distribution changes every episode",
        ))
    return jobs


def run_command(command: list[str], dry_run: bool) -> None:
    print("  $ " + " ".join(command), flush=True)
    if dry_run:
        return
    result = subprocess.run(command, check=False)
    if result.returncode != 0:
        raise SystemExit(f"Command failed with exit code {result.returncode}: {' '.join(command)}")


def newest_checkpoint_dir(job_dir: Path) -> Path:
    candidates = sorted(
        path for path in job_dir.iterdir()
        if path.is_dir() and (path / "vbs_actor.pt").is_file() and (path / "fbs_actor.pt").is_file()
    )
    if not candidates:
        raise SystemExit(f"No completed checkpoint directory found under {job_dir}")
    return candidates[-1]


def completed_training_run(job_dir: Path, expected_episodes: int) -> Path | None:
    """Return a max-episode or cleanly early-stopped run, never a partial run."""
    if not job_dir.is_dir():
        return None
    candidates = sorted(path for path in job_dir.iterdir() if path.is_dir())
    for run_dir in reversed(candidates):
        summary_path = run_dir / "training_summary.json"
        if summary_path.is_file():
            try:
                summary = load_json(summary_path)
            except (OSError, json.JSONDecodeError):
                summary = {}
            if (summary.get("completed") is True
                    and int(summary.get("episodes_requested", -1)) == expected_episodes
                    and (run_dir / "vbs_actor.pt").is_file()
                    and (run_dir / "best_vbs_actor.pt").is_file()):
                return run_dir

        # Backward compatibility for runs created before training_summary.json.
        history_path = run_dir / "metrics_history.json"
        final_actor = run_dir / f"vbs_actor_ep{expected_episodes}.pt"
        if not history_path.is_file() or not final_actor.is_file():
            continue
        try:
            history = load_json(history_path)
        except (OSError, json.JSONDecodeError):
            continue
        if len(history) == expected_episodes:
            return run_dir
    return None


def select_best_training_checkpoint(run_dir: Path, save_every: int) -> tuple[Path, dict[str, Any]]:
    """Materialize the best periodic checkpoint under a stable directory.

    New runs use deterministic validation coverage.  The rolling-training
    selection below is only a compatibility fallback for older runs.
    """
    # New runs select on a held-out deterministic validation set during
    # training.  This avoids both late policy drift and selection leakage from
    # the final unseen test set.  Keep the rolling-training fallback so old
    # completed runs remain resumable.
    best_metadata = run_dir / "best_checkpoint.json"
    best_stems = tuple(run_dir / f"best_{stem}.pt" for stem in ("vbs_actor", "fbs_actor", "critic"))
    if best_metadata.is_file() and all(path.is_file() for path in best_stems):
        selected = run_dir / "selected_checkpoint"
        selected.mkdir(exist_ok=True)
        for source, stem in zip(best_stems, ("vbs_actor", "fbs_actor", "critic")):
            shutil.copy2(source, selected / f"{stem}.pt")
        recorded = load_json(best_metadata)
        metadata = {
            "selection_metric": "mean deterministic coverage on the validation seed set",
            "selected_episode": int(recorded["episode"]),
            "selected_score": float(recorded["validation_coverage"]),
            "validation_history": load_json(run_dir / "validation_history.json"),
        }
        dump_json(selected / "selection.json", metadata)
        return selected, metadata

    history_path = run_dir / "metrics_history.json"
    history = load_json(history_path)
    if not history:
        raise SystemExit(f"Empty metrics history: {history_path}")
    final_episode = len(history)
    candidates = list(range(save_every, final_episode + 1, save_every))
    if final_episode not in candidates:
        candidates.append(final_episode)

    scored: list[tuple[float, int]] = []
    for episode in candidates:
        actor_path = run_dir / f"vbs_actor_ep{episode}.pt"
        if not actor_path.is_file():
            continue
        window = history[max(0, episode - 100):episode]
        score = sum(float(row["Coverage/Episode"]) for row in window) / len(window)
        scored.append((score, episode))
    if not scored:
        raise SystemExit(f"No periodic checkpoints found in {run_dir}")
    best_score, best_episode = max(scored)

    selected = run_dir / "selected_checkpoint"
    selected.mkdir(exist_ok=True)
    for stem in ("vbs_actor", "fbs_actor", "critic"):
        shutil.copy2(run_dir / f"{stem}_ep{best_episode}.pt", selected / f"{stem}.pt")
    metadata = {
        "selection_metric": "mean Coverage/Episode over preceding 100 training episodes",
        "selected_episode": best_episode,
        "selected_score": best_score,
        "candidate_scores": [
            {"episode": episode, "coverage_mean_previous_100": score}
            for score, episode in sorted(scored, key=lambda item: item[1])
        ],
    }
    dump_json(selected / "selection.json", metadata)
    return selected, metadata


def training_command(job: TrainingJob, matrix: dict[str, Any], job_dir: Path) -> list[str]:
    command = [
        sys.executable, "-u", "main.py",
        "--config", str(job.config), "--graph", str(matrix["graph"]),
        "--episodes", str(job.episodes), "--seed", str(job.seed),
        "--save-dir", str(job_dir),
        "--save-every", str(int(matrix["save_every"])),
        "--log-every", str(int(matrix["log_every"])),
        "--validation-seed-start", str(int(matrix["validation_seed_start"])),
        "--validation-episodes", str(int(matrix["validation_episodes"])),
        "--validation-every", str(int(matrix["validation_every"])),
        "--early-stop-min-episodes", str(int(matrix["early_stop_min_episodes"])),
        "--early-stop-patience", str(int(matrix["early_stop_patience"])),
        "--early-stop-min-delta", str(float(matrix["early_stop_min_delta"])),
    ]
    if job.overfit:
        command.append("--overfit")
    return command


def inference_command(job: TrainingJob, matrix: dict[str, Any], checkpoint: Path, summary: Path,
                      fixed_seed: bool = False) -> list[str]:
    command = [
        sys.executable, "-u", "inference.py",
        "--config", str(job.config), "--graph", str(matrix["graph"]),
        "--model-dir", str(checkpoint), "--headless",
        "--episodes", "1" if fixed_seed else str(int(matrix["evaluation_episodes"])),
        "--seed", str(job.seed if fixed_seed else int(matrix["evaluation_seed_start"])),
        "--summary-json", str(summary),
    ]
    if fixed_seed:
        command.append("--fixed-seed")
    return command


def summarize_scaling(matrix: dict[str, Any], batch_results: Path, jobs: list[TrainingJob]) -> None:
    scaling_seed = int(matrix["scaling_seed"])
    general_pairs = int(matrix["general_pair_count"])
    rows = []
    for pairs in sorted(set(int(v) for v in matrix["scaling_pair_counts"])):
        name = (f"general_{pairs}_pairs_seed{scaling_seed}" if pairs == general_pairs
                else f"scale_{pairs}_pairs_seed{scaling_seed}")
        summary = load_json(batch_results / name / "unseen_100.json")
        coverages = [float(ep["true_coverage"]) for ep in summary["episodes"]]
        row: dict[str, Any] = {
            "pair_count": pairs,
            "total_agents": 2 * pairs,
            "coverage_mean": summary["coverage_mean"],
            "coverage_std": summary["coverage_std"],
            "mean_episode_length": summary["length_mean"],
        }
        for threshold in matrix["coverage_thresholds"]:
            key = f"reach_rate_{float(threshold):.2f}"
            row[key] = sum(value >= float(threshold) for value in coverages) / len(coverages)
        rows.append(row)

    minimum_by_mean = {}
    minimum_by_90pct_reliability = {}
    for threshold in (float(v) for v in matrix["coverage_thresholds"]):
        mean_candidates = [row["pair_count"] for row in rows if row["coverage_mean"] >= threshold]
        reliable_candidates = [
            row["pair_count"] for row in rows
            if row[f"reach_rate_{threshold:.2f}"] >= 0.90
        ]
        minimum_by_mean[f"{threshold:.2f}"] = min(mean_candidates) if mean_candidates else None
        minimum_by_90pct_reliability[f"{threshold:.2f}"] = (
            min(reliable_candidates) if reliable_candidates else None
        )
    dump_json(batch_results / "scaling_summary.json", {
        "evaluation_seed_start": int(matrix["evaluation_seed_start"]),
        "evaluation_episodes": int(matrix["evaluation_episodes"]),
        "rows": rows,
        "minimum_pairs_by_mean_coverage": minimum_by_mean,
        "minimum_pairs_with_at_least_90pct_reach_rate": minimum_by_90pct_reliability,
    })


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the complete chapter-4 experiment matrix.")
    parser.add_argument("--matrix-config", type=Path,
                        default=Path("config/report_experiment_matrix.json"))
    parser.add_argument("--batch-name", default=None,
                        help="Stable output batch name; default is a timestamp.")
    parser.add_argument("--resume-batch", default=None,
                        help="Resume this existing batch and skip completed jobs.")
    parser.add_argument("--only", nargs="*", default=None, help="Optional exact job names.")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if not args.matrix_config.is_file():
        raise SystemExit(f"Matrix config not found: {args.matrix_config}")
    matrix = load_json(args.matrix_config)
    validate_matrix(matrix)
    base_config = Path(matrix["base_config"])
    config_dir = Path(matrix["generated_config_dir"])
    if not base_config.is_file():
        raise SystemExit(f"Base config not found: {base_config}")

    base = load_json(base_config)
    configured_goal = float(matrix["training_termination_goal"])

    pair_counts = sorted(set(int(v) for v in matrix["scaling_pair_counts"]))
    write_configs(base_config, config_dir, pair_counts, termination_goal=configured_goal)
    jobs = build_jobs(matrix, config_dir)
    if args.only is not None:
        requested = set(args.only)
        unknown = requested - {job.name for job in jobs}
        if unknown:
            raise SystemExit(f"Unknown job name(s): {', '.join(sorted(unknown))}")
        jobs = [job for job in jobs if job.name in requested]

    batch_name = args.resume_batch or args.batch_name or datetime.now().strftime("%Y%m%d-%H%M%S")
    batch_models = Path(matrix["models_root"]) / batch_name
    batch_results = Path(matrix["results_root"]) / batch_name
    print(f"Batch: {batch_name}", flush=True)
    print(f"Prepared {len(jobs)} sequential jobs; termination_goal={configured_goal:.2f}", flush=True)
    if not args.dry_run:
        batch_models.mkdir(parents=True, exist_ok=True)
        batch_results.mkdir(parents=True, exist_ok=True)
        dump_json(batch_results / "frozen_matrix_config.json", matrix)
        dump_json(batch_results / "base_config_snapshot.json", base)

    for index, job in enumerate(jobs, start=1):
        job_dir = batch_models / job.name
        result_dir = batch_results / job.name
        marker = result_dir / "job_complete.json"
        print(f"\n[{index}/{len(jobs)}] {job.name}: {job.purpose}", flush=True)
        if marker.is_file() and args.resume_batch:
            print("  already complete; skipping", flush=True)
            continue

        command = training_command(job, matrix, job_dir)
        if not args.dry_run:
            dump_json(result_dir / "experiment_plan.json", {
                "created_at_utc": datetime.now(timezone.utc).isoformat(),
                "job": {**asdict(job), "config": str(job.config)},
                "config_sha256": sha256(job.config), "command": command,
                "distribution_seed_rule": (
                    "fixed job.seed" if job.overfit else "episode index; optimization seed is job.seed"
                ),
            })
        existing_run = completed_training_run(job_dir, job.episodes) if args.resume_batch else None
        if existing_run is not None:
            print(f"  training already complete; reusing {existing_run}", flush=True)
        else:
            run_command(command, args.dry_run)
        if args.dry_run:
            continue

        run_dir = existing_run or newest_checkpoint_dir(job_dir)
        checkpoint, selection = select_best_training_checkpoint(
            run_dir, int(matrix["save_every"])
        )
        run_command(inference_command(
            job, matrix, checkpoint, result_dir / "unseen_100.json"), False)
        if job.overfit:
            run_command(inference_command(
                job, matrix, checkpoint, result_dir / "training_seed.json", fixed_seed=True), False)
        dump_json(marker, {
            "completed_at_utc": datetime.now(timezone.utc).isoformat(),
            "run_dir": str(run_dir), "checkpoint": str(checkpoint),
            "checkpoint_selection": selection,
            "unseen_summary": str(result_dir / "unseen_100.json"),
        })

    if not args.dry_run and args.only is None:
        summarize_scaling(matrix, batch_results, jobs)
        print(f"\nComplete. Results: {batch_results}", flush=True)
        print(f"Scaling summary: {batch_results / 'scaling_summary.json'}", flush=True)


if __name__ == "__main__":
    main()
