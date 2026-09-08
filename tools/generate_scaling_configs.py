"""Generate fair VBS/FBS scaling configurations from one base JSON file.

Only the number of tethered VBS/FBS pairs and their identifiers change.  All
environment, graph, reward, and PPO settings are copied verbatim from the base
configuration so the resulting experiments are comparable.

Examples:
    python tools/generate_scaling_configs.py
    python tools/generate_scaling_configs.py --pairs 2 3 4 5 6 7
    python tools/generate_scaling_configs.py --base-config config/simulation_config.json \
        --output-dir config/scaling
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from typing import Any, Iterable


def _positive_pair_count(value: str) -> int:
    count = int(value)
    if count < 1:
        raise argparse.ArgumentTypeError("pair counts must be positive")
    return count


def build_scaling_config(base: dict[str, Any], pair_count: int,
                         termination_goal: float | None = None) -> dict[str, Any]:
    """Return a copy of *base* containing exactly ``pair_count`` VBS/FBS pairs.

    VBS identifiers are ``0 .. N-1``. FBS identifiers are ``N .. 2N-1`` and
    FBS ``N+i`` is tethered to VBS ``i``.  The first VBS and FBS in the base
    config are templates; their capacity, radius, and any future per-agent
    fields are retained.
    """
    if not base.get("vbs_agents") or not base.get("fbs_agents"):
        raise ValueError("base config must contain at least one VBS and one FBS template")

    config = copy.deepcopy(base)
    if termination_goal is not None:
        if not 0.0 < termination_goal <= 1.0:
            raise ValueError("termination_goal must be in (0, 1]")
        config["env_settings"]["termination_goal"] = float(termination_goal)
    vbs_template = copy.deepcopy(config["vbs_agents"][0])
    fbs_template = copy.deepcopy(config["fbs_agents"][0])

    config["vbs_agents"] = []
    config["fbs_agents"] = []
    for vbs_id in range(pair_count):
        vbs = copy.deepcopy(vbs_template)
        vbs["id"] = vbs_id
        config["vbs_agents"].append(vbs)

        fbs = copy.deepcopy(fbs_template)
        fbs["id"] = pair_count + vbs_id
        fbs["host_vbs_id"] = vbs_id
        config["fbs_agents"].append(fbs)

    config["experiment_metadata"] = {
        "pair_count": pair_count,
        "total_agents": 2 * pair_count,
        "generator": "tools/generate_scaling_configs.py",
        "termination_goal_override": termination_goal,
        "note": "Only agent count/IDs differ from the selected base configuration.",
    }
    return config


def write_configs(base_path: Path, output_dir: Path, pair_counts: Iterable[int],
                  termination_goal: float | None = None) -> list[Path]:
    with base_path.open(encoding="utf-8") as stream:
        base = json.load(stream)

    output_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for count in pair_counts:
        target = output_dir / f"scale_{count}_pairs.json"
        config = build_scaling_config(base, count, termination_goal=termination_goal)
        with target.open("w", encoding="utf-8") as stream:
            json.dump(config, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
        written.append(target)
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate VBS/FBS scaling JSON configurations.")
    parser.add_argument("--base-config", default="config/simulation_config.json", type=Path)
    parser.add_argument("--output-dir", default="config/scaling", type=Path)
    parser.add_argument("--pairs", nargs="+", type=_positive_pair_count,
                        default=[2, 3, 4, 5, 6, 7])
    parser.add_argument("--termination-goal", type=float, default=None,
                        help="Optional experiment-only override; the base file is not modified.")
    args = parser.parse_args()

    if not args.base_config.is_file():
        raise SystemExit(f"Base config not found: {args.base_config}")

    paths = write_configs(
        args.base_config, args.output_dir, sorted(set(args.pairs)),
        termination_goal=args.termination_goal,
    )
    for path in paths:
        print(path)


if __name__ == "__main__":
    main()
