"""Generate Chapter 4 figures exclusively from stable-final JSON artifacts."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results/report_matrix/stable-final"
FIGURES = ROOT / "report/figures"
MODELS = ROOT / "models/report_matrix/stable-final"
FIGURES.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})


def load(path: Path):
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def run_dir(job: str) -> Path:
    complete = load(RESULTS / job / "job_complete.json")
    return ROOT / complete["run_dir"]


general_jobs = [f"general_5_pairs_seed{s}" for s in (42, 142, 242)]

# Training reward: cross-seed mean and 95% normal CI of Rolling100.
histories = [load(run_dir(job) / "metrics_history.json") for job in general_jobs]
n = min(map(len, histories))
x = np.arange(1, n + 1)
reward = np.asarray([[row["Reward/Rolling100"] for row in h[:n]] for h in histories])
mean, std = reward.mean(0), reward.std(0, ddof=1)
ci = 1.96 * std / np.sqrt(reward.shape[0])
fig, ax = plt.subplots(figsize=(7.1, 3.7))
ax.plot(x, mean, color="#1565c0", lw=1.7, label="Cross-seed mean (3 runs)")
ax.fill_between(x, mean-ci, mean+ci, color="#64b5f6", alpha=.35, label="95% CI")
ax.set(xlabel="Training episode", ylabel="Rolling-100 episode reward")
ax.grid(alpha=.25); ax.legend(frameon=True); fig.tight_layout()
fig.savefig(FIGURES / "ch4_training_reward.pdf", bbox_inches="tight"); plt.close(fig)

# Coverage and episode length: this experiment deliberately used goal=0.99.
coverage = np.asarray([[row["Coverage/Rolling100"] for row in h[:n]] for h in histories])
length = np.asarray([[row["Diagnostics/Episode_Length"] for row in h[:n]] for h in histories])
fig, ax = plt.subplots(figsize=(7.1, 3.7)); ax2 = ax.twinx()
ax.plot(x, coverage.mean(0)*100, color="#2e7d32", lw=1.7, label="Unique coverage")
ax2.plot(x, length.mean(0), color="#c62828", lw=1.3, alpha=.85, label="Episode length")
ax.set(xlabel="Training episode", ylabel="Rolling-100 coverage (%)", ylim=(0, 100))
ax2.set(ylabel="Mean steps", ylim=(0, 110)); ax.grid(alpha=.25)
lines = ax.lines + ax2.lines; ax.legend(lines, [l.get_label() for l in lines], loc="center right")
fig.tight_layout(); fig.savefig(FIGURES / "ch4_coverage_length.pdf", bbox_inches="tight"); plt.close(fig)

# Deterministic validation histories, including fixed-seed overfit.
jobs = ["overfit_5_pairs_seed42", *general_jobs]
labels = ["Overfit seed 42", "General seed 42", "General seed 142", "General seed 242"]
fig, ax = plt.subplots(figsize=(7.1, 3.8))
for job, label in zip(jobs, labels):
    rows = load(RESULTS / job / "job_complete.json")["checkpoint_selection"]["validation_history"]
    ax.plot([r["episode"] for r in rows], [100*r["coverage"] for r in rows], marker="o", ms=3, lw=1.3, label=label)
ax.set(xlabel="Training episode", ylabel="Deterministic validation coverage (%)", ylim=(15, 100))
ax.grid(alpha=.25); ax.legend(fontsize=8, ncol=2); fig.tight_layout()
fig.savefig(FIGURES / "ch4_validation_history.pdf", bbox_inches="tight"); plt.close(fig)

# Generalization distributions on the identical 100 unseen seeds.
fig, ax = plt.subplots(figsize=(7.1, 3.8))
data = []
for job in jobs:
    summary = load(RESULTS / job / "unseen_100.json")
    data.append([100*e["true_coverage"] for e in summary["episodes"]])
bp = ax.boxplot(data, tick_labels=["Overfit\n42", "General\n42", "General\n142", "General\n242"], patch_artist=True, showmeans=True)
for box, color in zip(bp["boxes"], ["#ef9a9a", "#90caf9", "#90caf9", "#90caf9"]): box.set_facecolor(color)
ax.axhline(90, color="#ef6c00", ls="--", lw=1, label="90% target")
ax.set(ylabel="Unique coverage on unseen seeds (%)", ylim=(82, 92)); ax.grid(axis="y", alpha=.25); ax.legend()
fig.tight_layout(); fig.savefig(FIGURES / "ch4_generalization.pdf", bbox_inches="tight"); plt.close(fig)

# Scalability and target reach rates.
sc = load(RESULTS / "scaling_summary.json")["rows"]
pairs = np.array([r["pair_count"] for r in sc]); cov = 100*np.array([r["coverage_mean"] for r in sc]); err = 100*np.array([r["coverage_std"] for r in sc])
fig, ax = plt.subplots(figsize=(7.1, 3.9))
ax.errorbar(pairs, cov, yerr=err, color="#283593", marker="o", capsize=4, lw=1.8, label="Mean ± 1 SD (100 seeds)")
for target, color in [(90,"#ef6c00"),(95,"#8e24aa"),(99,"#c62828")]: ax.axhline(target, color=color, ls="--", lw=1, label=f"{target}% target")
ax.set(xlabel="Number of VBS-FBS pairs", ylabel="Unique coverage (%)", xticks=pairs, ylim=(40,101))
ax.grid(alpha=.25); ax.legend(fontsize=8, ncol=2); fig.tight_layout()
fig.savefig(FIGURES / "ch4_scalability.pdf", bbox_inches="tight"); plt.close(fig)

# Offline critic result from the reproducible command documented in Chapter 4.
critic = {"Deep Sets": [0.0694, 0.1498, 0.1004], "Attention": [0.1101, 0.2933, 0.2570]}
xx = np.arange(3); width=.34
fig, ax = plt.subplots(figsize=(7.1, 3.6))
ax.bar(xx-width/2, critic["Deep Sets"], width, label="Deep Sets", color="#90caf9")
ax.bar(xx+width/2, critic["Attention"], width, label="Attention", color="#ffb74d")
ax.set(xticks=xx, xticklabels=["Team head", "VBS head", "FBS head"], ylabel="Held-out explained variance", ylim=(0,.34))
ax.grid(axis="y", alpha=.25); ax.legend(); fig.tight_layout()
fig.savefig(FIGURES / "ch4_critic_bakeoff.pdf", bbox_inches="tight"); plt.close(fig)

print(f"Generated 6 figures in {FIGURES}")
