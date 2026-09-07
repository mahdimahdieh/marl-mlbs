import torch

from rl.agents.ppo_module import HeterogeneousPPOManager


def _manager():
    return HeterogeneousPPOManager(
        vbs_obs_dim=5,
        fbs_obs_dim=6,
        vbs_action_dim=7,
        fbs_action_dim=3,
        global_extra_dim=2,
        lr=3e-4,
        device="cpu",
    )


def test_set_learning_rate_updates_both_optimizers():
    ppo = _manager()
    ppo.set_learning_rate(1e-5)

    assert ppo.actor_optimizer.param_groups[0]["lr"] == 1e-5
    assert ppo.critic_optimizer.param_groups[0]["lr"] == 1e-5


def test_actor_update_reports_collapse_diagnostics_and_honors_target_kl():
    torch.manual_seed(0)
    ppo = _manager()
    batch_size = 8
    batch = {
        "obs": [torch.randn(5) for _ in range(batch_size)],
        "actions": [0] * batch_size,
        # Deliberately stale probabilities force the measured KL above the
        # tiny target, so the safety stop must end after the first epoch.
        "logprobs": [-20.0] * batch_size,
        "advantages": [float(i) for i in range(batch_size)],
        "masks": [torch.ones(7) for _ in range(batch_size)],
    }

    diagnostics = ppo.update_actor(
        batch,
        "vbs",
        ppo_epochs=3,
        batch_size=batch_size,
        target_kl=1e-9,
    )

    assert diagnostics["epochs_run"] == 1.0
    assert diagnostics["approx_kl"] > 0.0
    assert 0.0 <= diagnostics["normalized_entropy"] <= 1.0
    assert 0.0 <= diagnostics["max_probability"] <= 1.0
    assert 0.0 <= diagnostics["clip_fraction"] <= 1.0
