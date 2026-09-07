import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions.categorical import Categorical


import numpy as np
import math
from typing import Dict, Tuple, List


def layer_init(layer: nn.Linear, std: float = np.sqrt(2), bias_const: float = 0.0) -> nn.Linear:
    """Orthogonal initialization for stable MARL gradient flow."""
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, bias_const)
    return layer


class DiscreteActor(nn.Module):
    """Decentralized, execution-time. Local-obs-only."""
    def __init__(self, obs_dim: int, action_dim: int):
        super().__init__()
        self.actor = nn.Sequential(
            layer_init(nn.Linear(obs_dim, 64)), nn.Tanh(),
            layer_init(nn.Linear(64, 64)), nn.Tanh(),
            layer_init(nn.Linear(64, action_dim), std=0.01)
        )

    def get_action(self, x, action=None, action_mask=None):
        logits = self.actor(x)
        if action_mask is not None:
            action_mask = action_mask.to(logits.device)
            logits = torch.where(action_mask.bool(), logits, torch.tensor(-1e9, device=logits.device))
        probs = Categorical(logits=logits)
        if action is None:
            action = probs.sample()
        return action, probs.log_prob(action), probs.entropy()


class CentralizedCritic(nn.Module):
    """Training-time only. Deep-Sets pooling → permutation-invariant V(s).

    Topology-aware trunk (Task 4): when fbs_host_vbs_indices is supplied, each
    FBS encoding is concatenated with its own host VBS encoding and refined by
    fbs_relational_net BEFORE pooling, retaining the (VBS, FBS) tether relation
    the old independent symmetric pooling destroyed. Intra-pair context is
    kept while pooling stays permutation-invariant across disjoint pairs.
    The per-agent value head outputs feed HeterogeneousPPOManager's
    {"team", "vbs", "fbs"} contract unchanged.
    """
    def __init__(self, vbs_local_dim, fbs_local_dim, global_extra_dim, hidden=128):
        super().__init__()
        self.vbs_encoder = nn.Sequential(layer_init(nn.Linear(vbs_local_dim, hidden)), nn.Tanh())
        self.fbs_encoder = nn.Sequential(layer_init(nn.Linear(fbs_local_dim, hidden)), nn.Tanh())
        # (fbs encoding ∥ host-vbs encoding) -> refined FBS encoding; hidden→hidden
        # keeps dimensions identical whether or not relational context is enabled.
        self.fbs_relational_net = nn.Sequential(
            layer_init(nn.Linear(hidden * 2, hidden)), nn.Tanh(),
        )
        self.trunk = nn.Sequential(
            layer_init(nn.Linear(hidden * 4 + global_extra_dim, 128)), nn.Tanh(),
            layer_init(nn.Linear(128, 64)), nn.Tanh(),
        )
        # One head per reward stream so each baseline matches what it subtracts.
        self.team_head = layer_init(nn.Linear(64, 1), std=1.0)
        # Agent-conditioned heads: input is [per-agent encoded features (hidden) ;
        # pooled team context (64)].
        self.vbs_head = layer_init(nn.Linear(hidden + 64, 1), std=1.0)
        self.fbs_head = layer_init(nn.Linear(hidden + 64, 1), std=1.0)

    def forward(self, vbs_feats, fbs_feats, global_extra, fbs_host_vbs_indices=None):
        v = self.vbs_encoder(vbs_feats)  # (B, n_vbs, hidden) — per-agent, pre-pooling
        f = self.fbs_encoder(fbs_feats)  # (B, n_fbs, hidden) — per-agent, pre-pooling

        if fbs_host_vbs_indices is not None:
            # Cross-condition each FBS encoding with ITS OWN host VBS encoding.
            host_idx = torch.as_tensor(
                fbs_host_vbs_indices, dtype=torch.long, device=v.device
            )  # (n_fbs,)
            host_v = v[:, host_idx]                 # (B, n_fbs, hidden)
            f = torch.cat([f, host_v], dim=-1)      # (B, n_fbs, 2*hidden)
            f = self.fbs_relational_net(f)          # (B, n_fbs, hidden)

        v_pool = torch.cat([v.mean(dim=1), v.max(dim=1).values], dim=-1)
        f_pool = torch.cat([f.mean(dim=1), f.max(dim=1).values], dim=-1)
        h = self.trunk(torch.cat([v_pool, f_pool, global_extra], dim=-1))  # (B, 64), team-level context

        n_vbs, n_fbs = v.shape[1], f.shape[1]
        h_for_vbs = h.unsqueeze(1).expand(-1, n_vbs, -1)  # (B, n_vbs, 64)
        h_for_fbs = h.unsqueeze(1).expand(-1, n_fbs, -1)  # (B, n_fbs, 64)

        # One value per agent, conditioned on its own features AND team context.
        vbs_values = self.vbs_head(torch.cat([v, h_for_vbs], dim=-1)).squeeze(-1)
        fbs_values = self.fbs_head(torch.cat([f, h_for_fbs], dim=-1)).squeeze(-1)

        return {"team": self.team_head(h), "vbs": vbs_values, "fbs": fbs_values}

class AttentionCritic(nn.Module):
    """Training-time only. D-v2: agent-token self-attention with the
    (VBS, host-FBS) tether as an additive attention bias.

    Same forward signature and {"team", "vbs", "fbs"} output contract as
    CentralizedCritic, so HeterogeneousPPOManager is arch-agnostic. Kept
    OFFLINE-GATED: the default critic_arch stays "deepsets" until
    tools/offline_critic_eval.py shows an explained-variance win.
    """

    def __init__(self, vbs_local_dim, fbs_local_dim, global_extra_dim, hidden=128, n_heads=4):
        super().__init__()
        self.n_heads = n_heads
        self.vbs_encoder = nn.Sequential(layer_init(nn.Linear(vbs_local_dim, hidden)), nn.Tanh())
        self.fbs_encoder = nn.Sequential(layer_init(nn.Linear(fbs_local_dim, hidden)), nn.Tanh())
        self.attn = nn.MultiheadAttention(hidden, n_heads, batch_first=True)
        # Additive bias on attention logits between each FBS and its host VBS.
        self.tether_bias = nn.Parameter(torch.tensor(2.0))
        self.trunk = nn.Sequential(
            layer_init(nn.Linear(hidden * 2 + global_extra_dim, 128)), nn.Tanh(),
            layer_init(nn.Linear(128, 64)), nn.Tanh(),
        )
        self.team_head = layer_init(nn.Linear(64, 1), std=1.0)
        self.vbs_head = layer_init(nn.Linear(hidden + 64, 1), std=1.0)
        self.fbs_head = layer_init(nn.Linear(hidden + 64, 1), std=1.0)

    def _tether_bias(self, n_vbs, n_fbs, fbs_host_vbs_indices, device):
        """(L, L) additive logit bias: tether_bias on (FBS i, host VBS j)
        pairs, symmetric in query/key direction."""
        if fbs_host_vbs_indices is None or n_fbs == 0:
            return None
        L = n_vbs + n_fbs
        bias = torch.zeros(L, L, device=device)
        host_idx = torch.as_tensor(fbs_host_vbs_indices, dtype=torch.long, device=device)
        fbs_rows = torch.arange(n_vbs, L, device=device)
        bias[fbs_rows, host_idx] = self.tether_bias
        bias[host_idx, fbs_rows] = self.tether_bias
        return bias

    def forward(self, vbs_feats, fbs_feats, global_extra, fbs_host_vbs_indices=None):
        B, n_vbs = vbs_feats.shape[0], vbs_feats.shape[1]
        n_fbs = fbs_feats.shape[1]

        v = self.vbs_encoder(vbs_feats)  # (B, n_vbs, hidden)
        f = self.fbs_encoder(fbs_feats)  # (B, n_fbs, hidden)
        tokens = torch.cat([v, f], dim=1)  # (B, L, hidden), L = n_vbs + n_fbs

        bias = self._tether_bias(n_vbs, n_fbs, fbs_host_vbs_indices, tokens.device)
        attn_mask = bias.repeat(B * self.n_heads, 1, 1) if bias is not None else None
        attended, _ = self.attn(tokens, tokens, tokens,
                                attn_mask=attn_mask, need_weights=False)
        tokens = tokens + attended  # residual connection

        pool = torch.cat([tokens.mean(dim=1), tokens.max(dim=1).values], dim=-1)
        h = self.trunk(torch.cat([pool, global_extra], dim=-1))  # (B, 64)

        h_exp = h.unsqueeze(1).expand(-1, n_vbs + n_fbs, -1)
        vbs_values = self.vbs_head(
            torch.cat([tokens[:, :n_vbs], h_exp[:, :n_vbs]], dim=-1)).squeeze(-1)
        fbs_values = self.fbs_head(
            torch.cat([tokens[:, n_vbs:], h_exp[:, n_vbs:]], dim=-1)).squeeze(-1)

        return {"team": self.team_head(h), "vbs": vbs_values, "fbs": fbs_values}


class HeterogeneousPPOManager:
    """Manages isolated optimization updates for disparate agent types
    (VBS vs FBS) to avoid weight pollution."""

    def __init__(self, vbs_obs_dim, fbs_obs_dim, vbs_action_dim, fbs_action_dim,
                 global_extra_dim: int, lr: float = 3e-4, device: str = "cpu",
                 critic_arch: str = "deepsets"):
        self.device = torch.device(device)
        self.vbs_actor = DiscreteActor(vbs_obs_dim, vbs_action_dim).to(self.device)
        self.fbs_actor = DiscreteActor(fbs_obs_dim, fbs_action_dim).to(self.device)
        if critic_arch == "deepsets":
            self.critic = CentralizedCritic(vbs_obs_dim, fbs_obs_dim, global_extra_dim)
        elif critic_arch == "attention":
            self.critic = AttentionCritic(vbs_obs_dim, fbs_obs_dim, global_extra_dim)
        else:
            raise ValueError(
                f"unknown critic_arch {critic_arch!r} (expected 'deepsets' or 'attention')")
        self.critic = self.critic.to(self.device)
        self.actor_optimizer = optim.Adam(
            list(self.vbs_actor.parameters()) + list(self.fbs_actor.parameters()), lr=lr, eps=1e-5)
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=lr, eps=1e-5)

    def set_learning_rate(self, learning_rate: float) -> None:
        """Apply the same annealed rate to actor and critic optimizers."""
        for optimizer in (self.actor_optimizer, self.critic_optimizer):
            for group in optimizer.param_groups:
                group["lr"] = float(learning_rate)

    def get_action(self, obs, agent_type, action_mask=None):
        net = self.vbs_actor if agent_type == "vbs" else self.fbs_actor
        net.eval()
        with torch.no_grad():
            action, log_prob, _ = net.get_action(obs.to(self.device), action_mask=action_mask)
        return action.cpu().item(), log_prob.cpu().item()

    def get_value(self, vbs_feats, fbs_feats, global_extra, fbs_host_vbs_indices=None):
        """Returns {"team": float, "vbs": List[float], "fbs": List[float]} with
        one value per agent, in the vbs_feats/fbs_feats row order produced by
        env.get_global_state(). Supply the same fbs_host_vbs_indices to
        update_critic so training runs on the exact forward path used here."""
        self.critic.eval()
        with torch.no_grad():
            out = self.critic(
                vbs_feats.to(self.device), fbs_feats.to(self.device),
                global_extra.to(self.device),
                fbs_host_vbs_indices=fbs_host_vbs_indices,
            )
            return {
                "team": out["team"].cpu().item(),
                "vbs": out["vbs"].squeeze(0).cpu().tolist(),
                "fbs": out["fbs"].squeeze(0).cpu().tolist(),
            }

    def update_actor(self, batch_data: Dict[str, List], agent_type: str,
                     clip_coef: float = 0.2, ent_coef: float = 0.01,
                     ppo_epochs: int = 4, batch_size: int = 64,
                     target_kl: float = None):
        actor = self.vbs_actor if agent_type == "vbs" else self.fbs_actor
        actor.train()

        b_obs = torch.stack(batch_data["obs"]).to(self.device)
        b_actions = torch.tensor(batch_data["actions"], dtype=torch.long, device=self.device)
        b_logprobs = torch.tensor(batch_data["logprobs"], dtype=torch.float32, device=self.device)
        b_advantages = torch.tensor(batch_data["advantages"], dtype=torch.float32, device=self.device)
        b_masks = torch.stack(batch_data["masks"]).to(self.device) if batch_data.get("masks") else None

        dataset_size = b_obs.shape[0]
        for name, tensor in [("actions", b_actions), ("logprobs", b_logprobs), ("advantages", b_advantages)]:
            if tensor.shape[0] != dataset_size:
                raise ValueError(
                    f"Size mismatch: 'obs' has size {dataset_size}, but '{name}' has size {tensor.shape[0]}.")

        b_advantages = (b_advantages - b_advantages.mean()) / (b_advantages.std() + 1e-8)
        indices = torch.arange(dataset_size, device=self.device)

        approx_kls, clip_fracs = [], []
        epochs_run = 0
        for epoch in range(ppo_epochs):
            perm = torch.randperm(dataset_size, device=self.device)
            indices = indices[perm]
            epoch_kls = []
            for start in range(0, dataset_size, batch_size):
                mb_idx = indices[start:start + batch_size]
                mb_masks = b_masks[mb_idx] if b_masks is not None else None

                _, new_logprob, entropy = actor.get_action(
                    b_obs[mb_idx], action=b_actions[mb_idx], action_mask=mb_masks
                )
                logratio = new_logprob - b_logprobs[mb_idx]
                ratio = torch.exp(logratio)
                with torch.no_grad():
                    approx_kl = ((ratio - 1.0) - logratio).mean()
                    clip_frac = ((ratio - 1.0).abs() > clip_coef).float().mean()
                    epoch_kls.append(float(approx_kl.cpu()))
                    approx_kls.append(float(approx_kl.cpu()))
                    clip_fracs.append(float(clip_frac.cpu()))

                pg_loss1 = -b_advantages[mb_idx] * ratio
                pg_loss2 = -b_advantages[mb_idx] * torch.clamp(ratio, 1.0 - clip_coef, 1.0 + clip_coef)
                pg_loss = torch.max(pg_loss1, pg_loss2).mean()

                # Keep the original PPO entropy scale.  Normalized entropy is
                # reported below as a diagnostic only; using it in the loss
                # made the wide VBS policy remain nearly uniform.
                loss = pg_loss - ent_coef * entropy.mean()

                self.actor_optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(
                    list(self.vbs_actor.parameters()) + list(self.fbs_actor.parameters()), max_norm=0.5
                )
                self.actor_optimizer.step()
            epochs_run = epoch + 1
            if target_kl is not None and epoch_kls and np.mean(epoch_kls) > target_kl:
                break

        with torch.no_grad():
            logits = actor.actor(b_obs)
            if b_masks is not None:
                logits = torch.where(b_masks.bool(), logits, torch.full_like(logits, -1e9))
            probs = torch.softmax(logits, dim=-1)
            entropy = -(probs * probs.clamp_min(1e-12).log()).sum(dim=-1)
            normalized_entropy = entropy / math.log(logits.shape[-1])
        return {
            "entropy": float(entropy.mean().cpu()),
            "normalized_entropy": float(normalized_entropy.mean().cpu()),
            "max_probability": float(probs.max(dim=-1).values.mean().cpu()),
            "approx_kl": float(np.mean(approx_kls)) if approx_kls else 0.0,
            "clip_fraction": float(np.mean(clip_fracs)) if clip_fracs else 0.0,
            "epochs_run": float(epochs_run),
        }

    def update_critic(self, joint_batch, vf_coef=0.5, ppo_epochs=4, batch_size=64, clip_coef=0.2):
        """One training row per ENVIRONMENT STEP. "team" targets are scalar per
        step; "vbs"/"fbs" targets are (T, n_agents) matrices — each column
        trains the corresponding per-agent output slot against that agent's
        own return."""
        self.critic.train()
        b_vbs = torch.tensor(np.array(joint_batch["vbs_feats"]), dtype=torch.float32, device=self.device)
        b_fbs = torch.tensor(np.array(joint_batch["fbs_feats"]), dtype=torch.float32, device=self.device)
        b_extra = torch.tensor(np.array(joint_batch["global_extra"]), dtype=torch.float32, device=self.device)

        heads = {
            "team": (joint_batch["team_returns"], joint_batch["team_values"]),
            "vbs": (joint_batch["vbs_returns"], joint_batch["vbs_values"]),
            "fbs": (joint_batch["fbs_returns"], joint_batch["fbs_values"]),
        }
        b_returns = {k: torch.tensor(v[0], dtype=torch.float32, device=self.device) for k, v in heads.items()}
        b_values = {k: torch.tensor(v[1], dtype=torch.float32, device=self.device) for k, v in heads.items()}

        # Train on the same host-paired relational forward path get_value uses.
        host_indices = joint_batch.get("fbs_host_vbs_indices")

        dataset_size = b_returns["team"].shape[0]
        indices = torch.arange(dataset_size, device=self.device)

        losses = []
        for epoch in range(ppo_epochs):
            perm = torch.randperm(dataset_size, device=self.device)
            indices = indices[perm]
            for start in range(0, dataset_size, batch_size):
                mb_idx = indices[start:start + batch_size]
                new_out = self.critic(
                    b_vbs[mb_idx], b_fbs[mb_idx], b_extra[mb_idx],
                    fbs_host_vbs_indices=host_indices,
                )

                loss = 0.0
                for k in ("team", "vbs", "fbs"):

                    nv = new_out[k].reshape(-1)
                    target_returns = b_returns[k][mb_idx].reshape(nv.shape)
                    target_values = b_values[k][mb_idx].reshape(nv.shape)
                    v_unclipped = (nv - target_returns) ** 2
                    v_clipped = target_values + torch.clamp(nv - target_values, -clip_coef, clip_coef)
                    v_clipped_loss = (v_clipped - target_returns) ** 2
                    loss = loss + 0.5 * torch.max(v_unclipped, v_clipped_loss).mean() * vf_coef

                self.critic_optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.critic.parameters(), max_norm=0.5)
                self.critic_optimizer.step()
                losses.append(float(loss.detach().cpu()))
        return {"loss": float(np.mean(losses)) if losses else 0.0}

    def get_deterministic_action(self, obs: torch.Tensor, agent_type: str, action_mask: torch.Tensor = None) -> int:
        actor = self.vbs_actor if agent_type == "vbs" else self.fbs_actor
        actor.eval()
        with torch.no_grad():
            logits = actor.actor(obs.to(self.device))
            if action_mask is not None:
                action_mask = action_mask.to(self.device)
                logits = torch.where(action_mask.bool(), logits, torch.full_like(logits, -1e9))
            action = logits.argmax(dim=-1)
        return action.cpu().item()
