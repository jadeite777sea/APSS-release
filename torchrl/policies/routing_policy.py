import numpy as np
import torch
import torchrl.networks as networks
from .distribution import TanhNormal

LOG_SIG_MAX = 2
LOG_SIG_MIN = -20

class RoutingPolicy(networks.RoutingNet):

    def _split_mu_logstd(self, y):
        mean, log_std = y.chunk(2, dim=-1)
        log_std = torch.clamp(log_std, LOG_SIG_MIN, LOG_SIG_MAX)
        std = torch.exp(log_std)
        return mean, std, log_std

    def _forward_group(self, x, task_ids: torch.Tensor):
        h = self.group_encode(x, task_ids)

        if h.dim() == 2:
            y = self.group_heads(h, task_ids, mode="group")
            return self._split_mu_logstd(y)
        else:
            y_all = self.group_heads(h, task_ids=None, mode="group")
            mean, log_std = y_all.chunk(2, dim=-1)
            log_std = torch.clamp(log_std, LOG_SIG_MIN, LOG_SIG_MAX)
            std = torch.exp(log_std)
            return mean, std, log_std

    def _forward_base(self, x, idx=None, explore=True):
        y = super().forward(x, idx=idx, explore=explore)
        return self._split_mu_logstd(y)

    # --- Inference (evaluation) ---

    def eval_act(self, x, idx=None, policy_mode: str = "base"):
        with torch.no_grad():
            if policy_mode == "base":
                mean, std, log_std = self._forward_base(
                    x, idx=idx, explore=False
                )
                action = torch.tanh(mean)
                return {"action": action}

            elif policy_mode == "group":
                mean, _, _ = self._forward_group(x, idx)
                action = torch.tanh(mean)
                return {"action": action}

    def _explore_mixed_modes(self, x, idx, return_log_probs, return_pre_tanh, pm):
        """
        Rollout with per-task source labels (0 = generalist, 1 = auxiliary).
        Splits the vectorized batch by source, runs each policy branch on its
        tasks, and restores the original batch ordering of actions/outputs.
        """
        pm_t = torch.as_tensor(pm, device=x.device).long().view(-1)
        assert pm_t.shape[0] == x.shape[0], \
            f"policy_mode length {pm_t.shape[0]} != batch size {x.shape[0]}"
        if idx is not None:
            idx = torch.as_tensor(idx, device=x.device).view(-1)

        masks = {0: pm_t == 0, 1: pm_t == 1}
        branch_names = {0: "base", 1: "group"}
        branch_outs = {}
        for code, mask in masks.items():
            if mask.any():
                b_idx = mask.nonzero(as_tuple=False).squeeze(-1)
                sub_idx = idx.index_select(0, b_idx) if idx is not None else None
                branch_outs[code] = self.explore(
                    x.index_select(0, b_idx), idx=sub_idx,
                    return_log_probs=return_log_probs,
                    return_pre_tanh=return_pre_tanh,
                    policy_mode=branch_names[code],
                )

        merged = {}
        first = next(iter(branch_outs.values()))
        for key, val in first.items():
            if not torch.is_tensor(val):
                merged[key] = val
                continue
            full = torch.zeros(
                (x.shape[0],) + tuple(val.shape[1:]),
                dtype=val.dtype, device=val.device,
            )
            for code, out in branch_outs.items():
                full[masks[code]] = out[key]
            merged[key] = full
        return merged

    # --- Sampling (training / collection) ---

    def explore(self, x, idx=None, return_log_probs=False, return_pre_tanh=False,
                policy_mode: str = "base", policy_mode_vec=None):
        # Support per-task policy-source arrays (numpy ndarray or torch Tensor)
        # as passed by the vectorized collector during APSS interaction.
        if isinstance(policy_mode, np.ndarray) or torch.is_tensor(policy_mode):
            return self._explore_mixed_modes(
                x, idx, return_log_probs, return_pre_tanh, policy_mode
            )
        if policy_mode_vec is not None:
            return self._explore_mixed_modes(
                x, idx, return_log_probs, return_pre_tanh, policy_mode_vec
            )

        if policy_mode == "base":
            mean, std, log_std = self._forward_base(x, idx=idx, explore=True)
            dis = TanhNormal(mean, std)
            ent = dis.entropy().sum(-1, keepdim=True)
            dic = {"mean": mean, "log_std": log_std, "ent": ent}
            if return_log_probs:
                action, z = dis.rsample(return_pretanh_value=True)
                log_prob = dis.log_prob(action, pre_tanh_value=z).sum(dim=-1, keepdim=True)
                dic["pre_tanh"] = z; dic["log_prob"] = log_prob
            else:
                if return_pre_tanh:
                    action, z = dis.rsample(return_pretanh_value=True)
                    dic["pre_tanh"] = z
                else:
                    action = dis.rsample(return_pretanh_value=False)
            dic["action"] = action
            dic["policy_id"] = torch.zeros(x.size(0), dtype=torch.long, device=x.device)
            return dic

        elif policy_mode == "group":
            mean, std, log_std = self._forward_group(x, idx)
            dis = TanhNormal(mean, std)
            ent = dis.entropy().sum(-1, keepdim=True)
            dic = {"mean": mean, "log_std": log_std, "ent": ent}
            if return_log_probs:
                action, z = dis.rsample(return_pretanh_value=True)
                log_prob = dis.log_prob(action, pre_tanh_value=z).sum(dim=-1, keepdim=True)
                dic["pre_tanh"] = z; dic["log_prob"] = log_prob
            else:
                if return_pre_tanh:
                    action, z = dis.rsample(return_pretanh_value=True); dic["pre_tanh"] = z
                else:
                    action = dis.rsample(return_pretanh_value=False)
            dic["action"] = action
            if self.group_heads is not None and idx is not None:
                gid = self.group_heads.task_to_group[idx.long()]
                dic["policy_id"] = (gid + 1).long()
            else:
                dic["policy_id"] = torch.zeros(x.size(0), dtype=torch.long, device=x.device)
            return dic

    def forward(self, x, idx=None, explore=True, policy_mode: str = "base"):
        if (policy_mode == "base") or (self.group_heads is None):
            y = super().forward(x, idx=idx, explore=explore)
            return self._split_mu_logstd(y)
        return self._forward_group(x, idx)
