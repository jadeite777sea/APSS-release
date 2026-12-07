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
                action = torch.tanh(mean.squeeze(0))
                return {"action": action}

            elif policy_mode == "group":
                mean, _, _ = self._forward_group(x, idx)
                action = torch.tanh(mean.squeeze(0))
                return {"action": action}

    # --- Sampling (training / collection) ---

    def explore(self, x, idx=None, return_log_probs=False, return_pre_tanh=False,
                policy_mode: str = "base",
                ):
        if policy_mode == "base":
            mean, std, log_std = self._forward_base(x, idx=idx, explore=True)
            dis = TanhNormal(mean, std)
            ent = dis.entropy().sum(-1, keepdim=True)
            dic = {"mean": mean, "log_std": log_std, "ent": ent}
            if return_log_probs:
                action, z = dis.rsample(return_pretanh_value=True)
                log_prob = dis.log_prob(action, pre_tanh_value=z).sum(dim=-1, keepdim=True)
                dic["pre_tanh"] = z.squeeze(0); dic["log_prob"] = log_prob
            else:
                if return_pre_tanh:
                    action, z = dis.rsample(return_pretanh_value=True); dic["pre_tanh"] = z.squeeze(0)
                action = dis.rsample(return_pretanh_value=False)
            dic["action"] = action.squeeze(0)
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
                dic["pre_tanh"] = z.squeeze(0); dic["log_prob"] = log_prob
            else:
                if return_pre_tanh:
                    action, z = dis.rsample(return_pretanh_value=True); dic["pre_tanh"] = z.squeeze(0)
                action = dis.rsample(return_pretanh_value=False)
            dic["action"] = action.squeeze(0)
            if hasattr(self, "group_heads"):
                gid = self.group_heads.task_to_group[idx.long()]
                dic["policy_id"] = (gid + 1).long()
            return dic

    def forward(self, x, idx=None, explore=True, policy_mode: str = "base"):
        if (policy_mode == "base") or (not hasattr(self, "group_heads")):
            y = super().forward(x, idx=idx, explore=explore)
            return self._split_mu_logstd(y)
        return self._forward_group(x, idx)