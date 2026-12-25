import torch
from .routing_net import RoutingNet

class FlattenRoutingNet(RoutingNet):
    def forward(self, input, idx=None, explore=True, policy_mode: str = "base"):
        # Reconstruct x = [state, action, task_embedding] so that both branches
        # condition on state, action (for Q), and the one-hot task representation.
        em_obs   = input[0][..., -self.em_input_shape:]
        base_obs = input[0][..., :-self.em_input_shape]
        action   = input[1]
        x = torch.cat([base_obs, action, em_obs], dim=-1)

        # Generalist branch: fully shared task-conditioned MLP Q(s, a, one_hot)
        if (policy_mode == "base") or (self.group_heads is None):
            return super().forward(x, idx, explore)

        # Auxiliary branch: shared encoder F_psi(s, a, e) -> specialized module bank M_j
        h = self.group_encode(x, idx)
        if h.dim() == 3:
            return self.group_heads(h, task_ids=None, mode="group")
        return self.group_heads(h, idx, mode="group")
