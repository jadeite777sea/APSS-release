import torch
from .routing_net import RoutingNet

class FlattenRoutingNet(RoutingNet):
    def forward(self, input, idx=None, explore=True, policy_mode: str = "base"):
        # Reconstruct x = [base, em] layout expected by RoutingNet (action spliced into base segment)
        em_obs   = input[0][..., -self.em_input_shape:]
        base_obs = input[0][..., :-self.em_input_shape]
        action   = input[1]
        x = torch.cat([base_obs, action, em_obs], dim=-1)

        # Base path: gated routing + self.last
        if (policy_mode == "base") or (not hasattr(self, "group_heads")):
            return super().forward(x, idx, explore)

        # Group path: shared encoder -> group_heads routing
        h = self.group_encode(x, idx)
        return self.group_heads(h, idx, mode="group")