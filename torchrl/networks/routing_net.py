from __future__ import annotations
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchrl.networks.utils.init as init
import copy
import math
from   torchrl.networks.utils.utils_expand import expand_key_bias
from   torchrl.networks.utils.base import MLPBase
from typing import Union


def const_init(w, alpha=0, value=0.0):
    with torch.no_grad():
        w.fill_(value)

from functools import partial
CONST0 = partial(const_init, value=0.0)

def _infer_in_dim_from_expert(expert: torch.nn.Module):
        if hasattr(expert, "in_features"):
            return expert.in_features
        for m in expert.modules():
            if isinstance(m, torch.nn.Linear):
                return m.in_features
        return None

class GateLayer(nn.Module):
    """
    Manage per-layer gating parameters:
      - keys:  [E] vectors, each shape=[d_q]
      - biases:[E] scalars
      - masks: [T, E] buffer (0/1), per-task expert masking
    """
    def __init__(self, query_dim:int, task_num:int, device=None, init_fn=None, bias_init=0.1):
        super().__init__()
        self.query_dim = query_dim
        self.init_fn   = init_fn or (lambda w, alpha=0: nn.init.xavier_uniform_(w))
        self.keys   = nn.ParameterList()
        self.biases = nn.ParameterList()
        self.register_buffer("masks", torch.empty(task_num, 0, device=device))  # [T, E]
        


    @property
    def device(self):
        return self.masks.device

    def insert_expert_at(
        self, pos: int, mask_col: torch.Tensor,
        bias_init=0.1,
        key_value: torch.Tensor = None,
        bias_value: torch.Tensor = None,
    ):
        device = self.masks.device
        T, E = self.masks.shape
        assert 0 <= pos <= E
        if mask_col is None:
            mask_col = torch.ones(T, device=device)

        key = nn.Parameter(torch.empty(self.query_dim, device=device))
        with torch.no_grad():
            if key_value is None:
                self.init_fn(key.view(1, -1), alpha=0)
            else:
                key.copy_(key_value.to(device))

        bias = nn.Parameter(torch.tensor(bias_init, device=device))
        with torch.no_grad():
            if bias_value is not None:
                bias.copy_(bias_value.to(device))

        keys = list(self.keys);  keys.insert(pos, key);   self.keys   = nn.ParameterList(keys)
        biases = list(self.biases); biases.insert(pos, bias); self.biases = nn.ParameterList(biases)
        m = self.masks
        self.masks = torch.cat([m[:, :pos], mask_col.view(-1, 1), m[:, pos:]], dim=1)

        return key, bias
    
    def append_expert(self, mask_col: torch.Tensor=None, bias_init=0.1):
        return self.insert_expert_at(self.masks.shape[1], mask_col, bias_init)

    def stacked(self):
        K = torch.stack([k for k in self.keys], dim=0)
        b = torch.stack([b.reshape(-1) for b in self.biases], dim=0)
        return K, b

    def num_experts(self):
        return len(self.keys)


def null_activation(x):
    return x

def sample_gumbel(logits):
    eps = 1e-20
    U = logits.clone()
    U.uniform_(0, 1)
    return -torch.log( -torch.log( U + eps))



class SharedEncoder(nn.Module):
    """Shared embedding encoder extracted from RoutingNet:
      z = act( base(base_x) );  e = em_base(em_x);  if cond_ob: e = e * z;  returns e or optional z fusion
    Defaults to returning e (closest to original forward info flow); 'mul'/'cat' fusion available.
    """
    def __init__(self, base_type, input_shape, hidden_shapes, em_hidden_shapes,
                 activation_func=F.relu, cond_ob=False, fuse="mul", **kwargs):
        super().__init__()
        self.activation_func = activation_func
        self.cond_ob = cond_ob
        self.fuse = fuse  # 'mul' | 'cat' | 'e_only' | 'z_only'

        self.base_input_shape = np.sum(input_shape[:-1])
        self.em_input_shape   = input_shape[-1]

        self.base = base_type(
            last_activation_func = null_activation,
            input_shape          = self.base_input_shape,
            activation_func      = activation_func,
            hidden_shapes        = hidden_shapes,
            **kwargs
        )
        self.em_base = base_type(
            last_activation_func = null_activation,
            input_shape          = self.em_input_shape,
            activation_func      = activation_func,
            hidden_shapes        = em_hidden_shapes,
            **kwargs
        )

        self.z_dim  = self.base.output_shape
        self.e_dim  = self.em_base.output_shape
        if fuse == "cat":
            self.fuse_proj = nn.Linear(self.z_dim + self.e_dim, self.e_dim)

        if fuse == "cat_simple":
            self.cat_mlp = base_type(
                last_activation_func = null_activation,
                input_shape          = self.base_input_shape + self.em_input_shape,
                activation_func      = activation_func,
                hidden_shapes        = em_hidden_shapes,
                **kwargs
            )
            self.cat_dim = self.cat_mlp.output_shape

    def encode(self, x):
        assert x.shape[-1] == self.base_input_shape + self.em_input_shape


        if self.fuse == "cat_simple":
            h = self.cat_mlp(x)                  # [B, cat_dim]
            return self.activation_func(h)
        
        base_x = x[..., :self.base_input_shape]
        em_x   = x[..., self.base_input_shape:]

        z = self.base(base_x)
        e = self.em_base(em_x)

        if self.cond_ob:
            e = e * z

        z = self.activation_func(z)

        if self.fuse == "mul":
            return e
        elif self.fuse == "e_only":
            return e
        elif self.fuse == "z_only":
            return z
        elif self.fuse == "cat":
            h = torch.cat([z, e], dim=-1)
            return self.activation_func(self.fuse_proj(h))
        else:
            return e

    def encode_pair(self, x):
        """
        Returns (z, e):
          z = act(base(base_x))
          e = em_base(em_x); if cond_ob: e = e * z
        Allows RoutingNet.forward to feed z into module_input and e into gate_input.
        """
        assert x.shape[-1] == self.base_input_shape + self.em_input_shape

        if self.fuse == "cat_simple":
            base_x = x[..., :self.base_input_shape]
            em_x   = x[..., self.base_input_shape:]

            z = self.cat_mlp(x)
            z = self.activation_func(z)

            e = self.em_base(em_x)
            if self.cond_ob:
                e = e * z

            return z, e
        
        base_x = x[..., :self.base_input_shape]
        em_x   = x[..., self.base_input_shape:]

        z = self.base(base_x)
        e = self.em_base(em_x)
        if self.cond_ob:
            e = e * z

        

        if self.fuse == "cat":
            h = torch.cat([z, e], dim=-1)
            z=self.activation_func(self.fuse_proj(h))
        else:
            z = self.activation_func(z)

        return z, e

    @property
    def output_dim(self):
        if self.fuse in ("mul", "e_only", "cat"):
            return self.e_dim
        elif self.fuse == "z_only":
            return self.z_dim
        return self.e_dim

    def reset_parameters(self):
        """
        Reset all shared encoder parameters, including base and em_base.
        Calls `reset_parameters` on base and em_base to reinitialize their weights.
        """
        # Reset the base and em_base parameters using their respective reset_parameters methods
        self.base.reset_parameters()
        self.em_base.reset_parameters()
        print("SharedEncoder reset")
        
class PolicyHeadMLP(nn.Module):
    """
    Lightweight actor head: trunk(MLPBase) + last(nn.Linear)
    Output dim = act_dim (e.g. action mean; for Gaussian policy, outputs mu while logstd is maintained separately)
    """
    def __init__(self, in_dim, act_dim, base_type=MLPBase,
                 hidden_shapes=(256, 256), activation_func=F.relu,
                 last_init=init.uniform_init, **kwargs):
        super().__init__()
        self.trunk = base_type(
            last_activation_func = activation_func,
            input_shape          = in_dim,
            activation_func      = activation_func,
            hidden_shapes        = hidden_shapes,
            **kwargs
        )
        self.last = nn.Linear(self.trunk.output_shape, act_dim)
        last_init(self.last)
        self.last_init = last_init

    def forward(self, z):
        h = self.trunk(z)
        return self.last(h)

    @torch.no_grad()
    def init_from(self, other:"PolicyHeadMLP", reset_last=True):
        self.trunk.load_state_dict(other.trunk.state_dict(), strict=True)
        self.last.load_state_dict(other.last.state_dict(), strict=True)
        if reset_last:
            nn.init.xavier_uniform_(self.last.weight)
            nn.init.zeros_(self.last.bias)

    @torch.no_grad()
    def reset_parameters(self):
        """
        Reset parameters of trunk and last layers.
        - trunk: calls its own reset_parameters if available
        - last: uses last_init from construction; falls back to xavier+0
        """
        if hasattr(self.trunk, "reset_parameters"):
            self.trunk.reset_parameters()
        else:
            for m in self.trunk.modules():
                if isinstance(m, nn.Linear):
                    nn.init.xavier_uniform_(m.weight)
                    if m.bias is not None:
                        nn.init.zeros_(m.bias)

        if getattr(self, "last_init", None) is not None:
            self.last_init(self.last)
        else:
            nn.init.xavier_uniform_(self.last.weight)
            if self.last.bias is not None:
                nn.init.zeros_(self.last.bias)


class GroupedHeads(nn.Module):
    """
    Input h can be:
      - [B, Z] + task_ids:[B]  (per-sample task index)
      - [B, T, Z]               (task axis in dim-1, computes all tasks at once)
    Output:
      - [B, out_dim] or [B, T, out_dim]
    """
    def __init__(self, *,
                 task_num: int,
                 k_groups: int,
                 in_dim:  int,
                 out_dim: int | None = None,
                 act_dim: int | None = None,
                 base_type=MLPBase,
                 head_hidden=(256, 256),
                 last_init=init.uniform_init,
                 include_base_head: bool = False,
                 **kwargs):
        super().__init__()
        self.k_groups = k_groups
        self.task_num = task_num
        
        self.in_dim   = in_dim
        if out_dim is None and act_dim is not None:
            out_dim = act_dim
        if out_dim is None:
            raise ValueError("GroupedHeads: out_dim or act_dim must be provided")
        self.out_dim  = out_dim

        self.include_base_head = include_base_head
        if include_base_head:
            self.base_head_on_h = PolicyHeadMLP(
                in_dim, self.out_dim, base_type=base_type,
                hidden_shapes=head_hidden, last_init=last_init, **kwargs
            )

        self.group_heads = nn.ModuleList([
            PolicyHeadMLP(in_dim, self.out_dim, base_type=base_type,
                          hidden_shapes=head_hidden, last_init=last_init, **kwargs)
            for _ in range(k_groups)
        ])

        self.register_buffer("task_to_group",
                             torch.zeros(task_num, dtype=torch.long))

    
    
    @torch.no_grad()
    def reset_parameters(self, reset_base_head: bool = False):
        """
        Reset all group head parameters (and optional base_head_on_h).
        Does not change task_to_group mapping; only reinitializes head network weights.
        """
        for i, gh in enumerate(self.group_heads):
            if hasattr(gh, "reset_parameters"):
                gh.reset_parameters()
            else:
                for m in gh.modules():
                    if isinstance(m, nn.Linear):
                        nn.init.xavier_uniform_(m.weight)
                        if m.bias is not None:
                            nn.init.zeros_(m.bias)
            # print(f"[GroupedHeads] reset group_head[{i}]")

        if self.include_base_head and reset_base_head and hasattr(self, "base_head_on_h"):
            self.base_head_on_h.reset_parameters()

        print("[GroupedHeads] all heads have been reset (reset_base_head={})"
              .format(reset_base_head))
    @torch.no_grad()
    def init_groups_from(self, ref_head: 'PolicyHeadMLP', reset_last=True):
        for gh in self.group_heads:
            gh.init_from(ref_head, reset_last=reset_last)

    def set_task_to_group(self, mapping: torch.Tensor | list):
        if not isinstance(mapping, torch.Tensor):
            mapping = torch.tensor(mapping, dtype=torch.long, device=self.task_to_group.device)
        assert mapping.shape == self.task_to_group.shape
        self.task_to_group.data.copy_(mapping.to(self.task_to_group.device))

    def _head_forward(self, gi: int, h_sub: torch.Tensor, task_ids_sub=None):
        """Single group-head forward: u = trunk(h) -> out = last(u)."""
        head = self.group_heads[gi]
        u = head.trunk(h_sub)
        return head.last(u)

    def _route_2d(self, h: torch.Tensor, task_ids: torch.Tensor, mode: str):
        # h:[B,Z], task_ids:[B]
        B, Z = h.shape
        assert Z == self.in_dim, f"h last dim {Z} != in_dim {self.in_dim}"
        g_sample = self.task_to_group[task_ids.long()]     # [B]
        outs = h.new_zeros(B, self.out_dim)

        for gi in range(self.k_groups):
            m = (g_sample == gi)
            if not m.any():
                continue
            outs[m] = self._head_forward(gi, h[m], task_ids[m])   # [B_gi, out_dim]

        if mode == "base_on_h":
            assert self.include_base_head, "include_base_head=False does not support base_on_h"
            return self.base_head_on_h(h)                  # [B, out_dim]
        return outs

    def _route_3d(self, h: torch.Tensor, mode: str):
        B, T, Z = h.shape
        assert Z == self.in_dim, f"h last dim {Z} != in_dim {self.in_dim}"
        g_per_task = self.task_to_group                   # [T]
        outs = h.new_zeros(B, T, self.out_dim)

        for gi in range(self.k_groups):
            mask_t = (g_per_task == gi)                   # [T]
            if not mask_t.any():
                continue
            cols = torch.nonzero(mask_t, as_tuple=False).reshape(-1)
            h_sel = h[:, mask_t, :].reshape(-1, Z)
            task_ids_sub = None
            y_sel = self._head_forward(gi, h_sel, task_ids_sub).reshape(B, -1, self.out_dim)
            outs[:, mask_t, :] = y_sel

        if mode == "base_on_h":
            assert self.include_base_head
            y_all = self.base_head_on_h(h.reshape(-1, Z)).reshape(B, T, self.out_dim)
            return y_all
        return outs

    def forward(self, h: torch.Tensor, task_ids: torch.Tensor | None = None, mode: str = "group"):
        dev = next(self.parameters()).device
        h = h.to(dev)
        if task_ids is not None:
            task_ids = task_ids.to(dev)

        if h.dim() == 2:
            assert task_ids is not None and task_ids.dim() == 1 and task_ids.size(0) == h.size(0)
            return self._route_2d(h, task_ids, mode)
        elif h.dim() == 3:
            out = self._route_3d(h, mode)
            B, T, D = out.shape
            assert D == self.out_dim
            return out
        else:
            raise ValueError(f"Unsupported h.dim()={h.dim()}")


class RoutingModule(nn.Module):
    def __init__(
            self,
            module_input_shape,
            module_num,
            module_hidden,
            gate_input_shape,
            gate_hiddens,
            top_k = None,   # soft if None
            rescale_prob = True,
            route_as_sample = False,
            use_resnet = True,
            resrouting = False,
            explore_sample = False,
            temperature_sample = False,
            module_hidden_init_func = init.basic_init,
            activation_func = F.relu,
            max_module_num = None,
            task_num = None,
            expert_type: str = "mlp",
            ):
        super().__init__()

        self.scale=False

        self.module_num = module_num

        self.expert_type = expert_type
        self.expert_cfg  = {"hidden_shapes": [module_hidden, module_hidden]}

        

        self.max_num = max_module_num

        self.top_k = top_k

        


        self.rescale_prob = rescale_prob

        self.route_as_sample = route_as_sample
        self.use_resnet = use_resnet
        self.resrouting = resrouting
        self.explore_sample = explore_sample
        self.temperature_sample = temperature_sample

        self.activation_func = activation_func

        self.module_hidden = module_hidden

        self.task_num = task_num

        self.module_hidden_init_func=module_hidden_init_func
        # ---- 1. per‑layer experts (2D ModuleList) ----
        self.module_fcs = nn.ModuleList()
        # layer-0
        first = nn.ModuleList([ self._make_expert(module_input_shape, self.module_hidden) ])
        self.module_fcs.append(first)

        # deeper
        for _ in range(1, module_num):
            self.module_fcs.append(nn.ModuleList([ self._make_expert(self.module_hidden, self.module_hidden) ]))
        
        self.gates = nn.ModuleList([])

        gate_fc_input_shape = gate_input_shape
        for gate_hidden in gate_hiddens:
            gate_fc = nn.Linear(gate_fc_input_shape, gate_hidden)
            module_hidden_init_func(gate_fc)
            self.gates.append(gate_fc)
            gate_fc_input_shape = gate_hidden
        self.query_dim = gate_hiddens[-1]


        device_for_gate = self.gates[-1].weight.device
        self.gate_layers = nn.ModuleList()
        for l in range(1, module_num + 1):
            gl = GateLayer(query_dim=self.query_dim,
                           task_num=self.task_num,
                           device=device_for_gate,
                           init_fn=init._fanin_vec_init,
                           bias_init=0.1)
            for _ in range(l):
                gl.append_expert(mask_col=None, bias_init=0.1)
            self.gate_layers.append(gl)

        self.shape_list = []

    def reset_gate_parameters(self, layer_idx=None):
        """
        Reset gate parameters for all layers or a specific layer.
        Preserves original initialization scheme
        """
        if layer_idx is None:
            for i, gl in enumerate(self.gate_layers):
                for key in gl.keys:
                    #print(f"Before resetting gate layer {i} key weights:")

                    gl.init_fn(key.data)

                    #print(f"After resetting gate layer {i} key weights:")

                for bias in gl.biases:
                    #print(f"Before resetting gate layer {i} bias:")

                    bias.data.fill_(0.1)

                    #print(f"After resetting gate layer {i} bias:")

            print("Reset all routing vector parameters")
        else:
            gl = self.gate_layers[layer_idx]
            for key in gl.keys:
                #print(f"Before resetting gate layer {layer_idx} key weights:")

                gl.init_fn(key.data)

                #print(f"After resetting gate layer {layer_idx} key weights:")

            for bias in gl.biases:
                #print(f"Before resetting gate layer {layer_idx} bias:")

                bias.data.fill_(0.1)

                #print(f"After resetting gate layer {layer_idx} bias:")


    def reset_expert_parameters(self, layer_idx=None, expert_pos=None, init_mode="rand"):
        """
        Reset expert parameters, or a specific layer's experts.
        - layer_idx: layer index to reset; None means all layers.
        - expert_pos: expert position within the layer; None means all experts.
        - init_mode: "rand" for random init, "copy" to duplicate a given expert.
        """
        if layer_idx is None:
            for l, layer in enumerate(self.module_fcs):
                for e, expert in enumerate(layer):
                    self.reset_expert_parameters(layer_idx=l, expert_pos=e, init_mode=init_mode)
        else:
            assert 0 <= layer_idx < len(self.module_fcs)
            assert 0 <= expert_pos < len(self.module_fcs[layer_idx])

            expert = self.module_fcs[layer_idx][expert_pos]
            
            if init_mode == "rand":
                expert.reset_parameters()  
            elif init_mode == "copy":
                donor_layer, donor_pos = self._find_donor_expert(expert_pos)
                donor_expert = self.module_fcs[donor_layer][donor_pos]
                expert.load_state_dict(donor_expert.state_dict())
            else:
                raise ValueError(f"Invalid init_mode: {init_mode}")

            with torch.no_grad():
                if hasattr(expert, 'bias') and expert.bias is not None:
                    expert.bias.fill_(0)

            print(f"Expert at layer {layer_idx}, position {expert_pos} has been reset.")
        


    def _make_expert(self, in_dim, out_dim):
        if self.expert_type == "linear":
            m = nn.Linear(in_dim, out_dim)
            self.module_hidden_init_func(m)
            return m
        elif self.expert_type == "mlp":
            m = MLPBase(
                input_shape=in_dim,
                hidden_shapes=self.expert_cfg.get("hidden_shapes", [out_dim]),
                last_activation_func = null_activation,
                activation_func      = self.activation_func,
            )
            return m
        else:
            raise ValueError(f"unknown expert_type: {self.expert_type}")

    def _total_experts_before(self, layer_idx: int) -> int:
        """Exclusive: does not include layer_idx itself; layer_idx=0 returns 0."""
        return sum(len(layer) for layer in self.module_fcs[:layer_idx])

    def _total_experts_upto(self, layer_idx: int) -> int:
        """Inclusive: includes layer_idx itself."""
        return sum(len(layer) for layer in self.module_fcs[:layer_idx+1])

    def get_architecture(self):
        """
        Return current network shape (list of expert counts per layer).
        e.g. [3, 2, 1] means 3 layers:
            layer-0 has 3 experts
            layer-1 has 2 experts
            layer-2 has 1 expert
        """
        return [len(layer_experts) for layer_experts in self.module_fcs]
    
    

    def grow_one_module(self, task_mask_vec=None, optimizer=None):
        """
        Append 1 expert to the last layer and create a GateLayer for it.
        New layer gate column order = [all old columns] + [new expert].
        """
        device = self.module_fcs[0][0].weight.device
        if task_mask_vec is None:
            task_mask_vec = torch.ones(self.task_num, device=device)

        new_fc = nn.Linear(self.module_hidden, self.module_hidden, device=device)
        self.module_hidden_init_func(new_fc)
        self.module_fcs.append(nn.ModuleList([new_fc]))

        prev_mask = (self.gate_layers[-1].masks if len(self.gate_layers) > 0
                    else torch.ones(self.task_num, 0, device=device))  # [T, E_prev]

        gl = GateLayer(query_dim=self.query_dim, task_num=self.task_num,
                    device=device, init_fn=init._fanin_vec_init, bias_init=0.1)

        for c in range(prev_mask.shape[1]):
            key_c, bias_c = gl.append_expert(mask_col=prev_mask[:, c])
            if optimizer is not None:
                optimizer.add_param_group({'params': [key_c, bias_c]})

        key_new, bias_new = gl.append_expert(mask_col=task_mask_vec)
        self.gate_layers.append(gl)

        if optimizer is not None:
            optimizer.add_param_group({'params': new_fc.parameters()})
            optimizer.add_param_group({'params': [key_new, bias_new]})

        self.module_num += 1
        return new_fc, key_new, bias_new



    @torch.no_grad()
    def preserve_function_after_dup(self, *, layer_idx: int, donor_pos: int, new_pos: int,
                                    mode: str = "split", split: float = 0.5):
        """
        Insert at layer `layer_idx`, old column=donor_pos, new column=new_pos.
        mode:
        - "dormant": new column dormant -> function strictly preserved (safe for any temp/topk)
        - "split":   soft-routing split (only reliable when temp=1 and top_k=None)
        """
        donor_gc = self._total_experts_before(layer_idx) + donor_pos
        new_gc   = self._total_experts_before(layer_idx) + new_pos

        if mode == "dormant":
            VERY_NEG = -30.0
            for gl in self.gate_layers[layer_idx:]:
                gl.biases[new_gc].fill_(gl.biases[new_gc].item() + VERY_NEG)
            return

        if mode == "split":
            s = float(split)
            assert 0.0 < s < 1.0, "split must be in (0,1)"
            delta_old = math.log(1.0 - s)
            delta_new = math.log(s)
            for gl in self.gate_layers[layer_idx:]:
                gl.biases[donor_gc].add_(delta_old)
                gl.biases[new_gc].add_(delta_new)
    def insert_parallel_module(
        self,
        layer_idx: int,
        task_mask_vec=None,
        optimizer=None,
        expert_pos: int=None,
        *,
        init_mode: str = "rand",          # "rand" | "copy"
        donor: tuple = None,
        gate_init: str = "rand",          # "rand" | "copy"
        gate_bias_boost: float = 0.0,
        lr_mult: float = None,
        copy_opt_state: bool = False,
        preserve_mode: str = "split",   # None | "dormant" | "split"
        preserve_split: float = 0.5,
        function_keep= True
        ):
        assert 0 <= layer_idx < len(self.module_fcs)
        try:
            device = next(self.parameters()).device
        except StopIteration:
            device = torch.device("cpu")
        if task_mask_vec is None:
            task_mask_vec = torch.ones(self.task_num, device=device)

        if layer_idx == 0:
            exemplar = self.module_fcs[layer_idx][0]
            in_dim = _infer_in_dim_from_expert(exemplar)
            if in_dim is None:
                in_dim = getattr(self, "module_input_dims", [None]*len(self.module_fcs))[layer_idx]
        else:
            in_dim = self.module_hidden

        new_fc = self._make_expert(in_dim, self.module_hidden)


        if init_mode == "copy":
            assert donor is not None, "init_mode='copy' requires donor"
            d_layer, d_pos = donor
            donor_fc = self.module_fcs[d_layer][d_pos]

            with torch.no_grad():
                sd_src = donor_fc.state_dict()
                sd_dst = new_fc.state_dict()

                try:
                    new_fc.load_state_dict(sd_src, strict=True)
                    copied_ok = True
                except RuntimeError:
                    copied_ok = False

                if not copied_ok:
                    copied = 0
                    for k, v in sd_src.items():
                        if k in sd_dst and sd_dst[k].shape == v.shape:
                            sd_dst[k].copy_(v)
                            copied += 1
                    new_fc.load_state_dict(sd_dst, strict=False)

                    if copied == 0:
                        self.module_hidden_init_func(new_fc)

        new_fc.to(device)
        experts = list(self.module_fcs[layer_idx])
        if expert_pos is None:
            expert_pos = len(experts)
        assert 0 <= expert_pos <= len(experts)
        experts.insert(expert_pos, new_fc)
        self.module_fcs[layer_idx] = nn.ModuleList(experts)

        if optimizer is not None:
            group = {'params': new_fc.parameters()}
            if lr_mult is not None:
                base = optimizer.param_groups[0]
                for k, v in base.items():
                    if k != 'params':
                        group[k] = v
                group['lr'] = base['lr'] * lr_mult
            optimizer.add_param_group(group)

        global_col = self._total_experts_before(layer_idx) + expert_pos

        if gate_init == "copy":
            assert donor is not None, "gate_init='copy' requires donor"
            d_layer, d_pos = donor
            donor_global_col = self._total_experts_before(d_layer) + d_pos

        for j in range(layer_idx, len(self.gate_layers)):
            if gate_init == "copy":
                ksrc = self.gate_layers[j].keys[donor_global_col].detach()
                bsrc = self.gate_layers[j].biases[donor_global_col].detach()
                key_j, bias_j = self.gate_layers[j].insert_expert_at(
                    global_col, task_mask_vec, key_value=ksrc, bias_value=bsrc)
            else:
                key_j, bias_j = self.gate_layers[j].insert_expert_at(
                    global_col, task_mask_vec)

            if gate_bias_boost != 0.0:
                with torch.no_grad():
                    bias_j.add_(gate_bias_boost)

            if optimizer is not None:
                group = {'params': [key_j, bias_j]}
                if lr_mult is not None:
                    base = optimizer.param_groups[0]
                    for k, v in base.items():
                        if k != 'params':
                            group[k] = v
                    group['lr'] = base['lr'] * lr_mult
                optimizer.add_param_group(group)

        
        
        
        
        
        
        if function_keep:
            if preserve_mode is not None:
                donor_pos = (donor[1] if (init_mode == "copy" and donor is not None) else None)
                self.preserve_function_after_dup(
                    layer_idx=layer_idx,
                    donor_pos=donor_pos,
                    new_pos=expert_pos,
                    mode=preserve_mode,
                    split=preserve_split,
                )
        
        # if copy_opt_state and optimizer is not None and init_mode == "copy":

        self.module_num += 1
        return new_fc
        
    def gate_forward(self, gate_input):
        """
        gate_input(q) shape:
        - (T, d_q) or (B, T, d_q)
        Returns: list[Tensor], one logits tensor per layer:
        - (T, E_l) or (B, T, E_l), where E_l is the number of columns in that layer's GateLayer
            (= number of selectable experts in that layer, in canonical order)
        """
        q = gate_input
        for fc in self.gates:
            q = self.activation_func(fc(q))

        is_batched = (q.dim() == 3)  # True: (B,T,d_q) ; False: (T,d_q)
        gate_logits_list = []

        for gl in self.gate_layers:             # gl: GateLayer
            K_l, b_l = gl.stacked()             # K_l: [E,d_q], b_l: [E]
            E = K_l.size(0)
            if E == 0:
                empty_logits = q.new_empty((*q.shape[:-1], 0))
                gate_logits_list.append(empty_logits)
                continue

            if not self.scale:            
                if is_batched:
                    # (B,T,d_q) @ (d_q,E) -> (B,T,E)
                    logits_raw = torch.matmul(q, K_l.t()) + b_l.view(1, 1, E)
                else:
                    # (T,d_q) @ (d_q,E) -> (T,E)
                    logits_raw = torch.matmul(q, K_l.t()) + b_l.view(1, E)
            else:
                q_hat  = F.normalize(q,    dim=-1)
                K_hat  = F.normalize(K_l,  dim=-1)          # (E,d)
                if is_batched:
                    logits_raw =  torch.matmul(q_hat, K_hat.t()) + torch.tanh(b_l).view(1,1,E)
                else:
                    logits_raw =  torch.matmul(q_hat, K_hat.t()) + torch.tanh(b_l).view(1,E)

            allow = (gl.masks > 0)              # [T,E] bool
            any_allowed = allow.any(dim=-1, keepdim=True)   # [T,1]
            base_allow  = allow | (~any_allowed)            # [T,E]
            if is_batched:
                base_allow = base_allow.unsqueeze(0)

            NEG_LARGE = torch.finfo(logits_raw.dtype).min / 10 if logits_raw.is_floating_point() else -1e9
            logits = logits_raw.masked_fill(~base_allow, NEG_LARGE)

            gate_logits_list.append(logits)

        return gate_logits_list
    
    def forward(self,
            module_input,
            gate_input,
            idx=None,
            explore=True):

        gate_logits_list = self.gate_forward(gate_input)

        n_layers  = len(self.module_fcs)
        
        n_experts = [logits.shape[-1] for logits in gate_logits_list]

        gates_list, gates_onehot_list = [], []
        softmax_gates_list, greater_avg_list = [], []

        sample_gates_onehot_list = [None] * n_layers

        for l, (logits, sample_onehot) in enumerate(zip(gate_logits_list, sample_gates_onehot_list)):

            n_exp = logits.shape[-1]

            if self.top_k is None:
                probs = F.softmax(logits, dim=-1)

                gates      = probs
                onehot     = torch.zeros_like(probs)
                softmax_g  = probs
                thresh     = (1.0 / n_exp) - 1e-7
                greater    = (softmax_g >= thresh).float()

            else:
                if sample_onehot is not None and self.route_as_sample:
                    _, idx_top = sample_onehot.topk(min(self.top_k, n_exp), -1)
                    top_logits = torch.gather(logits, -1, idx_top)
                else:
                    if self.explore_sample and explore:
                        probs = F.softmax(logits, dim=-1)
                        idx_flat = torch.multinomial(probs.view(-1, n_exp), min(self.top_k, n_exp))
                        idx_top  = idx_flat.view(*logits.shape[:-1], -1)
                        top_logits = torch.gather(logits, -1, idx_top)
                    else:
                        top_logits, idx_top = logits.topk(min(self.top_k, n_exp), -1)

                gates_sel = (F.softmax(top_logits, -1) if self.rescale_prob
                            else torch.gather(F.softmax(logits, -1), -1, idx_top))
                gates   = torch.zeros_like(logits).scatter_(-1, idx_top, gates_sel)
                onehot  = F.one_hot(idx_top, n_exp).float().sum(-2)
                softmax_g = F.softmax(logits, -1)
                thresh  = (1.0 / n_exp) - 1e-7
                greater = (softmax_g >= thresh).float()

            gates_list.append(gates)
            gates_onehot_list.append(onehot)
            softmax_gates_list.append(softmax_g)
            greater_avg_list.append(greater)

        
        layer0_outs, layer0_dets = [], []
        for expert_fc in self.module_fcs[0]:
            o = self.activation_func(expert_fc(module_input)) # (B,H)
            layer0_outs.append(o)
            layer0_dets.append(o.detach())

        out        = torch.stack(layer0_outs, dim=-2)         # (B, n_exp0, H)
        out_detach = torch.stack(layer0_dets, dim=-2)

        # ---------- 3. deeper layers ----------
        for layer_idx in range(1, n_layers):
        
            gates = gates_list[layer_idx-1]                   # shape (B, prev_cnt)
            gmask = greater_avg_list[layer_idx-1]

            out_now = (gmask.unsqueeze(-1) * out +
                    (1 - gmask.unsqueeze(-1)) * out_detach) \
                    if (self.resrouting and self.training) else out

            agg_inp = (out_now * gates.unsqueeze(-1)).sum(dim=-2)   # (B, H)

            layer_outs, layer_dets = [], []
            for expert_fc in self.module_fcs[layer_idx]:
                o = self.activation_func(expert_fc(agg_inp))        # (B, H)
                layer_outs.append(o)
                layer_dets.append(o.detach())

            layer_out = torch.stack(layer_outs, dim=-2)             # (B, n_exp_l, H)
            layer_det = torch.stack(layer_dets, dim=-2)

            if self.use_resnet:
                layer_out += agg_inp.unsqueeze(-2)
                layer_det += agg_inp.unsqueeze(-2)

            out        = torch.cat([out, layer_out], dim=-2)
            out_detach = torch.cat([out_detach, layer_det], dim=-2)

        last_gate = gates_list[-1]                          # shape (B, n_total)
        last_out  = (out * last_gate.unsqueeze(-1)).sum(dim=-2)   # (B, H)

        return (last_out,
                torch.cat(gates_list,        -1),
                torch.cat(gates_onehot_list, -1),
                torch.cat(softmax_gates_list,-1))

class RoutingNet(nn.Module):
    def __init__(
            self,
            task_num,
            output_shape,
            base_type,
            input_shape,
            hidden_shapes,
            em_hidden_shapes,
            module_hidden,
            module_num,
            gate_hiddens,
            top_k = None,
            rescale_prob = True,
            route_as_sample = False,
            use_resnet = False,
            resrouting = False,
            cond_ob = False,
            explore_sample = False,
            temperature_sample = False,
            module_hidden_init_func = init.basic_init,
            last_init_func = init.uniform_init,
            activation_func = F.relu,
            fuse="mul",
            fuseg="z_only",
            use_independent_group_encoder: bool = False,
            per_group_encoder: bool = False,
            **kwargs):

        super().__init__()

        self.use_independent_group_encoder = use_independent_group_encoder
        self.per_group_encoder = per_group_encoder

        print(f"RoutingNet: use_independent_group_encoder={self.use_independent_group_encoder}, "
              f"per_group_encoder={self.per_group_encoder}")

        self.task_num = task_num
        self.base_input_shape = np.sum(input_shape[:-1])
        self.em_input_shape   = input_shape[-1]
        self.activation_func  = activation_func
        self.cond_ob          = cond_ob

        print("fuse",fuse)
        print("fuseg",fuseg)
        self.encoder = SharedEncoder(
            base_type       = base_type,
            input_shape     = (self.base_input_shape, self.em_input_shape),
            hidden_shapes   = hidden_shapes,
            em_hidden_shapes= em_hidden_shapes,
            activation_func = activation_func,
            cond_ob         = cond_ob,
            fuse            = fuse,
            **kwargs
        )
        self.group_encoder = None
        self.group_encoders = None

        if self.use_independent_group_encoder and not self.per_group_encoder:
            self.group_encoder = SharedEncoder(
                base_type=base_type,
                input_shape=(self.base_input_shape, self.em_input_shape),
                hidden_shapes=hidden_shapes,
                em_hidden_shapes=em_hidden_shapes,
                activation_func=activation_func,
                cond_ob=cond_ob,
                fuse=fuseg,
                **kwargs
            )


        self.routing_net = RoutingModule(
                                module_input_shape = self.base.output_shape,
                                module_num = module_num,
                                module_hidden = module_hidden,
                                gate_input_shape = self.em_base.output_shape,
                                gate_hiddens = gate_hiddens,
                                top_k = top_k,
                                rescale_prob = rescale_prob,
                                route_as_sample = route_as_sample,
                                use_resnet = use_resnet,
                                resrouting = resrouting,
                                explore_sample = explore_sample,
                                temperature_sample = temperature_sample,
                                module_hidden_init_func = module_hidden_init_func,
                                activation_func = activation_func,
                                task_num = task_num       
                            )
        
        self.last = nn.Linear(module_hidden, output_shape)
        last_init_func(self.last)
    
    @property
    def base(self):
        return self.encoder.base

    @property
    def em_base(self):
        return self.encoder.em_base

    def forward(self, x, idx=None, explore=True):
        z, e = self.encoder.encode_pair(x)

        out, _, _, _ = self.routing_net(
            z, e, idx, explore=explore,
        )
        out = self.last(out)
        return out

    def copy(self):
        return copy.deepcopy(self)
    
    def build_group_heads(self, *,
                      k_groups: int,
                      head_hidden=(256, 256),
                      include_base_head_on_h: bool = False,
                      last_init=init.uniform_init,
                      **kwargs):
        """Phase B: create group heads based on encoder output dim + network output dim."""
        act_dim = self.last.out_features
        gh = GroupedHeads(
            task_num=self.task_num,
            k_groups=k_groups,
            in_dim=self.encoder.output_dim,
            out_dim=act_dim,
            head_hidden=head_hidden,
            last_init=last_init,
            include_base_head=include_base_head_on_h,
            **kwargs
        )
        dev = next(self.parameters()).device
        gh.to(dev)

        self.group_heads = gh
       
        return self.group_heads
    
    def group_encode(self, x: torch.Tensor, task_ids: torch.Tensor | None, *,
                    check: bool = False, verbose: int = 1):
        if not self.use_independent_group_encoder:
            return self.encoder.encode(x)
        if self.group_encoder is not None:
            return self.group_encoder.encode(x)

        assert self.group_encoders is not None, "per_group_encoder=True but build_group_heads() has not been called"
        assert hasattr(self, "group_heads") and hasattr(self.group_heads, "task_to_group")

        dev = x.device
        Z = self.encoder.output_dim
        K = len(self.group_encoders)

        if x.dim() == 2:
            assert task_ids is not None and task_ids.dim() == 1 and task_ids.size(0) == x.size(0)
            ttg = self.group_heads.task_to_group.to(dev)          # [T]
            g_sample = ttg[task_ids.to(dev).long()]               # [B]
            B = x.size(0)
            h_out = x.new_zeros(B, Z)

            for gi, enc in enumerate(self.group_encoders):
                m = (g_sample == gi)
                if m.any():
                    idx = m.nonzero(as_tuple=False).squeeze(1)    # [B_g]
                    h_sel = enc.encode(x.index_select(0, idx))    # [B_g, Z]
                    h_out.index_copy_(0, idx, h_sel)

            if check:
                self._debug_validate_group_encode_2d(x, h_out, g_sample, K, verbose=verbose)
            return h_out

        elif x.dim() == 3:
            B, T, _ = x.shape
            ttg = self.group_heads.task_to_group.to(dev)          # [T]
            
            h_out = x.new_zeros(B, T, Z)

            h_out_t = h_out.transpose(0, 1).contiguous()          # [T, B, Z]
            x_t     = x.transpose(0, 1).contiguous()              # [T, B, D]
            for gi, enc in enumerate(self.group_encoders):
                m_t = (ttg == gi)                                 # [T]
                if m_t.any():
                    idx_t = m_t.nonzero(as_tuple=False).squeeze(1)  # [T_g]
                    h_sel = enc.encode(x_t.index_select(0, idx_t))
                    if h_sel.dim() == 3 and h_sel.shape[0] == idx_t.size(0):
                        h_out_t.index_copy_(0, idx_t, h_sel)
                    else:
                        h_out_t.index_copy_(0, idx_t, h_sel.transpose(0, 1))

            h_out = h_out_t.transpose(0, 1).contiguous()
            if check:
                self._debug_validate_group_encode_3d(x, h_out, ttg, K, verbose=verbose)
            return h_out

        else:
            raise ValueError(f"Unsupported x.dim()={x.dim()}")


    
    
    def set_task_to_group(self, mapping):
        assert hasattr(self, "group_heads"), "call build_group_heads() first"
        self.group_heads.set_task_to_group(mapping)

 

   
    
    def reset_parameters(self, is_group=False, is_encoder=False, is_expert=False, is_router=False):
        if is_encoder:
            self.encoder.reset_parameters()

            if self.use_independent_group_encoder and not self.per_group_encoder:
                if hasattr(self, "group_encoder") and self.group_encoder is not None:
                    print("group_encoder reset")
                    self.group_encoder.reset_parameters()

            # per-group encoders
            if self.use_independent_group_encoder and self.per_group_encoder:
                if hasattr(self, "group_encoders") and self.group_encoders is not None:
                    for enc in self.group_encoders:
                        enc.reset_parameters()

        if is_group:
            if hasattr(self, "group_heads") and self.group_heads is not None:
                print("group_heads reset")
                self.group_heads.reset_parameters()
            else:
                print("[RoutingNet.reset_parameters] warning: group_heads not found, skipping group reset")

        if is_expert:
            self.routing_net.reset_expert_parameters()
            self.last.reset_parameters()

        if is_router:
            self.routing_net.reset_gate_parameters()


        

    @torch.no_grad()
    def _debug_validate_group_encode_2d(self, x, h_out, g_sample, K, verbose=1):
        """2D case: [B, D] -> [B, Z]"""
        assert g_sample.min().item() >= 0 and g_sample.max().item() < K, \
            f"Invalid group id: min={int(g_sample.min())}, max={int(g_sample.max())}, K={K}"

        counts = {gi: int((g_sample == gi).sum().item()) for gi in range(K)}
        if verbose:
            print(f"[GroupEncode-2D] counts per group: {counts}")

        missed = (h_out.abs().sum(dim=-1) == 0).nonzero(as_tuple=False).squeeze(-1)
        assert missed.numel() == 0, f"[GroupEncode-2D] unfilled sample indices: {missed.tolist()}"

        max_err = 0.0
        for gi, enc in enumerate(self.group_encoders):
            idx = (g_sample == gi).nonzero(as_tuple=False).squeeze(1)
            if idx.numel() == 0: 
                continue
            ref = enc.encode(x.index_select(0, idx))              # [B_g, Z]
            cur = h_out.index_select(0, idx)
            err = (ref - cur).abs().max().item()
            max_err = max(max_err, err)
        if verbose:
            print(f"[GroupEncode-2D] max_abs_err(recompute vs h_out) = {max_err:.3e}")

    @torch.no_grad()
    def _debug_validate_group_encode_3d(self, x, h_out, ttg, K, verbose=1):
        """3D case: [B, T, D] -> [B, T, Z]"""
        assert ttg.min().item() >= 0 and ttg.max().item() < K, \
            f"Invalid group id: min={int(ttg.min())}, max={int(ttg.max())}, K={K}"

        counts = {gi: int((ttg == gi).sum().item()) for gi in range(K)}
        if verbose:
            print(f"[GroupEncode-3D] per-task columns per group: {counts}")

        missed_bt = (h_out.abs().sum(dim=-1) == 0).nonzero(as_tuple=False)
        assert missed_bt.numel() == 0, f"[GroupEncode-3D] unfilled positions (B,T): {missed_bt.tolist()}"

        B, T, _ = x.shape
        x_t     = x.transpose(0, 1).contiguous()       # [T,B,D]
        h_out_t = h_out.transpose(0, 1).contiguous()   # [T,B,Z]

        max_err = 0.0
        for gi, enc in enumerate(self.group_encoders):
            idx_t = (ttg == gi).nonzero(as_tuple=False).squeeze(1)
            if idx_t.numel() == 0:
                continue
            ref = enc.encode(x_t.index_select(0, idx_t))
            cur = h_out_t.index_select(0, idx_t)
            if ref.dim() == 3 and ref.shape[0] == idx_t.numel():
                pass  # [T_g,B,Z]
            else:
                ref = ref.transpose(0, 1)

            err = (ref - cur).abs().max().item()
            max_err = max(max_err, err)
        if verbose:
            print(f"[GroupEncode-3D] max_abs_err(recompute vs h_out) = {max_err:.3e}")
