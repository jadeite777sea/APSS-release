from __future__ import annotations

import csv
import copy
import os
import time
from collections import deque
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim

import torchrl.algo.utils as atu
from torchrl.apss.grouping import complete_linkage_grouping

class MTSAC():
    """
    Support Different Temperature for different tasks
    """
    def __init__(
            self,
            algo_name,
            env_info=None,
            replay_buffer = None,
            collector = None,
            logger = None,
            device = 'cpu',
            disable_entropy: bool = False,
            discount=0.99,
            num_epochs = 3000,
            epoch_frames = 1000,
            eval_epoch_interval = 50,
            batch_size = 128,
            opt_times = 1,
            min_pool = 0,

            save_interval = 100,
            save_dir = None,
            pretrain_epochs=0,
            target_hard_update_period = 1000,
            use_soft_update = True,
            tau = 0.001,
            pf = None,
            qf1 = None,
            qf2 = None,
            plr = 1e-4,
            qlr = 1e-4,
            alphalr = 1e-4,
            optimizer_class=optim.Adam,
            policy_std_reg_weight=0.,
            policy_mean_reg_weight=0.,
            reparameterization=True,
            automatic_entropy_tuning=True,
            max_log_alpha=None,
            min_log_alpha=None,
            target_entropy=None,
            temp_reweight=False,
            grad_clip=True,
            experience_rate=1.0,

            entropy_rate = 1.0,

            group_update_rate = 1.0,

            reset_before_build_group_heads = False,

            is_group_policy = False , 

            group_reward_scales = [1.0]*3,

            group_reset_on_recluster=False,

            group_recluster_times = 0,

            group_k = 3,
            group_assignment = None,

            ckpt_dir = None,
            ckpt_interval = 0,
            resume = False,

            # APSS paper mode (Algorithm 2)
            apss_mode=False,
            apss_delta=0.2,
            apss_hgrp_steps=3_000_000,
            apss_update_budget_share=0.5,
            apss_head_hidden=(400, 400),

            ):

        self.group_reset_on_recluster = group_reset_on_recluster

        self.ckpt_dir = ckpt_dir
        self.ckpt_interval = int(ckpt_interval)
        self._resume_requested = bool(resume)
        self.start_epoch = 0

        self._group_k_cfg = int(group_k)
        self.group_assignment_cfg = list(group_assignment) if group_assignment is not None else None

        self.group_reward_scales_cfg = group_reward_scales
        self.group_reward_scale_per_task = None
        self.log_alpha_group = None

        self.is_group_policy = is_group_policy


        self.reset_before_build_group_heads = reset_before_build_group_heads  
        
        self.group_update_rate = group_update_rate
        
        self.disable_entropy = disable_entropy

        self.experience_rate = experience_rate

        self.entropy_rate= entropy_rate

       
        self.algo_name = algo_name
        self.env_info = env_info
        self.replay_buffer = replay_buffer
        self.collector = collector 
        self.logger = logger       
        self.device = device
        self.discount = discount
        self.num_epochs = num_epochs
        self.epoch_frames = epoch_frames
        self.eval_epoch_interval = eval_epoch_interval

        self.batch_size = batch_size
        self.opt_times = opt_times

        self.total_training_steps= self.opt_times* self.num_epochs

        self.min_pool = min_pool
        self.training_update_num = 0

        self.train_rewards_deque = deque(maxlen=32)
        self.train_success_deque = deque(maxlen=32)

        self.save_interval = save_interval
        self.save_dir = save_dir
        if not os.path.exists(self.save_dir):
            os.mkdir(self.save_dir)

        self.pretrain_epochs = pretrain_epochs
        
        self.target_hard_update_period = target_hard_update_period
        self.use_soft_update = use_soft_update
        self.tau = tau

        self.pf = pf
        self.qf1 = qf1
        self.qf2 = qf2
        self.target_qf1 = qf1.copy()
        self.target_qf2 = qf2.copy()

        self.to(self.device)

        self.optimizer_class = optimizer_class
        self.qf1_optimizer = optimizer_class(
            atu.get_optimize_params(self.qf1),
            lr=qlr,
        )
        self.qf2_optimizer = optimizer_class(
            atu.get_optimize_params(self.qf2),
            lr=qlr,
        )
        self.pf_optimizer = optimizer_class(
            atu.get_optimize_params(self.pf),
            lr=plr,
        )
        self.qlr=qlr
        self.plr=plr

        self.optimizers = [self.pf_optimizer, self.qf1_optimizer, self.qf2_optimizer]
        self.nets = [self.pf, self.qf1, self.qf2]


        self.policy_std_reg_weight = policy_std_reg_weight
        self.policy_mean_reg_weight = policy_mean_reg_weight

        self.task_nums = env_info['task_nums']

        self.reparameterization = reparameterization
        self.automatic_entropy_tuning = automatic_entropy_tuning
        self.max_log_alpha = max_log_alpha
        self.min_log_alpha = min_log_alpha
        if self.automatic_entropy_tuning:
            if target_entropy:
                self.target_entropy = target_entropy
            else:
                self.target_entropy = -self.entropy_rate*np.prod(self.env_info['action_shape']).item()  # from rlkit
            
            print(self.target_entropy)
            self.log_alpha = torch.zeros(self.task_nums).to(self.device)
            self.log_alpha.requires_grad_()
            self.alpha_optimizer = self.optimizer_class(
                [self.log_alpha],
                lr=alphalr,
            )
            self.alphalr=alphalr
            self.optimizers.append(self.alpha_optimizer)
            self.nets.append([self.log_alpha])
        
        self.sample_key = [
            "obs", "next_obs", "acts", "rewards", "terminals", "task_idxs",
        ]

        self.temp_reweight = temp_reweight
        self.grad_clip = grad_clip

        self.log_every = 200

        self.csv_dir = Path(self.save_dir) / "csv_logs"
        self.csv_dir_group = Path(self.save_dir) / "csv_logs_group"
        self.csv_dir_group.mkdir(parents=True, exist_ok=True)

        (self.csv_dir / "vectors").mkdir(parents=True, exist_ok=True)

        self.qmin_csv = self.csv_dir / "qmin.csv"

        if not self.qmin_csv.exists():
            with open(self.qmin_csv, "w", newline="") as f:
                csv.writer(f).writerow(["step","qmin_mean","qmin_max"])

        self.group_heads_ready = False
        self.group_build_after = 0
        self.group_k           = self._group_k_cfg
        if self.group_assignment_cfg is not None:
            ga = self.group_assignment_cfg
            assert len(ga) == self.task_nums, \
                f"group_assignment length={len(ga)} mismatches task_nums={self.task_nums}"
            self.group_k = max(int(max(ga)) + 1, self.group_k)

        # ---- APSS paper mode (Algorithm 2) ----
        self.apss_mode = bool(apss_mode)
        self.apss_delta = float(apss_delta)
        self.apss_hgrp_steps = int(apss_hgrp_steps)
        self.apss_update_budget_share = float(apss_update_budget_share)
        self.apss_head_hidden = tuple(apss_head_hidden)
        self._last_regroup_frames = 0

        if self.apss_mode:
            self.is_group_policy = True
            self.group_k = 1
            self.group_reward_scales_cfg = None
            self.group_recluster_times = 0
            # Paper §"Replay-Preserving Modular Reconfiguration":
            # "reinitializes their parameters" — force module reset on regroup
            self.group_reset_on_recluster = True
            print(f"[APSS paper] mode on: initial K={self.group_k}, "
                  f"delta={self.apss_delta}, hgrp={self.apss_hgrp_steps}")

        self.qmin_by_group_csv = self.csv_dir / "qmin_by_group.csv"
        self.q1_by_group_csv   = self.csv_dir / "q1_by_group.csv"
        self.q2_by_group_csv   = self.csv_dir / "q2_by_group.csv"

        self.qmin_by_group_csv_g = self.csv_dir_group / "qmin_by_group.csv"
        self.q1_by_group_csv_g   = self.csv_dir_group / "q1_by_group.csv"
        self.q2_by_group_csv_g   = self.csv_dir_group / "q2_by_group.csv"

        self.group_update_num =0

        self.group_phase_active = False

        self.p_base_vec = None

        self.group_recluster_times = group_recluster_times
        self.group_recluster_done  = 0
        self.group_recluster_interval = (
            self.total_training_steps // (self.group_recluster_times + 1)
            if self.group_recluster_times > 0 else None
        )

    def set_p_base_vec(self, p_base_vec):
        if p_base_vec is None:
            self.p_base_vec = None
            return
        p_base_vec = np.asarray(p_base_vec, dtype=np.float32)
        assert p_base_vec.shape[0] == self.task_nums, \
            f"p_base_vec shape mismatch: expect ({self.task_nums},), got {p_base_vec.shape}"
        self.p_base_vec = np.clip(p_base_vec, 0.0, 1.0)

    def _bump_step(self, which: str):
        if which == "main":
            self.training_update_num += 1
            return self.training_update_num
        elif which == "group":
            self.group_update_num += 1
            return self.group_update_num
        else:
            raise ValueError("which must be 'main' or 'group'")
        
    def _alpha_term(self):
        if self.disable_entropy:
            return torch.tensor(0.0, device=self.device).view(1,1,1)
        if self.automatic_entropy_tuning:
            return self.log_alpha.detach().exp().unsqueeze(0).unsqueeze(-1)
        return torch.tensor(1.0, device=self.device).view(1,1,1)

    def _group_prefix(self, net):
        """Return possible group_heads prefix (on net or net.routing_net) for compatibility."""
        if hasattr(net, "group_heads"):
            return "group_heads."
        if hasattr(net, "routing_net") and hasattr(net.routing_net, "group_heads"):
            return "routing_net.group_heads."
        return None

    def _want_key(self, name: str, *, which: str, dom: dict):
        if which == 'all':
            return self._name_has_any_prefix(name, dom['all'])
        if which == 'group':
            return self._name_has_any_prefix(name, dom['group'])
        if which == 'main':
            if dom['gp'] and name.startswith(dom['gp']):
                return False
            return self._name_has_any_prefix(name, dom['main'])
        raise ValueError("which must be 'main' | 'group' | 'all'")

    def _hard_copy_subset(self, src, tgt, *, which: str):
        src_sd = src.state_dict()
        tgt_sd = tgt.state_dict()
        dom = self._domain_prefixes(src)

        filtered = {
            k: v for k, v in src_sd.items()
            if (k in tgt_sd) and (v.shape == tgt_sd[k].shape) and self._want_key(k, which=which, dom=dom)
        }
        _missing, _unexpected = tgt.load_state_dict(filtered, strict=False)
    def _hard_update_target_networks(self):
        """
        Hard-copy update target networks: copy current Q-network parameters to target networks.
        """
        self.target_qf1.load_state_dict(self.qf1.state_dict())
        self.target_qf2.load_state_dict(self.qf2.state_dict())

    def _clear_optimizer_state_for_params(self, optimizer, param_ids: set):
        stale = [p for p in optimizer.state if id(p) in param_ids]
        for p in stale:
            optimizer.state.pop(p, None)

    def _reset_group_optimizer_state(self):
        """Clear optimizer momentum for group heads and log_alpha_group after reclustering."""
        group_param_ids = set()
        for net in [self.pf, self.qf1, self.qf2]:
            gh = getattr(net, "group_heads", None)
            if gh is None and hasattr(net, "routing_net"):
                gh = getattr(net.routing_net, "group_heads", None)
            if gh is not None:
                group_param_ids.update(
                    id(p) for p in gh.parameters() if p.requires_grad
                )

        for opt in [self.pf_optimizer, self.qf1_optimizer, self.qf2_optimizer]:
            self._clear_optimizer_state_for_params(opt, group_param_ids)

        if self.log_alpha_group is not None and hasattr(self, "alpha_optimizer"):
            self._clear_optimizer_state_for_params(
                self.alpha_optimizer, {id(self.log_alpha_group)}
            )

    def _reset_log_alpha_group(self):
        if self.log_alpha_group is None:
            return
        with torch.no_grad():
            self.log_alpha_group.zero_()

    def _domain_prefixes(self, net):
        main_prefixes = ['encoder.', 'routing_net.', 'last.']
        group_prefixes = []
        gp = self._group_prefix(net)
        if gp:
            group_prefixes.append(gp)

        indep = getattr(net, 'use_independent_group_encoder', False)
        per_group = getattr(net, 'per_group_encoder', False)

        if not indep:
            group_prefixes.append('encoder.')
        else:
            if hasattr(net, 'group_encoder') and not per_group:
                group_prefixes.append('group_encoder.')
            if per_group and hasattr(net, 'group_encoders'):
                group_prefixes.append('group_encoders.')

        return {
            'main': main_prefixes,
            'group': group_prefixes,
            'all': list(set(main_prefixes + group_prefixes)),
            'gp': gp,
        }


    def _name_has_any_prefix(self, name: str, prefixes: list[str]) -> bool:
        return any(name.startswith(pfx) for pfx in prefixes)
    
    @torch.no_grad()
    def _soft_update_subset(self, src, tgt, tau: float, *, which: str):
        dom = self._domain_prefixes(src)
        src_params = dict(src.named_parameters())
        for name, p_t in tgt.named_parameters():
            if name in src_params and self._want_key(name, which=which, dom=dom):
                p_t.data.lerp_(src_params[name].data, tau)
        src_bufs = dict(src.named_buffers())
        for name, b_t in tgt.named_buffers():
            if name in src_bufs and self._want_key(name, which=which, dom=dom):
                b_t.data.copy_(src_bufs[name].data)

    def _maybe_log(self, step:int)->bool:
        return (step % self.log_every) == 0

    def _stats1d(self, x):
        """Input can be None/scalar/1D tensor/list/ndarray; returns (sum, mean, max)."""
        if x is None:
            return 0.0, 0.0, 0.0
        if torch.is_tensor(x):
            if x.numel() == 0: return 0.0, 0.0, 0.0
            x = x.detach().float().view(-1)
            return float(x.sum().item()), float(x.mean().item()), float(x.max().item())
        arr = np.asarray(x, dtype=np.float32).ravel()
        if arr.size == 0: return 0.0, 0.0, 0.0
        return float(arr.sum()), float(arr.mean()), float(arr.max())

    def _save_vec(self, v, name: str, step: int):
        """Append 1D vector v as a row to csv_logs/vectors/{name}.csv."""
        if v is None: 
            return
        import numpy as np, torch
        if torch.is_tensor(v):
            v = v.detach().flatten().cpu().numpy().astype(np.float32)
        else:
            v = np.asarray(v, dtype=np.float32).ravel()
        path = self.csv_dir / "vectors" / f"{name}.csv"
        new = not path.exists()
        if new:
            with open(path, "w", newline="") as f:
                w = csv.writer(f)
                header = ["step"] + [f"{name}[{i}]" for i in range(len(v))]
                w.writerow(header)
        with open(path, "a", newline="") as f:
            w = csv.writer(f)
            w.writerow([int(step)] + [float(x) for x in v.tolist()])


    def _log_qmin_to_csv(self, step, q1_pred, q2_pred):
        """Log per-task mean and vector of min(q1,q2) for the current batch."""
        if not self._maybe_log(step): return
       
        qmin = torch.min(q1_pred.detach(), q2_pred.detach())  # (B,T,1) or (B,T)
        qmin = qmin.mean(0).view(-1)                          # -> (T,)
        _, qmin_mean, qmin_max = self._stats1d(qmin)
        with open(self.qmin_csv, "a", newline="") as f:
            csv.writer(f).writerow([int(step), qmin_mean, qmin_max])
        self._save_vec(qmin, "qmin_taskmean", step)








    def _add_params_to_optimizer(self, optimizer, params,
                                 base_group_id=0):
        """
        Append params list as a new param_group to an existing optimizer.
        base_group_id is used to copy lr / weight_decay and other hyperparameters.
        """
        base = optimizer.param_groups[base_group_id]
        copied_hps = {k: v for k, v in base.items()
                      if k not in ("params",)}
        new_group = {"params": params, **copied_hps}
        optimizer.add_param_group(new_group)

   
    





    def _reset_group_policy_nets_after_recluster(self):
        """
        After task regrouping, optionally reset policy/value network parameters and hard-sync target Q.
        Assumes:
        - self.pf, self.qf1, self.qf2 are RoutingNet (or at least have reset_parameters)
        - self.target_qf1, self.target_qf2 are the corresponding target networks
        """
        if not self.group_reset_on_recluster:
            return

        nets = [self.pf, self.qf1, self.qf2]
        for net in nets:
            if hasattr(net, "reset_parameters"):
                net.reset_parameters(
                    is_encoder=False,
                    is_group=True,
                    is_expert=False,
                    is_router=False,
                )

        if hasattr(self, "target_qf1") and self.target_qf1 is not None:
            self.target_qf1.load_state_dict(self.qf1.state_dict())
        if hasattr(self, "target_qf2") and self.target_qf2 is not None:
            self.target_qf2.load_state_dict(self.qf2.state_dict())

        self._reset_log_alpha_group()
        self._reset_group_optimizer_state()

    def _apply_new_task_to_group(self, task_to_group: torch.Tensor):
        """
        Write the new task_to_group to all networks with group_heads,
        and update group_reward_scale_per_task based on the new grouping.
        """
        t2g = task_to_group.to(self.device).long()
        nets = [self.pf, self.qf1, self.qf2, self.target_qf1, self.target_qf2]

        for net in nets:
            gh = getattr(net, "group_heads", None)
            if gh is None and hasattr(net, "routing_net"):
                gh = getattr(net.routing_net, "group_heads", None)
            if gh is None:
                continue

            with torch.no_grad():
                gh.task_to_group.data.copy_(t2g.to(gh.task_to_group.device))

        if self.group_reward_scales_cfg is not None:
            K = int(t2g.max().item()) + 1
            assert K == len(self.group_reward_scales_cfg), \
                f"group_reward_scales_cfg length={len(self.group_reward_scales_cfg)} mismatches current K={K}"

            scales = torch.tensor(
                self.group_reward_scales_cfg,
                dtype=torch.float32,
                device=self.device,
            )
            self.group_reward_scale_per_task = scales[t2g]   # [T]

        self._reset_group_policy_nets_after_recluster()
        self._broadcast_models_to_collector(include_values=True)

    def _maybe_recluster_groups(self):
        """
        Recompute task grouping on schedule during training:
        - Only effective after group_heads have been built
        - Does not change network structure; only updates task_to_group + reward_scale
        """
        if (not self.is_group_policy) or (not self.group_heads_ready):
            return
        if self.group_recluster_times <= 0 or self.group_recluster_interval is None:
            return

        cur_step = int(self.training_update_num)

        next_id      = self.group_recluster_done + 1
        trigger_step = int(self.group_build_after + next_id * self.group_recluster_interval)

        if next_id > self.group_recluster_times:
            return
        if cur_step < trigger_step:
            return

        t2g = self._compute_task_groups()  # [T]
        self._apply_new_task_to_group(t2g)
        self.group_recluster_done = next_id

    def _broadcast_models_to_collector(self, include_values: bool = False):
        """
        Broadcast (possibly restructured) model objects to the collector process.
        By default only broadcasts the policy network pf; if include_values=True, also qf1/qf2.
        """
        if not getattr(self, "collector", None):
            return

        models = {"pf": self.pf}
        if include_values:
            models.update({"qf1": self.qf1, "qf2": self.qf2})

        shared = getattr(self.collector, "shared_funcs", {})
        for name, model in models.items():
            try:
                shared[name] = copy.deepcopy(model).cpu()
            except Exception as e:
                print(f"[broadcast] failed to set {name} (non-blocking): {e}")

        if hasattr(self.collector, "shared_step"):
            with self.collector.shared_step.get_lock():
                self.collector.shared_step.value = self.training_update_num


   




    def _task_groups_by_reward_scale(self, k: int) -> torch.Tensor:
        """
        Return task_to_group: LongTensor[T], grouping T tasks by reward magnitude into k groups (0..k-1).

        Prefers recent group policy eval returns; falls back to base eval, then replay variance.
        """
        T = self.task_nums
        device = self.device

        if T <= 1 or k <= 1:
            return torch.zeros(T, dtype=torch.long, device=device)

        scale = None
        collector = getattr(self, "collector", None)
        if collector is not None and hasattr(collector, "shared_eval_hist_map"):
            eval_map = collector.shared_eval_hist_map
            for mode in ("group", "base"):
                if mode in eval_map and len(eval_map[mode]) > 0:
                    avg = get_recent_avg_reward(eval_map, mode, T)
                    if np.isfinite(avg).any():
                        scale = avg.astype(np.float32)
                        break

        if scale is None:
            N = 8
            vals = []
            for _ in range(N):
                b = self.replay_buffer.random_batch(
                    self.batch_size,
                    ["rewards", "task_idxs"],
                    reshape=False,
                )
                r = np.asarray(b["rewards"]).reshape(-1)
                t = np.asarray(b["task_idxs"]).reshape(-1)
                v = np.zeros(T, dtype=np.float32)
                for ti in range(T):
                    m = (t == ti)
                    v[ti] = (np.std(r[m]) if m.any() else 0.0)
                vals.append(v)

            scale = np.stack(vals, 0).mean(0)

        if not np.isfinite(scale).all():
            scale = np.nan_to_num(scale, nan=0.0, posinf=0.0, neginf=0.0)

        scale = np.log(np.maximum(scale, 0.0) + 1e-6)

        k = min(k, T)
        qs = np.quantile(scale, np.linspace(0.0, 1.0, k + 1))

        for i in range(1, len(qs)):
            if qs[i] <= qs[i - 1]:
                qs[i] = qs[i - 1] + 1e-6

        task_to_group = np.digitize(scale, qs[1:-1], right=False)  # (T,)

        return torch.as_tensor(task_to_group, dtype=torch.long, device=device)

    def _compute_task_groups(self) -> torch.Tensor:
        """Select grouping source: static manual > paper clustering > reward-scale fallback."""
        if self.group_assignment_cfg is not None:
            return torch.as_tensor(
                self.group_assignment_cfg, dtype=torch.long, device=self.device
            )
        if self.apss_mode:
            return self._task_groups_by_success()
        return self._task_groups_by_reward_scale(self.group_k)

    # ===================== APSS paper grouping =====================
    def _task_groups_by_success(self) -> torch.Tensor:
        """
        APSS paper (Eq. 4-6, Algorithm 2 Lines 48-57):
        Agglomerative clustering on auxiliary success rates S_{a,i}.
        Returns task_to_group: LongTensor[T], group ids in [0, K-1].
        """
        T = self.task_nums
        device = self.device

        # Read S_a from collector's shared memory
        sa = None
        collector = getattr(self, "collector", None)
        if collector is not None and hasattr(collector, "get_aux_success_vec"):
            sa = collector.get_aux_success_vec()

        if sa is None or len(sa) < T:
            # No data yet — all tasks in group 0
            return torch.zeros(T, dtype=torch.long, device=device)

        task_to_group, K = complete_linkage_grouping(
            sa[:T], delta=self.apss_delta,
        )
        return torch.as_tensor(task_to_group, dtype=torch.long, device=device)

    def _maybe_regroup(self):
        """
        APSS paper (Algorithm 2, Lines 47-62): modular reconfiguration.
        Triggered every apss_hgrp_steps environment frames.
        Postponed until warm-up is complete (Algorithm 2, Line 21).
        """
        if not self.apss_mode or not self.group_heads_ready:
            return
        if self.apss_hgrp_steps <= 0:
            return

        # Paper: "postpones the first auxiliary-policy reconfiguration" during warm-up
        collector = getattr(self, "collector", None)
        if collector is not None and hasattr(collector, "is_warmup_done"):
            if not collector.is_warmup_done():
                return

        frames = getattr(self, "total_frames", 0)
        if frames - self._last_regroup_frames < self.apss_hgrp_steps:
            return

        t2g = self._task_groups_by_success()
        new_K = int(t2g.max().item()) + 1
        self.group_k = new_K
        self._build_group_heads_all(t2g, replace=True)
        self._last_regroup_frames = frames
        print(f"[APSS paper] regrouped at {frames} frames: K={new_K}, "
              f"t2g={t2g.cpu().tolist()}", flush=True)

    def _build_group_heads_all(self, task_to_group: torch.Tensor, *, replace=False):
        """Build the active module bank and register only its current parameters."""
        online = (self.pf, self.qf1, self.qf2)
        targets = (self.target_qf1, self.target_qf2)
        optimizers = (self.pf_optimizer, self.qf1_optimizer, self.qf2_optimizer)
        nets = online + targets
        if self.reset_before_build_group_heads and not replace:
            for net in nets:
                net.reset_parameters()

        for i, net in enumerate(nets):
            previous = getattr(net, "group_heads", None)
            if previous is None and hasattr(net, "routing_net"):
                previous = getattr(net.routing_net, "group_heads", None)
            if previous is not None and not replace:
                continue

            options = {"head_hidden": self.apss_head_hidden} if self.apss_mode else {}
            net.build_group_heads(
                k_groups=self.group_k,
                include_base_head_on_h=False,
                **options,
            )
            bank = getattr(net, "group_heads", None)
            if bank is None:
                bank = net.routing_net.group_heads
            bank.set_task_to_group(task_to_group.to(bank.task_to_group.device))

            if i < len(online):
                optimizer = optimizers[i]
                if previous is not None:
                    stale = {id(p) for p in previous.parameters()}
                    self._clear_optimizer_state_for_params(optimizer, stale)
                    for group in optimizer.param_groups:
                        group["params"] = [p for p in group["params"] if id(p) not in stale]
                    optimizer.param_groups[:] = [g for g in optimizer.param_groups if g["params"]]
                new_params = [p for p in bank.parameters() if p.requires_grad]
                if new_params:
                    self._add_params_to_optimizer(optimizer, new_params)

        if replace:
            for critic, target in zip(online[1:], targets):
                target.group_heads.load_state_dict(critic.group_heads.state_dict())
        else:
            self._hard_update_target_networks()

        self._broadcast_models_to_collector(include_values=True)
        self.group_heads_ready = True
        self.group_phase_active = True
        if getattr(self, "collector", None) and hasattr(self.collector, "set_eval_modes"):
            self.collector.set_eval_modes(("base", "group"))

    def _ensure_group_header(self, path, K, name):
        if not path.exists():
            import csv
            with open(path, "w", newline="") as f:
                csv.writer(f).writerow(["step"] + [f"{name}_g{k}" for k in range(K)])

    def _init_log_alpha_group(self):
        if not self.automatic_entropy_tuning or self.log_alpha_group is not None:
            return

        self.log_alpha_group = torch.nn.Parameter(
            torch.zeros(self.task_nums, device=self.device)
        )

        if hasattr(self, "alpha_optimizer") and self.alpha_optimizer is not None:
            self.alpha_optimizer.add_param_group(
                {"params": [self.log_alpha_group]}
            )
            self.nets[-1] = [self.log_alpha, self.log_alpha_group]
        else:
            self.alpha_optimizer = self.optimizer_class(
                [self.log_alpha, self.log_alpha_group],
                lr=self.alphalr,
            )
            self.optimizers.append(self.alpha_optimizer)
            self.nets.append([self.log_alpha, self.log_alpha_group])

    def _maybe_build_group_heads(self, task_idxs):

        if not self.is_group_policy:
            return 
        if self.group_heads_ready :
            return
        if int(self.training_update_num) >= int(self.group_build_after):
            t2g = self._compute_task_groups()  # (T,)
            if self.apss_mode:
                self.group_k = int(t2g.max().item()) + 1
            self._build_group_heads_all(t2g)
            K = self.task_nums if self.apss_mode else int(self.pf.group_heads.k_groups)

            self._init_log_alpha_group()

            if self.group_reward_scales_cfg is not None:
                g_task = self.pf.group_heads.task_to_group.to(self.device)  # [T]
                K = int(g_task.max().item()) + 1

                scales = torch.tensor(
                    self.group_reward_scales_cfg,
                    dtype=torch.float32,
                    device=self.device,
                )
                assert scales.shape[0] == K, \
                    f"group_reward_scales_cfg length={scales.shape[0]} mismatches actual K={K}"

                self.group_reward_scale_per_task = scales[g_task]   # [T]
                assert self.group_reward_scale_per_task.shape[0] == self.task_nums

            self._ensure_group_header(self.qmin_by_group_csv, K, "qmin")
            self._ensure_group_header(self.q1_by_group_csv,   K, "q1")
            self._ensure_group_header(self.q2_by_group_csv,   K, "q2")
            self._ensure_group_header(self.qmin_by_group_csv_g, K, "qmin")
            self._ensure_group_header(self.q1_by_group_csv_g,   K, "q1")
            self._ensure_group_header(self.q2_by_group_csv_g,   K, "q2")
            
    
    
    
    
    def _log_Q_by_group(self, *, step, q1_pred, q2_pred, phase="main"):

        """
        q1_pred/q2_pred: (B,T,1) or (B,T)
        phase: "main" for update; "group" for update_group
        """
        if not (hasattr(self.pf, "group_heads") and hasattr(self.pf.group_heads, "task_to_group")):
            return

        g = self.pf.group_heads.task_to_group.to(q1_pred.device)  # (T,)
        K = int(g.max().item()) + 1
        def _to_T(x):
            x = x.detach()
            if x.dim() == 3:  # (B,T,1)
                x = x.mean(0).squeeze(-1)
            elif x.dim() == 2:  # (B,T)
                x = x.mean(0)
            return x  # (T,)

        q1T  = _to_T(q1_pred)
        q2T  = _to_T(q2_pred)
        qminT= _to_T(torch.min(q1_pred, q2_pred))

        def _group_means(vecT):
            out = []
            for k in range(self.task_nums if self.apss_mode else K):
                m = (g == k)
                out.append(float(vecT[m].mean().item()) if m.any() else float("nan"))
            return out

        row_qmin = [int(step)] + _group_means(qminT)
        row_q1   = [int(step)] + _group_means(q1T)
        row_q2   = [int(step)] + _group_means(q2T)

        if phase == "group":
            f_qmin, f_q1, f_q2 = self.qmin_by_group_csv_g, self.q1_by_group_csv_g, self.q2_by_group_csv_g
        else:
            f_qmin, f_q1, f_q2 = self.qmin_by_group_csv,   self.q1_by_group_csv,   self.q2_by_group_csv

        import csv
        with open(f_qmin, "a", newline="") as f: csv.writer(f).writerow(row_qmin)
        with open(f_q1,   "a", newline="") as f: csv.writer(f).writerow(row_q1)
        with open(f_q2,   "a", newline="") as f: csv.writer(f).writerow(row_q2)

    def update(self, batch):
        self._bump_step("main")
        obs = batch['obs']
        actions = batch['acts']
        next_obs = batch['next_obs']
        rewards = batch['rewards']
        terminals = batch['terminals']
        task_idxs = batch['task_idxs']

        rewards = torch.tensor(rewards).to(self.device)
        terminals = torch.tensor(terminals).to(self.device)
        obs = torch.tensor(obs).to(self.device)
        actions = torch.tensor(actions).to(self.device)
        next_obs = torch.tensor(next_obs).to(self.device)
        task_idxs = torch.tensor(task_idxs).to(self.device).squeeze(-1)

        self._maybe_build_group_heads(task_idxs)
        self._maybe_recluster_groups()

        self.pf.train()
        self.qf1.train()
        self.qf2.train()

        sample_info = self.pf.explore(
            obs, idx=task_idxs,
            return_log_probs=True,
            policy_mode="base",
        )

        mean = sample_info["mean"]
        log_std = sample_info["log_std"]
        new_actions = sample_info["action"]
        log_probs = sample_info["log_prob"]

        reweight_coeff = 1
        if (not self.disable_entropy) and self.automatic_entropy_tuning:
            batch_size = log_probs.shape[0]
            log_alphas = (self.log_alpha.unsqueeze(0)).expand(
                            (batch_size, self.task_nums))
            log_alphas = log_alphas.unsqueeze(-1)

            if self.min_log_alpha is not None:
                log_alphas = torch.clamp_min(log_alphas, self.min_log_alpha)

            alpha_loss = -(log_alphas *
                        (log_probs + self.target_entropy).detach()).mean(0).squeeze(-1)

            clip_log_alpha = self.log_alpha.detach()
            if self.min_log_alpha is not None:
                clip_log_alpha = torch.clamp_min(clip_log_alpha, self.min_log_alpha)

            alphas = (clip_log_alpha.exp()).unsqueeze(0)
            alphas = alphas.expand((batch_size, self.task_nums)).unsqueeze(-1)

            if self.temp_reweight:
                softmax_temp = F.softmax(-self.log_alpha.detach()).unsqueeze(0)
                reweight_coeff = softmax_temp.expand((batch_size,
                                                    self.task_nums))
                reweight_coeff = reweight_coeff.unsqueeze(-1) * self.task_nums
        else:
            alphas = self._alpha_term()
            alpha_loss = torch.tensor(0.0, device=self.device)

        copy_qf1 = copy.deepcopy(self.qf1)
        copy_qf2 = copy.deepcopy(self.qf2)

        q_new_actions = torch.min(
            copy_qf1([obs, new_actions], explore=False, idx=task_idxs, policy_mode="base"),
            copy_qf2([obs, new_actions], explore=False, idx=task_idxs, policy_mode="base"),
        )

        if not self.reparameterization:
            raise NotImplementedError
        assert log_probs.shape == q_new_actions.shape
        policy_loss = (reweight_coeff *
                    (alphas * log_probs - q_new_actions)).mean(0).squeeze(-1)

        std_reg_loss = self.policy_std_reg_weight * (log_std**2).mean(0).mean(-1)
        mean_reg_loss = self.policy_mean_reg_weight * (mean**2).mean(0).mean(-1)
        policy_loss += std_reg_loss + mean_reg_loss

        q1_pred = self.qf1([obs, actions], idx=task_idxs, policy_mode="base")
        q2_pred = self.qf2([obs, actions], idx=task_idxs, policy_mode="base")
        self._log_qmin_to_csv(self.training_update_num, q1_pred, q2_pred)

        with torch.no_grad():
            target_sample_info = self.pf.explore(
                next_obs, idx=task_idxs,
                return_log_probs=True,
                policy_mode="base",
            )
            target_actions = target_sample_info["action"]
            target_log_probs = target_sample_info["log_prob"]

            target_q1_pred = self.target_qf1(
                [next_obs, target_actions], explore=False, idx=task_idxs, policy_mode="base",
            )
            target_q2_pred = self.target_qf2(
                [next_obs, target_actions], explore=False, idx=task_idxs, policy_mode="base",
            )

            min_target_q = torch.min(target_q1_pred, target_q2_pred)
            target_v_values = min_target_q - alphas * target_log_probs
            q_target = rewards + (1. - terminals) * self.discount * target_v_values

        qf1_loss = (reweight_coeff *
                    ((q1_pred - q_target.detach()) ** 2)).mean(0).squeeze(-1)
        qf2_loss = (reweight_coeff *
                    ((q2_pred - q_target.detach()) ** 2)).mean(0).squeeze(-1)

        assert q1_pred.shape == q_target.shape
        assert q2_pred.shape == q_target.shape

        task_loss = alpha_loss + policy_loss + qf1_loss + qf2_loss
        all_loss = task_loss.mean()

        for optimizer in self.optimizers:
            optimizer.zero_grad()
        all_loss.backward()

        norm_infos = []
        for optimizer, net in zip(self.optimizers, self.nets):
            norm_info = torch.nn.utils.clip_grad_norm_(atu.get_optimize_params(net), 1)
            norm_infos.append(norm_info)
            optimizer.step()

        if self.max_log_alpha is not None:
            max_log_alpha_data = torch.min(self.log_alpha, torch.ones_like(self.log_alpha) * self.max_log_alpha)
            self.log_alpha.data.copy_(max_log_alpha_data.data)

        del copy_qf1
        del copy_qf2

        self._update_target_networks(step=self.training_update_num, which="main")

        policy_loss_per_task = policy_loss.detach().float().cpu().tolist()
        info = {}

        with torch.no_grad():
            alp = alphas
            if alp.dim() == 1:  # [T]
                alp = alp.view(1, -1, 1).expand_as(log_probs)
            elif alp.dim() == 2:
                alp = alp.unsqueeze(-1)

            alpha_logp = (alp * log_probs)
            per_task = alpha_logp.mean(dim=0).squeeze(-1)

            if per_task.ndim == 0:
                info["Training/alpha_logp_0"] = per_task.item()
            else:
                for i, v in enumerate(per_task):
                    info[f"Training/alpha_logp_{i}"] = float(v.item())
                info["Training/alpha_logp_mean"] = float(per_task.mean().item())
                

        info['Training/Reward_Mean'] = rewards.mean().item()
        self._log_Q_by_group(step=self.training_update_num,
                     q1_pred=q1_pred, q2_pred=q2_pred, phase="main")

        for i, v in enumerate(policy_loss_per_task):
            info[f'Training/policy_loss_{i}'] = float(v)

        if self.automatic_entropy_tuning:
            for i in range(self.task_nums):
                info["Training/alpha_{}".format(i)] = self.log_alpha[i].exp().item()
            info["Training/alpha_loss"] = alpha_loss.mean().item()
        info['Training/policy_loss'] = policy_loss.mean().item()
        info['Training/qf1_loss'] = qf1_loss.mean().item()
        info['Training/qf2_loss'] = qf2_loss.mean().item()
        info['Training/loss'] = all_loss.item()

        if self.grad_clip:
            info['Training/pf_norm'] = float(norm_infos[0])
            info['Training/qf1_norm'] = float(norm_infos[1])
            info['Training/qf2_norm'] = float(norm_infos[2])

        
        return info
    

    def update_group(self, batch):
        step_g = self._bump_step("group")
        obs        = torch.tensor(batch['obs']).to(self.device)
        actions    = torch.tensor(batch['acts']).to(self.device)
        next_obs   = torch.tensor(batch['next_obs']).to(self.device)
        rewards_raw = torch.tensor(batch['rewards']).to(self.device)
        terminals  = torch.tensor(batch['terminals']).to(self.device)
        task_idxs  = torch.tensor(batch['task_idxs']).to(self.device).squeeze(-1)

        T = self.task_nums

        if getattr(self, "group_reward_scale_per_task", None) is not None:
            scale_task = self.group_reward_scale_per_task.view(1, T, 1)
            rewards = rewards_raw * scale_task
        else:
            rewards = rewards_raw

        sample_info = self.pf.explore(
            obs, idx=task_idxs,
            return_log_probs=True,
            policy_mode="group",
        )
        new_actions = sample_info["action"]
        log_probs   = sample_info["log_prob"]
        mean        = sample_info["mean"]
        log_std     = sample_info["log_std"]

        q1_pred = self.qf1([obs, actions], explore=False, idx=task_idxs, policy_mode="group")
        q2_pred = self.qf2([obs, actions], explore=False, idx=task_idxs, policy_mode="group")

        copy_qf1 = copy.deepcopy(self.qf1)
        copy_qf2 = copy.deepcopy(self.qf2)

        q_new_actions = torch.min(
            copy_qf1([obs, new_actions], explore=False, idx=task_idxs, policy_mode="group"),
            copy_qf2([obs, new_actions], explore=False, idx=task_idxs, policy_mode="group"),
        )

        with torch.no_grad():
            target_sample = self.pf.explore(
                next_obs, idx=task_idxs, return_log_probs=True,
                policy_mode="group",
            )
            target_actions   = target_sample["action"]
            target_log_probs = target_sample["log_prob"]

            tq1 = self.target_qf1(
                [next_obs, target_actions], explore=False, idx=task_idxs, policy_mode="group",
            )
            tq2 = self.target_qf2(
                [next_obs, target_actions], explore=False, idx=task_idxs, policy_mode="group",
            )
            min_target_q = torch.min(tq1, tq2)

        if (not self.disable_entropy) and self.automatic_entropy_tuning:
            """
            Group Alpha Loss (per-task)
            """
            batch_size = log_probs.shape[0]
            T = self.task_nums

            log_alphas = self.log_alpha_group.unsqueeze(0).expand(batch_size, T)  # [B,T]
            log_alphas = log_alphas.unsqueeze(-1)                                 # [B,T,1]

            if self.min_log_alpha is not None:
                log_alphas = torch.clamp_min(log_alphas, self.min_log_alpha)

            target_ent = self.target_entropy
            if isinstance(target_ent, float):
                target_ent = torch.full((T,), target_ent, device=self.device)
            elif isinstance(target_ent, torch.Tensor) and target_ent.dim() == 0:
                target_ent = target_ent.expand(T)

            target_ent = target_ent.view(1, T, 1)

            alpha_loss = -(log_alphas * (log_probs + target_ent).detach()).mean(0).squeeze(-1)
            # alpha_loss: [T]

            clip_log_alpha = self.log_alpha_group.detach()
            if self.min_log_alpha is not None:
                clip_log_alpha = torch.clamp_min(clip_log_alpha, self.min_log_alpha)

            alphas = clip_log_alpha.exp().unsqueeze(0)                    # [1,T]
            alphas = alphas.expand(batch_size, T).unsqueeze(-1)           # [B,T,1]

            reweight_coeff = 1
            if self.temp_reweight:
                assert hasattr(self.pf, "group_heads") and hasattr(self.pf.group_heads, "task_to_group")
                g = self.pf.group_heads.task_to_group.to(self.device)
                T = self.task_nums
                w_task = torch.zeros(T, device=self.device, dtype=log_probs.dtype)

                K = int(g.max().item()) + 1
                la = self.log_alpha_group.detach()  # [T]

                for k in range(K):
                    m = (g == k)
                    if m.any():
                        w_k = torch.softmax(-la[m], dim=0)   # [T_k]
                        w_task[m] = w_k * m.sum()

                reweight_coeff = w_task.view(1, T, 1).expand(batch_size, T, 1)  # [B,T,1]
        else:
            alphas = self._alpha_term()
            reweight_coeff = 1
            alpha_loss = torch.zeros(self.task_nums, device=self.device)
        

        assert log_probs.shape == q_new_actions.shape
        policy_loss = (reweight_coeff * (alphas * log_probs - q_new_actions)).mean(0).squeeze(-1)

        std_reg_loss  = self.policy_std_reg_weight  * (log_std ** 2).mean(0).mean(-1)
        mean_reg_loss = self.policy_mean_reg_weight * (mean ** 2).mean(0).mean(-1)
        policy_loss   = policy_loss + std_reg_loss + mean_reg_loss

       

        target_v_values = min_target_q - alphas * target_log_probs
        q_target = rewards + (1. - terminals) * self.discount * target_v_values

        qf1_loss = (reweight_coeff * ((q1_pred - q_target.detach()) ** 2)).mean(0).squeeze(-1)
        qf2_loss = (reweight_coeff * ((q2_pred - q_target.detach()) ** 2)).mean(0).squeeze(-1)

    

        task_loss =  policy_loss + qf1_loss + qf2_loss+ alpha_loss
        all_loss = task_loss.mean()

        for opt in self.optimizers:
            opt.zero_grad()
        all_loss.backward()

        norm_infos = []
        for optimizer, net in zip(self.optimizers, self.nets):
            norm_info = torch.nn.utils.clip_grad_norm_(atu.get_optimize_params(net), 1)
            norm_infos.append(norm_info)
            optimizer.step()

        if self.max_log_alpha is not None and hasattr(self, "log_alpha_group"):
            max_la = torch.min(
                self.log_alpha_group,
                torch.ones_like(self.log_alpha_group) * self.max_log_alpha
            )
            self.log_alpha_group.data.copy_(max_la.data)


        self._update_target_networks(step=self.group_update_num, which="group")

        self._log_Q_by_group(step=self.group_update_num,
                     q1_pred=q1_pred, q2_pred=q2_pred, phase="group")


        policy_loss_per_task_g = policy_loss.detach().float().cpu().tolist()

        # ============== info ============
        info = {}
        info["Group/step"] = int(step_g)

        with torch.no_grad():
            alp = alphas
            if alp.dim() == 1:  # [T]
                alp = alp.view(1, -1, 1).expand_as(log_probs)
            elif alp.dim() == 2:
                alp = alp.unsqueeze(-1)

            alpha_logp = (alp * log_probs)
            per_task = alpha_logp.mean(dim=0).squeeze(-1)

            if per_task.ndim == 0:
                info["Group/alpha_logp_0"] = per_task.item()
            else:
                for i, v in enumerate(per_task):
                    info[f"Group/alpha_logp_{i}"] = float(v.item())
                info["Group/alpha_logp_mean"] = float(per_task.mean().item())

        for i, v in enumerate(policy_loss_per_task_g):
            info[f'Group/policy_loss_{i}'] = float(v)

        if hasattr(self.pf, "group_heads") and hasattr(self.pf.group_heads, "task_to_group"):
            g_task = self.pf.group_heads.task_to_group.to(self.device)         # (T,)
            K = int(g_task.max().item()) + 1
        else:
            info['Group/Reward_Mean'] = rewards.mean().item()
            if self.automatic_entropy_tuning:
                info['Group/overall/alpha_mean'] = self.log_alpha_group.exp().mean().item()
            info['Group/policy_loss'] = policy_loss.mean().item()
            info['Group/qf1_loss']    = qf1_loss.mean().item()
            info['Group/qf2_loss']    = qf2_loss.mean().item()
            info['Group/loss']        = (policy_loss + qf1_loss + qf2_loss).mean().item()

            if self.grad_clip:
                info['Group/pf_norm']  = float(norm_infos[0])
                info['Group/qf1_norm'] = float(norm_infos[1])
                info['Group/qf2_norm'] = float(norm_infos[2])
            return info

        g_sample = g_task[task_idxs.long()]   # (B,)

        def _mtask(k): return (g_task == k)
        def _msample(k): return (g_sample == k)

        for k in range(K):
            m_task   = _mtask(k)
            m_sample = _msample(k)

            if m_sample.any():
                info[f'Group/g{k}/Reward_Mean'] = rewards[m_sample].mean().item()
            else:
                info[f'Group/g{k}/Reward_Mean'] = float("nan")

            if self.automatic_entropy_tuning:
                for i in range(self.task_nums):
                    info[f"Group/alpha_{i}"] = self.log_alpha_group[i].exp().item()

            if m_task.any():
                info[f'Group/g{k}/policy_loss'] = policy_loss[m_task].mean().item()
                info[f'Group/g{k}/qf1_loss']    = qf1_loss[m_task].mean().item()
                info[f'Group/g{k}/qf2_loss']    = qf2_loss[m_task].mean().item()
                info[f'Group/g{k}/loss']        = (policy_loss[m_task]
                                                + qf1_loss[m_task] + qf2_loss[m_task]).mean().item()
            else:
                info[f'Group/g{k}/policy_loss'] = float("nan")
                info[f'Group/g{k}/qf1_loss']    = float("nan")
                info[f'Group/g{k}/qf2_loss']    = float("nan")
                info[f'Group/g{k}/loss']        = float("nan")

        info['Group/overall/Reward_Mean'] = rewards.mean().item()
        info['Group/overall/policy_loss'] = policy_loss.mean().item()
        info['Group/overall/qf1_loss']    = qf1_loss.mean().item()
        info['Group/overall/qf2_loss']    = qf2_loss.mean().item()
        info['Group/overall/loss']        = ( policy_loss + qf1_loss + qf2_loss).mean().item()

        if self.grad_clip:
            info['Group/pf_norm']  = float(norm_infos[0])
            info['Group/qf1_norm'] = float(norm_infos[1])
            info['Group/qf2_norm'] = float(norm_infos[2])

        return info

    def update_per_epoch(self):
        total_samples = (
            self.replay_buffer.num_steps_can_sample() * self.task_nums
        )
        if total_samples <= max(self.min_pool, self.batch_size):
            return

        # Algorithm 2, Lines 34-44: half budget when both policies active
        if self.apss_mode and self.group_phase_active:
            n_updates = max(1, int(self.opt_times * self.apss_update_budget_share))
        else:
            n_updates = int(self.opt_times * self.experience_rate)
            if self.group_phase_active:
                n_updates = int(n_updates * self.group_update_rate)

        for _ in range(n_updates):
            if self.group_phase_active:
                if self.p_base_vec is None:
                    base_ratio_vec = np.full(self.task_nums, 0.5, dtype=np.float32)
                else:
                    base_ratio_vec = self.p_base_vec
            else:
                base_ratio_vec = np.ones(self.task_nums, dtype=np.float32)

            batch = self.replay_buffer.random_batch(
                self.batch_size,
                self.sample_key,
                reshape=False,
                base_ratio_vec=base_ratio_vec,
                strict_source_mix=self.apss_mode,
            )
            if batch is None:
                break
            infos = self.update(batch)
            self.logger.add_update_info(infos)
            if self.group_phase_active:
                infos = self.update_group(batch)
                self.logger.add_update_info(infos)

    
    
    def pretrain(self):

        total_frames = 0
        
        for pretrain_epoch in range(self.pretrain_epochs):

            start = time.time()
            
            training_epoch_info =  self.collector.train_one_epoch()
            self.train_rewards_deque.append(training_epoch_info["train_rewards"])
            self.train_success_deque.append(training_epoch_info["train_success"])

            total_frames += self.env_info['task_nums'] * self.epoch_frames
            
            infos = {}
            
            infos["Train_Epoch_Reward"] = training_epoch_info["train_epoch_reward"]
            infos["Train_Rewards"] = np.mean(self.train_rewards_deque)
            infos["Train_Success"] = np.mean(self.train_success_deque)
            
            self.logger.add_epoch_info(pretrain_epoch, total_frames, time.time() - start, infos, csv_write=False)
        
        self.pretrain_frames = total_frames

        self.logger.log("Finished Pretrain")

    def snapshot(self, prefix, epoch):
        for name, network in self.snapshot_networks:
            model_file_name="model_{}_{}.pth".format(name, epoch)
            model_path=os.path.join(prefix, model_file_name)
            torch.save(network.state_dict(), model_path)

    def _ckpt_file(self):
        return os.path.join(self.ckpt_dir, "checkpoint.pt")

    def _ckpt_done_flag(self):
        return os.path.join(self.ckpt_dir, "DONE")

    def is_run_done(self):
        return bool(self.ckpt_dir) and os.path.exists(self._ckpt_done_flag())

    def save_checkpoint(self, next_epoch, save_buffer=True, final=False):
        """Atomically save full training state (model/optimizer/counters/RNG/grouping + replay buffer)."""
        if not self.ckpt_dir:
            return
        os.makedirs(self.ckpt_dir, exist_ok=True)

        gh = getattr(self.pf, "group_heads", None)
        if gh is None and hasattr(self.pf, "routing_net"):
            gh = getattr(self.pf.routing_net, "group_heads", None)

        state = {
            "next_epoch": int(next_epoch),
            "total_frames": int(getattr(self, "total_frames", 0)),
            "pretrain_frames": int(getattr(self, "pretrain_frames", 0)),
            "training_update_num": int(self.training_update_num),
            "group_update_num": int(getattr(self, "group_update_num", 0)),
            "group_recluster_done": int(self.group_recluster_done),
            "last_regroup_frames": self._last_regroup_frames,
            "apss_head_hidden": self.apss_head_hidden,
            "apss_collector": self.collector.apss_state_dict() if self.apss_mode else None,
            "group_heads_ready": bool(self.group_heads_ready),
            "group_phase_active": bool(self.group_phase_active),
            "group_k": int(self.group_k),
            "task_to_group": (gh.task_to_group.detach().cpu().tolist()
                              if (self.group_heads_ready and gh is not None) else None),
            "pf": self.pf.state_dict(),
            "qf1": self.qf1.state_dict(),
            "qf2": self.qf2.state_dict(),
            "target_qf1": self.target_qf1.state_dict(),
            "target_qf2": self.target_qf2.state_dict(),
            "pf_optimizer": self.pf_optimizer.state_dict(),
            "qf1_optimizer": self.qf1_optimizer.state_dict(),
            "qf2_optimizer": self.qf2_optimizer.state_dict(),
            "train_rewards_deque": list(self.train_rewards_deque),
            "train_success_deque": list(self.train_success_deque),
            "p_base_vec": (self.p_base_vec.tolist() if self.p_base_vec is not None else None),
            "torch_rng": torch.get_rng_state(),
            "numpy_rng": np.random.get_state(),
            "cuda_rng": (torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None),
        }
        if self.automatic_entropy_tuning:
            state["log_alpha"] = self.log_alpha.detach().cpu()
            state["alpha_optimizer"] = self.alpha_optimizer.state_dict()
            state["log_alpha_group"] = (self.log_alpha_group.detach().cpu()
                                        if self.log_alpha_group is not None else None)

        tmp = self._ckpt_file() + ".tmp"
        torch.save(state, tmp)
        os.replace(tmp, self._ckpt_file())

        if save_buffer:
            try:
                import shutil
                rep = os.path.join(self.ckpt_dir, "replay")
                rep_tmp = rep + ".tmp"
                if os.path.exists(rep_tmp):
                    shutil.rmtree(rep_tmp)
                self.replay_buffer.save_to_dir(rep_tmp, use_compression=False)
                if os.path.exists(rep):
                    shutil.rmtree(rep)
                os.replace(rep_tmp, rep)
            except Exception as e:
                print("[ckpt] replay save failed:", e)

        if final:
            with open(self._ckpt_done_flag(), "w") as f:
                f.write(str(int(next_epoch)))
        print(f"[ckpt] saved next_epoch={next_epoch} -> {self.ckpt_dir}", flush=True)

    def _restore_replay(self, dirpath):
        import json as _json
        meta_p = os.path.join(dirpath, "meta.json")
        data_p = os.path.join(dirpath, "data.npz")
        if not (os.path.exists(meta_p) and os.path.exists(data_p)):
            print("[ckpt] no replay snapshot, resuming with empty buffer")
            return
        with open(meta_p) as f:
            meta = _json.load(f)
        take = int(meta.get("size", 0))
        if take <= 0:
            return
        try:
            data = np.load(data_p)
        except Exception as e:
            print(f"[ckpt] replay snapshot corrupted, resuming with empty buffer (model restored): {e}")
            return
        buf = self.replay_buffer
        cap = int(buf._max_replay_buffer_size)
        take = min(take, cap)
        for k in meta.get("keys", []):
            if k in data and hasattr(buf, k):
                getattr(buf, k)[:take] = data[k][:take]
        buf._size[0] = take
        buf._top[0] = take % cap
        print(f"[ckpt] restored replay {take} steps/task")

    def load_checkpoint(self):
        """Restore from checkpoint and return resume start epoch; returns 0 if no checkpoint."""
        if not self.ckpt_dir or not os.path.exists(self._ckpt_file()):
            return 0
        ck = torch.load(self._ckpt_file(), map_location=self.device)

        if ck.get("group_heads_ready", False) and not self.group_heads_ready:
            self.group_k = int(ck.get("group_k", self.group_k))
            if self.apss_mode:
                self.apss_head_hidden = tuple(ck.get("apss_head_hidden", (256, 256)))
            t2g = torch.as_tensor(ck["task_to_group"], dtype=torch.long, device=self.device)
            self._build_group_heads_all(t2g)
            self._init_log_alpha_group()

        self.pf.load_state_dict(ck["pf"])
        self.qf1.load_state_dict(ck["qf1"])
        self.qf2.load_state_dict(ck["qf2"])
        self.target_qf1.load_state_dict(ck["target_qf1"])
        self.target_qf2.load_state_dict(ck["target_qf2"])
        self.pf_optimizer.load_state_dict(ck["pf_optimizer"])
        self.qf1_optimizer.load_state_dict(ck["qf1_optimizer"])
        self.qf2_optimizer.load_state_dict(ck["qf2_optimizer"])
        if self.automatic_entropy_tuning and "log_alpha" in ck:
            with torch.no_grad():
                self.log_alpha.copy_(ck["log_alpha"].to(self.device))
            try:
                self.alpha_optimizer.load_state_dict(ck["alpha_optimizer"])
            except Exception as e:
                print("[ckpt] alpha_optimizer restore skipped:", e)
            if ck.get("log_alpha_group") is not None and self.log_alpha_group is not None:
                with torch.no_grad():
                    self.log_alpha_group.copy_(ck["log_alpha_group"].to(self.device))

        self.total_frames = int(ck.get("total_frames", 0))
        self._last_regroup_frames = int(ck.get("last_regroup_frames", 0))
        self.pretrain_frames = int(ck.get("pretrain_frames", 0))
        self.training_update_num = int(ck.get("training_update_num", 0))
        self.group_update_num = int(ck.get("group_update_num", 0))
        self.group_recluster_done = int(ck.get("group_recluster_done", 0))
        self.group_phase_active = bool(ck.get("group_phase_active", self.group_phase_active))
        self.train_rewards_deque = deque(ck.get("train_rewards_deque", []), maxlen=32)
        self.train_success_deque = deque(ck.get("train_success_deque", []), maxlen=32)
        if ck.get("p_base_vec") is not None:
            self.set_p_base_vec(np.asarray(ck["p_base_vec"], dtype=np.float32))

        # 4) RNG
        try:
            torch.set_rng_state(ck["torch_rng"].cpu() if hasattr(ck["torch_rng"], "cpu") else ck["torch_rng"])
            np.random.set_state(ck["numpy_rng"])
            if ck.get("cuda_rng") is not None and torch.cuda.is_available():
                torch.cuda.set_rng_state_all([s.cpu() for s in ck["cuda_rng"]])
        except Exception as e:
            print("[ckpt] RNG restore warning:", e)

        self._restore_replay(os.path.join(self.ckpt_dir, "replay"))
        self._broadcast_models_to_collector(include_values=True)

        self.start_epoch = int(ck.get("next_epoch", 0))
        print(f"[ckpt] resumed from next_epoch={self.start_epoch} "
              f"(total_frames={self.total_frames}, group_ready={self.group_heads_ready})", flush=True)
        if self.apss_mode:
            self.collector.restore_apss_state(self.start_epoch, ck.get("apss_collector"))
        return self.start_epoch

    def train(self):
        start_epoch = 0
        if self._resume_requested:
            start_epoch = self.load_checkpoint()

        if self.apss_mode and not self.group_heads_ready:
            self._maybe_build_group_heads(None)
        if start_epoch <= 0:
            self.pretrain()
            self.total_frames = 0
            if hasattr(self, "pretrain_frames"):
                self.total_frames = self.pretrain_frames
        else:
            self.logger.log(f"[ckpt] skipping pretrain, resuming from epoch {start_epoch}")

        for epoch in range(start_epoch, self.num_epochs):
 
            
            
            start_time = time.time()

            # Collect Data
            training_epoch_info =  self.collector.train_one_epoch()
            self.train_rewards_deque.append(training_epoch_info["train_rewards"])
            self.train_success_deque.append(training_epoch_info["train_success"])

            if self.group_phase_active:
                new_p_base = self.collector.get_p_base_vec()
                self.set_p_base_vec(new_p_base)

            explore_time = time.time() - start_time

            if self.apss_mode:
                self.total_frames += self.env_info['task_nums'] * self.epoch_frames

            # Training
            train_start_time = time.time()
            self.update_per_epoch()
            if self.apss_mode and epoch + 1 < self.num_epochs:
                self._maybe_regroup()
            train_time = time.time() - train_start_time

            if epoch % self.eval_epoch_interval == 0 or (self.apss_mode and epoch + 1 == self.num_epochs):
                # Send signal to eval
                with self.collector.shared_step.get_lock():
                    self.collector.shared_step.value = self.training_update_num 
                if hasattr(self.collector, "set_eval_progress"):
                    self.collector.set_eval_progress(epoch, self.total_frames)
                self.collector.eval_one_epoch()

            # Info for logging
            infos = {}
            infos["Train_Epoch_Reward"] = training_epoch_info["train_epoch_reward"]
            infos["Train_Rewards"] = np.mean(self.train_rewards_deque)
            infos["Train_Success"] = np.mean(self.train_success_deque)

            infos["Explore_Time"] = explore_time
            infos["Train___Time"] = train_time

            if not self.apss_mode:
                self.total_frames += self.env_info['task_nums'] * self.epoch_frames

            self.logger.add_epoch_info(epoch, self.total_frames,
                time.time() - start_time, infos)

            if epoch != 0 and epoch % self.save_interval == 0:
                self.snapshot(self.save_dir, epoch)

            if self.ckpt_interval > 0 and epoch > start_epoch and (epoch % self.ckpt_interval == 0):
                self.save_checkpoint(epoch + 1)

        if self.ckpt_dir:
            self.save_checkpoint(self.num_epochs, save_buffer=False, final=True)
        self.snapshot(self.save_dir, "finish")
        self.collector.terminate()
        self.logger.close()

    def _update_target_networks(self, *, step: int = None, which: str = "all"):
        """
        which: 'main' syncs shared trunk only; 'group' syncs group heads only; 'all' syncs everything
        """
        pairs = self.target_networks  # [(online, target), ...]
        if self.use_soft_update:
            for net, tgt in pairs:
                self._soft_update_subset(net, tgt, self.tau, which=which)
        else:
            cur_step = int(self.training_update_num if step is None else step)
            if cur_step % self.target_hard_update_period == 0:
                for net, tgt in pairs:
                    self._hard_copy_subset(net, tgt, which=which)
        
        
    @property
    def networks(self):
        nets = [
            self.pf,
            self.qf1,
            self.qf2,
            self.target_qf1,
            self.target_qf2
        ]

        return nets
    
    @property
    def snapshot_networks(self):
        nets = [
            ["pf", self.pf],
            ["qf1", self.qf1],
            ["qf2", self.qf2],
        ]

        return nets

    @property
    def target_networks(self):
        return [
            ( self.qf1, self.target_qf1 ),
            ( self.qf2, self.target_qf2 )
        ]

    def to(self, device):
        for net in self.networks:
            net.to(device)

