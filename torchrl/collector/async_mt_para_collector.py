import numpy as np
import torch
import torch.multiprocessing as mp
import gym
import time
import os
import copy
from collections import OrderedDict
from queue import Empty
from .env_info import EnvInfo
# APSS paper: source-specific FIFO windows and task-adaptive weighting
from torchrl.apss.success_windows import DEFAULT_SOURCE_BETA, SuccessWindows, compute_source_weights
from torchrl.utils import EvalLogger
from typing import Union
import csv
import ctypes
import traceback, sys
import csv, datetime, json
from pathlib import Path
from typing import Optional

class AsyncMultiTaskParallelCollector():

    def __init__(
            self,
            env_param,
            env_seed,
            task_names,
            pf,
            replay_buffer,
            device='cpu',
            epoch_frames=1000,
            max_episode_frames = 999,
            pre_train_epochs=0,
            train_epochs=1,
            eval_epoch_interval=32,
            eval_episodes=1,
            logger_args=None,
            save_dir=None ,
            eval_window_len = 5,
            replay_save_times=500,
            replay_save_every_epochs: Optional[int] = None,
            replay_last_k: Optional[int] = None,
            replay_save_basename: str = "replay",
            replay_chronological=True,
            replay_use_compression=True,     # np.savez_compressed
            offline_only: bool = False,
            eval_policy_modes=("base",),
            # APSS paper mode (Algorithm 2)
            apss_mode: bool = False,
            apss_window_size: int = 5,
            apss_warmup_trajs: Optional[int] = None,
            apss_beta: float = DEFAULT_SOURCE_BETA,
              ):

        # APSS paper: source-specific FIFO windows (main paper Method)
        self.apss_mode = bool(apss_mode)
        self.apss_window_size = int(apss_window_size)
        self.apss_warmup_trajs = None if apss_warmup_trajs is None else int(apss_warmup_trajs)
        self.apss_beta = float(apss_beta)

        self.offline_only = offline_only
        self.pf = pf
        self.replay_buffer = replay_buffer

        self.eval_policy_modes = tuple(eval_policy_modes) 

        self.env_info = EnvInfo(
            env_param=env_param,
            env_seed=env_seed,
            task_names=task_names,
            device=device,
            epoch_frames=epoch_frames,
            eval_epoch_interval=eval_epoch_interval,
            eval_episodes=eval_episodes,
            max_episode_frames=max_episode_frames,
        )

        self.manager      = mp.Manager()
        self.shared_eval_modes = self.manager.list(self.eval_policy_modes)
        self.shared_funcs = self.manager.dict()
    
        self.shared_funcs['pf'] = copy.deepcopy(self.pf).cpu()

        self.shared_eval_hist_map = self.manager.dict()
        for m in self.eval_policy_modes:
            self.shared_eval_hist_map[m] = self.manager.list()
        self.eval_window_len = eval_window_len
        
        self.shared_step = mp.Value(ctypes.c_longlong, 0)

        self.shared_eval_epoch  = mp.Value(ctypes.c_longlong, -1)
        self.shared_eval_frames = mp.Value(ctypes.c_longlong, -1)

        self.shared_p_base_vec = self.manager.list(
            [0.5 for _ in range(len(self.env_info.task_names))]
        )
        # APSS paper: auxiliary success rates S_{a,i} for trainer's grouping
        self.shared_aux_success_vec = self.manager.list(
            [0.0 for _ in range(len(self.env_info.task_names))]
        )
        # APSS paper: warm-up completion flag (Algorithm 2, Line 21)
        self.shared_warmup_done = mp.Value(ctypes.c_bool, False)

        self.pre_train_epochs = pre_train_epochs
        self.train_epochs = train_epochs
        self.logger_args = logger_args
        self.save_dir = save_dir
        self.eval_stop = mp.Event()
        self.train_request = mp.Event() if self.apss_mode else None
        self.eval_finished = mp.Event() if self.apss_mode else None
        self.shared_apss_state = self.manager.dict() if self.apss_mode else None

        self.replay_save_cfg = {
            "save_dir": self.save_dir,
            "save_times": replay_save_times,
            "save_every_epochs": replay_save_every_epochs,
            "last_k": replay_last_k,
            "base_name": replay_save_basename,
            "chronological": replay_chronological,
            "use_compression": replay_use_compression,
        }
        print("save_times", replay_save_times)
        self.start_worker()

    def set_eval_modes(self, modes=("base",)):
        modes = tuple(modes)
        self.eval_policy_modes = modes
        self.shared_eval_modes[:] = modes
        for m in modes:
            if m not in self.shared_eval_hist_map:
                self.shared_eval_hist_map[m] = self.manager.list()
    @classmethod
    def take_actions(
            cls, 
            funcs, 
            env_info, 
            ob_info,
            test: bool = False,
            replay_buffer=None,
            policy_mode: Union[str, np.ndarray] = "base",
        ):

        pf = funcs["pf"]
        ob = ob_info["ob"]
        task_idx = ob_info["task_idx"]

        pf.eval()

        ob_tensor = torch.tensor(ob, dtype=torch.float32).to(env_info.device)
        task_idx_tensor = torch.tensor(task_idx, dtype=torch.int32).to(env_info.device)

        n_envs = getattr(env_info.env, "num_envs", None) or getattr(env_info, "task_nums", 1)

        is_str_mode = isinstance(policy_mode, str)

        with torch.no_grad():
            if is_str_mode:
                if test:
                    out = pf.eval_act(ob_tensor, task_idx_tensor, policy_mode=policy_mode)
                else:
                    out = pf.explore(
                        ob_tensor, task_idx_tensor,
                        return_log_probs=False,
                        policy_mode=policy_mode
                    )


            else:
                pm = np.asarray(policy_mode, dtype=np.uint8)
                assert pm.shape[0] == n_envs, \
                    f"policy_mode_vec shape mismatch: expect ({n_envs},), got {pm.shape}"

                if test:
                    out = pf.eval_act(ob_tensor, task_idx_tensor, policy_mode="base")
                else:
                    out = pf.explore(
                        ob_tensor, task_idx_tensor,
                        return_log_probs=False,
                        policy_mode=pm,
                    )

        act = out["action"]
        act = act.detach().cpu().numpy()

        act = np.asarray(act, dtype=np.float32)
        if act.ndim == 1:
            act = act.reshape(1, -1)

        if act.shape[0] != n_envs:
            raise ValueError(f"Expected actions shape (n_envs, act_dim)=({n_envs}, ·), got {act.shape}")

        if type(act) is not int:
            if np.isnan(act).any():
                print("NaN detected. BOOM")
                exit()

        next_ob, reward, done, _, info = env_info.env.step(act)
        env_info.current_step += 1

        if (not test) and (replay_buffer is not None):
            sample_dict = {
                "obs": ob,
                "next_obs": next_ob,
                "acts": act,
                "task_idxs": task_idx.reshape(env_info.task_nums, 1),
                "rewards": reward.reshape(env_info.task_nums, 1),
                "terminals": done.reshape(env_info.task_nums, 1),
            }
            replay_buffer.add_sample(sample_dict, policy_mode=policy_mode)

        return next_ob, done, reward, info
    def get_p_base_vec(self):
        """
        Read current per-task p_base from shared shared_p_base_vec.
        Returns None if not yet written by the worker.
        """
        if not hasattr(self, "shared_p_base_vec") or self.shared_p_base_vec is None:
            return None

        vals = list(self.shared_p_base_vec)
        if len(vals) == 0:
            return None

        return np.asarray(vals, dtype=np.float32)

    def get_aux_success_vec(self):
        """
        APSS paper: read S_{a,i} from shared memory for trainer grouping.
        Returns [N] float32 array or None.
        """
        if not hasattr(self, "shared_aux_success_vec") or self.shared_aux_success_vec is None:
            return None
        vals = list(self.shared_aux_success_vec)
        if len(vals) == 0:
            return None
        return np.asarray(vals, dtype=np.float32)

    def is_warmup_done(self):
        """APSS paper: check if warm-up phase is complete (Algorithm 2, Line 21)."""
        if not hasattr(self, "shared_warmup_done"):
            return False
        return bool(self.shared_warmup_done.value)

    @staticmethod
    def train_worker_process(
            cls,
            shared_funcs, 
            env_info,
            replay_buffer, 
            shared_que,
            epochs,
            pre_epochs,
            replay_save_cfg,
            shared_eval_hist_map=None,
            shared_p_base_vec=None,
            # APSS paper mode (Algorithm 2)
            apss_mode=False,
            apss_window_size=5,
            apss_warmup_trajs=None,
            apss_beta=DEFAULT_SOURCE_BETA,
            shared_aux_success_vec=None,
            shared_warmup_done=None,
            train_request=None,
            stop_event=None,
            shared_apss_state=None,
            ):
        if apss_mode:
            np.random.seed(env_info.env_seed)
            torch.manual_seed(env_info.env_seed)
        epoch_count = 0
        replay_buffer.rebuild_from_tag()

        size = int(replay_buffer._size[0])
        top  = int(replay_buffer._top[0])
        cap  = int(replay_buffer._max_replay_buffer_size)
        tn   = int(replay_buffer.task_nums)
        can  = replay_buffer.num_steps_can_sample()

        print(f"[train_worker] rebuilt: size={size}, top={top}, "
            f"cap_per_task={cap}, task_nums={tn}, can_sample={can}, "
            f"~transitions={size*tn}", flush=True)

       
        for k in getattr(replay_buffer, "tags", {}):
            arr = getattr(replay_buffer, k)
            print(f"[train_worker] {k}: shape={arr.shape}, dtype={arr.dtype}", flush=True)

        local_funcs = {}
        for k in shared_funcs.keys():
            val = copy.deepcopy(shared_funcs[k])
            if hasattr(val, 'to'):
                val = val.to(env_info.device)
            local_funcs[k] = val
        
        

        env_info.make_env()
        obs, info = env_info.env.reset()
        c_ob = {
            "ob": obs,
            "task_idx": np.array(info['task_idxs']),
        }

        task_nums = env_info.env.task_nums

        # APSS paper: create source-specific FIFO windows (Algorithm 2, Lines 4-8)
        success_windows = None
        if apss_mode:
            success_windows = SuccessWindows(
                task_nums=task_nums,
                window_size=apss_window_size,
                sources=("g", "a"),
            )
            print(f"[train_worker] APSS paper: SuccessWindows(W={apss_window_size})", flush=True)

        train_rew = np.zeros(task_nums)
        success = np.zeros(task_nums)

        current_epoch, current_pre_epoch = 0, 0
        p_base_vec = np.full(task_nums, 0.5, dtype=np.float32)
        policy_mode_vec = np.zeros(task_nums, dtype=np.uint8)
        needs_source = np.ones(task_nums, dtype=bool)

        save_cfg = replay_save_cfg or {}
        save_dir = save_cfg.get("save_dir")
        milestones = set()
        if save_cfg.get("save_times"):
            xs = np.linspace(1, max(1, int(epochs)), int(save_cfg["save_times"]), dtype=int).tolist()
            milestones = set(xs)

        def maybe_save_replay(ep: int, force: bool = False, ep_label: Optional[str] = None):
            """Check whether to save replay buffer after epoch; force=True saves unconditionally."""
            if not save_dir:
                return
            cond = False
            if ep in milestones:
                cond = True
            se = save_cfg.get("save_every_epochs")
            if se and se > 0 and ep > 0 and (ep % se == 0):
                cond = True
            if force:
                cond = True
            if not cond:
                return

            replay_root = Path(save_dir) / "replay"
            replay_root.mkdir(parents=True, exist_ok=True)

            # stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
            # base = save_cfg.get("base_name", "replay")
            # tag  = ep_label if ep_label is not None else f"ep{ep:06d}"
            # subdir = replay_root / f"{base}_{tag}_{stamp}"
            subdir = replay_root
            subdir.mkdir(parents=True, exist_ok=True)

            try:
                # path = replay_buffer.save_to_dir(
                #     str(subdir),
                #     last_k=save_cfg.get("last_k"),
                #     chronological=save_cfg.get("chronological", True),
                #     use_compression=save_cfg.get("use_compression", True),
                # )
                path = replay_buffer.save_to_dir(
                    str(subdir),
                    stats_only=True,
                    stats_filename="traj_return_stats.csv",
                    epoch = ep,
                )

                print(f"[TrainWorker] replay snapshot saved: {path}", flush=True)
            except Exception as e:
                print("[TrainWorker] replay snapshot FAILED:", e, flush=True)
                traceback.print_exc()

        while True:
            if train_request is not None:
                train_request.wait()
                train_request.clear()
                if stop_event.is_set():
                    break
                resume = shared_apss_state.pop("resume", None)
                if resume is not None:
                    current_epoch, state = resume
                    current_pre_epoch = pre_epochs
                    if state is not None:
                        success_windows.load_state_dict(state["windows"])
                        np.random.set_state(state["numpy_rng"])
                        torch.set_rng_state(state["torch_rng"].cpu())
                        if state.get("cuda_rng") is not None:
                            torch.cuda.set_rng_state(state["cuda_rng"].cpu(), env_info.device)
                        if success_windows.warmup_done(apss_warmup_trajs):
                            p_base_vec, _ = compute_source_weights(
                                success_windows.success_rate_vec("g"),
                                success_windows.success_rate_vec("a"),
                                beta=apss_beta,
                            )

            local_funcs = {}
            for k, model in shared_funcs.items():
                local_funcs[k] = copy.deepcopy(model).to(env_info.device)

            has_group = getattr(local_funcs["pf"], "group_heads", None) is not None
            train_rews, successes = [], []
            train_epoch_reward = np.zeros(task_nums)
            if not apss_mode:
                p_base_vec.fill(0.5 if has_group else 1.0)
                policy_mode_vec = (np.random.rand(task_nums) >= p_base_vec).astype(np.uint8)
                if shared_p_base_vec is not None:
                    shared_p_base_vec[:] = p_base_vec.tolist()

            for _ in range(env_info.epoch_frames):
                if apss_mode and np.any(needs_source):
                    if has_group:
                        policy_mode_vec[needs_source] = (
                            np.random.rand(int(needs_source.sum())) >= p_base_vec[needs_source]
                        )
                    else:
                        policy_mode_vec[needs_source] = 0

                next_ob, done, reward, info = cls.take_actions(
                    local_funcs,
                    env_info,
                    c_ob,
                    test=False,
                    replay_buffer=replay_buffer,
                    policy_mode=policy_mode_vec,
                )

                c_ob["ob"] = next_ob
                train_rew += reward
                train_epoch_reward += reward
                success = np.maximum(success, info["success"])

                for i in range(len(done)):
                    if done[i]:
                        train_rews.append(train_rew[i])
                        train_rew[i] = 0
                        successes.append(success[i])
                        # APSS paper: append to source-specific FIFO window (Alg.2, L16-17)
                        if success_windows is not None:
                            src = "g" if policy_mode_vec[i] == 0 else "a"
                            success_windows.append(src, i, bool(success[i]))
                        success[i] = 0

                if apss_mode:
                    needs_source = np.asarray(done, dtype=bool)
                    if has_group and np.any(needs_source) and success_windows.warmup_done(apss_warmup_trajs):
                        sa = success_windows.success_rate_vec("a")
                        p_base_vec, _ = compute_source_weights(
                            success_windows.success_rate_vec("g"), sa, beta=apss_beta,
                        )

            if apss_mode:
                warmup_done = has_group and success_windows.warmup_done(apss_warmup_trajs)
                if shared_p_base_vec is not None:
                    shared_p_base_vec[:] = p_base_vec.tolist() if has_group else [1.0] * task_nums
                if shared_aux_success_vec is not None:
                    shared_aux_success_vec[:] = success_windows.success_rate_vec("a").tolist()
                if shared_warmup_done is not None:
                    shared_warmup_done.value = warmup_done
                if shared_apss_state is not None:
                    device = torch.device(env_info.device)
                    shared_apss_state["state"] = {
                        "windows": success_windows.state_dict(),
                        "numpy_rng": np.random.get_state(),
                        "torch_rng": torch.get_rng_state(),
                        "cuda_rng": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
                    }

            shared_que.put({
                'train_rewards': np.mean(train_rews) if len(train_rews) > 0 else 0.0,
                'train_epoch_reward': np.mean(train_epoch_reward),
                'train_success': np.mean(successes) if len(successes) > 0 else 0.0,
            })

            epoch_count += 1
            if current_pre_epoch < pre_epochs:
                current_pre_epoch += 1
                if current_pre_epoch == pre_epochs:
                    maybe_save_replay(ep=0, force=True, ep_label="after_pretrain")
            else:
                current_epoch += 1
                maybe_save_replay(current_epoch)

            if current_epoch >= epochs:
                break

        env_info.env.close_extras(terminate=True)

    
    @staticmethod
    def eval_worker_process(
            cls,
            shared_funcs, 
            env_info,
            eval_start_barrier, 
            epochs,
            pre_epochs,
            logger_args,
            save_dir,
            shared_step,
            shared_eval_hist_map,     # ← dict: mode -> list proxy

            window_len,
            stop_event,
            shared_eval_modes,        # ← tuple e.g. ("base","group")
            shared_eval_epoch=None,
            shared_eval_frames=None,
            eval_finished=None,
            ):

        eval_policy_modes = list(shared_eval_modes)
        
        logger = EvalLogger(**logger_args)

        local_funcs = {}
        for k in shared_funcs.keys():
            val = copy.deepcopy(shared_funcs[k])
            if hasattr(val, 'to'):
                val = val.to(env_info.device)
            local_funcs[k] = val

        env_info.make_env()
        obs, info = env_info.env.reset()
        c_ob = {
            "ob": obs,
            "task_idx": np.array(info['task_idxs']),
        }

        task_nums = env_info.env.task_nums

        current_epoch = 0
        total_frames = pre_epochs * env_info.task_nums * env_info.epoch_frames

        best_rewards = None
        best_success = None 

        while True:
            
            print(f"[PID {os.getpid()}] waiting barrier (epoch {current_epoch})", flush=True)
            try:
                eval_start_barrier.wait()
            except Exception as e:
                print("[Worker] Barrier broken, main thread likely exiting", flush=True)
                break
            eval_policy_modes = list(shared_eval_modes)
            print("Eval Worker: eval_policy_modes =", eval_policy_modes)
            if stop_event.is_set():
                print("[Worker] stop_event set, exiting", flush=True)
                break

            print("[Worker] barrier passed, start eval", flush=True)
            log_epoch = current_epoch
            log_frames = total_frames
            if shared_eval_epoch is not None and int(shared_eval_epoch.value) >= 0:
                log_epoch = int(shared_eval_epoch.value)
            if shared_eval_frames is not None and int(shared_eval_frames.value) >= 0:
                log_frames = int(shared_eval_frames.value)
            task_names = env_info.env.task_names

            def _ensure_eval_titles(logger, task_names, modes):
                base = ["EPOCH", "Time Consumed", "Total Frames"]
                if not hasattr(logger, "csv_titles") or logger.csv_titles is None:
                    logger.csv_titles = base.copy()
                elif len(logger.csv_titles) < 3:
                    logger.csv_titles = base.copy()

                need = []
                for m in modes:
                    need += [f"Eval/{m}/Rewards", f"Eval/{m}/Success"]
                    for t in task_names:
                        need += [f"Task/{t}_success_{m}", f"Task/{t}_rewards_{m}"]

                titles = logger.csv_titles
                for k in need:
                    if k not in titles:
                        titles.append(k)


            _ensure_eval_titles(logger, task_names, eval_policy_modes)

            start_time = time.time()

            
            
            
            local_funcs = {}
            for k in shared_funcs.keys():
                val = copy.deepcopy(shared_funcs[k])
                if hasattr(val, 'to'):
                    val = val.to(env_info.device)
                local_funcs[k] = val

        
            for mode in eval_policy_modes:
                print("[Eval] current evaluation mode:", mode)
                if mode == "group" and getattr(local_funcs["pf"], "group_heads", None) is None:
                    print("[Eval] skip 'group' — group_heads not built yet.")
                    continue

                start_time = time.time()
                eval_rews = np.zeros(task_nums)
                eval_success = np.zeros(task_nums)

                for _ in range(env_info.eval_episodes):
                    episode_rew = np.zeros(task_nums)
                    done = np.zeros(task_nums, dtype='bool')
                    episode_success = np.zeros(task_nums)

                    obs, info = env_info.env.reset()
                    c_ob["ob"] = obs

                    while not all(done):
                        next_ob, src_done, reward, info = cls.take_actions(
                            local_funcs, env_info, c_ob,
                            test=True, policy_mode=mode
                        )
                        c_ob["ob"] = next_ob
                        episode_rew += reward * (1 - done)
                        success_src = info["success"] * (1 - done)
                        episode_success = np.maximum(episode_success, success_src)
                        done = np.logical_or(done, src_done)

                    eval_rews += episode_rew
                    eval_success += episode_success

                eval_rews     = eval_rews / env_info.eval_episodes
                eval_success  = eval_success / env_info.eval_episodes

                dic = {}
                dic[f"Eval/{mode}/Rewards"] = float(np.mean(eval_rews))
                dic[f"Eval/{mode}/Success"] = float(np.mean(eval_success))
                for task_name, s, r in zip(env_info.env.task_names, eval_success, eval_rews):
                    dic[f"Task/{task_name}_success_{mode}"] = float(s)
                    dic[f"Task/{task_name}_rewards_{mode}"] = float(r)

                logger.add_epoch_eval_info(log_epoch, log_frames, time.time() - start_time, dic)

                print("[Eval] evaluation complete for mode:", mode)
                hist_list = shared_eval_hist_map[mode]  # Manager().dict()[mode] -> Manager().list()

                snap = {
                    "rew":  eval_rews.tolist(),
                    "succ": eval_success.tolist(),
                }

                with shared_step.get_lock():
                    hist_list.append(snap)
                    while len(hist_list) > window_len:
                        del hist_list[0]

            current_epoch += env_info.eval_epoch_interval
            total_frames += env_info.eval_epoch_interval * env_info.task_nums * env_info.epoch_frames
            if eval_finished is not None:
                eval_finished.set()
            
        
        logger.close()
        env_info.env.close_extras(terminate=True)

    @classmethod
    def log_eval_info(cls, logger, eval_info, epoch, total_frames, time_consumed):

        task_names = eval_info["task_names"]
        eval_rews = eval_info["eval_rewards"]
        eval_successes = eval_info["eval_success"]

        dic = {}
        eval_rewards = np.mean(eval_rews)
        eval_success = np.mean(eval_successes)
        dic['Eval_Rewards'] = eval_rewards
        dic['Eval_Success'] = eval_success

        for task_name, eval_success, eval_rewards in zip(task_names, eval_successes, eval_rews):
            dic["Task/"+task_name+"_success"] = eval_success
            dic["Task/"+task_name+"_rewards"] = eval_rewards

        logger.add_epoch_eval_info(epoch, total_frames, time_consumed, dic)

    @classmethod
    def snapshot(cls, funcs, prefix, epoch):
        for name, network in funcs.items():
            model_file_name="model_{}_{}.pth".format(name, epoch)
            model_path=os.path.join(prefix, model_file_name)
            torch.save(network.state_dict(), model_path)

    def start_worker(self):
        self.shared_que = self.manager.Queue(1)

        self.eval_start_barrier = mp.Barrier(2)

        if self.offline_only:
            self.worker = None
        else:
            env_info = copy.deepcopy(self.env_info)
            self.worker = mp.Process(
                target=self.__class__.train_worker_process,
                args=(
                    self.__class__,
                    self.shared_funcs,
                    env_info,
                    self.replay_buffer, 
                    self.shared_que,
                    self.train_epochs,
                    self.pre_train_epochs,
                    self.replay_save_cfg,
                    self.shared_eval_hist_map,
                    self.shared_p_base_vec,
                    self.apss_mode,
                    self.apss_window_size,
                    self.apss_warmup_trajs,
                    self.apss_beta,
                    self.shared_aux_success_vec,
                    self.shared_warmup_done,
                    self.train_request,
                    self.eval_stop,
                    self.shared_apss_state,
                )
            )
            self.worker.start()

        env_info = copy.deepcopy(self.env_info)

        self.eval_worker = mp.Process(
            target=self.__class__.eval_worker_process,
            args=(
                self.__class__,
                self.shared_funcs,
                env_info,
                self.eval_start_barrier,
                self.train_epochs,
                self.pre_train_epochs,
                self.logger_args,
                self.save_dir,
                self.shared_step,
                self.shared_eval_hist_map,
                self.eval_window_len,
                self.eval_stop,
                self.shared_eval_modes,
                self.shared_eval_epoch,
                self.shared_eval_frames,
                self.eval_finished,
            )
        )
        self.eval_worker.start()
    
    def terminate(self):
        if hasattr(self, "eval_stop"):
            self.eval_stop.set()
        if self.train_request is not None:
            self.train_request.set()
        try:
            if hasattr(self, "eval_worker") and self.eval_worker.is_alive():
                self.eval_start_barrier.abort()
        except Exception:
            pass

        for w in (getattr(self, "worker", None), getattr(self, "eval_worker", None)):
            if w is None:
                continue
            try:
                w.join(timeout=10)
                if w.is_alive():
                    w.terminate()
                    w.join(timeout=5)
                if w.is_alive():
                    w.kill()
            except Exception:
                pass

    def set_eval_progress(self, epoch, total_frames):
        """Main process writes current epoch/total_frames for the eval worker to record."""
        if hasattr(self, "shared_eval_epoch"):
            with self.shared_eval_epoch.get_lock():
                self.shared_eval_epoch.value = int(epoch)
        if hasattr(self, "shared_eval_frames"):
            with self.shared_eval_frames.get_lock():
                self.shared_eval_frames.value = int(total_frames)

    def _publish_models(self):
        for key, model in self.funcs.items():
            self.shared_funcs[key] = copy.deepcopy(model).cpu()

    def apss_state_dict(self):
        return self.shared_apss_state.get("state") if self.apss_mode else None

    def restore_apss_state(self, start_epoch, state):
        if self.apss_mode:
            self.shared_apss_state["resume"] = (start_epoch, state)

    def eval_one_epoch(self):
        self._publish_models()
        if self.eval_finished is not None:
            self.eval_finished.clear()
        self.eval_start_barrier.wait()
        if self.eval_finished is not None:
            while not self.eval_finished.wait(timeout=1):
                if not self.eval_worker.is_alive():
                    raise RuntimeError("Evaluation worker exited before completing the evaluation.")

    def train_one_epoch(self):
        if self.offline_only:
            return {
                'train_rewards': 0.0,
                'train_epoch_reward': 0.0,
                'train_success': 0.0,
            }

        self._publish_models()
        if self.train_request is not None:
            self.train_request.set()
        while True:
            try:
                worker_rst = self.shared_que.get(timeout=1)
                break
            except Empty:
                if not self.worker.is_alive():
                    raise RuntimeError("Collection worker exited before completing the rollout.")
        return {
            'train_rewards': worker_rst["train_rewards"],
            'train_epoch_reward': worker_rst["train_epoch_reward"],
            'train_success': worker_rst["train_success"],
        }
        
    def to(self, device):
        for func in self.funcs:
            self.funcs[func].to(device)
    
    @property
    def funcs(self):
        d = {
            "pf": self.pf
        }
        if hasattr(self, '_extra_funcs'):
            d.update(self._extra_funcs)
        return d

    def set_extra_funcs(self, **kwargs):
        """Set additional func key-values to be synced to shared memory by train_one_epoch."""
        if not hasattr(self, '_extra_funcs'):
            self._extra_funcs = {}
        self._extra_funcs.update(kwargs)
    
    @property
    def snapshot_networks(self):
        nets = [
            ["pf", self.pf],
        ]
        return nets

    
