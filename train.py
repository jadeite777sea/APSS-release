import sys
sys.path.append(".") 

import os
import copy
import time

import numpy as np
import torch

import json

from torchrl.utils import get_args
from torchrl.utils import get_params
from torchrl.utils import Logger

from typing import Optional
from torchrl.replay_buffers import SharedReplayBuffer

args = get_args()
params = get_params(args.config)

def _jsony(s: str):
    s = s.strip()
    try:
        return json.loads(s)
    except Exception:
        low = s.lower()
        if low == "none":  return None
        return s

def _set_by_dots(dic: dict, dotted_key: str, value):
    cur = dic
    parts = dotted_key.split(".")
    for k in parts[:-1]:
        if k not in cur or not isinstance(cur[k], dict):
            cur[k] = {}
        cur = cur[k]
    cur[parts[-1]] = value

import torchrl.policies as policies
import torchrl.networks as networks
from torchrl.algo import MTSAC
from torchrl.apss.success_windows import DEFAULT_SOURCE_BETA
from torchrl.collector.async_mt_para_collector import AsyncMultiTaskParallelCollector
from torchrl.env import get_task_info
from torchrl.utils import get_parameters_num

for item in getattr(args, "set", []) or []:
    if "=" not in item:
        raise ValueError(f"--set expects KEY=VALUE, got: {item}")
    k, v = item.split("=", 1)
    _set_by_dots(params, k.strip(), _jsony(v))

if getattr(args, "set", []):
    print("[Overrides]", ", ".join(args.set))
    try:
        print("[Effective sac]", json.dumps(params["sac"], indent=2))
    except Exception:
        pass
def _prefill_replay_from_dir(dst_buf: SharedReplayBuffer,
                             dirpath: str,
                             max_steps: Optional[int] = None):
    """
    Load saved snapshot directory (meta.json / data.npz) into existing dst_buf.
    Copies the first max_steps entries of common fields (chronological) and aligns _size/_top.
    """
    loaded = SharedReplayBuffer.load_from_dir(dst_buf,dirpath)

    if loaded.task_nums != dst_buf.task_nums:
        raise ValueError(f"task_nums mismatch: src={loaded.task_nums}, dst={dst_buf.task_nums}")
    take = loaded.num_steps_can_sample()
    if max_steps is not None:
        take = min(take, int(max_steps))
    take = min(take, int(dst_buf._max_replay_buffer_size))
    if take <= 0:
        print(f"[ReplayPrefill] nothing to copy from {dirpath}")
        return

    src_keys = set(loaded.tags.keys())
    dst_keys = set(dst_buf.tags.keys())
    keys = sorted(src_keys & dst_keys)
    missing = sorted(src_keys - dst_keys)
    if missing:
        print(f"[ReplayPrefill] skip fields not in dst: {missing}")

    for k in keys:
        dst_arr = dst_buf.__getattribute__(k)
        src_arr = loaded.__getattribute__(k)[:take]  # [take, task_nums, ...]
        if dst_arr.shape[2:] != src_arr.shape[2:]:
            print(f"[ReplayPrefill] skip {k} due to shape mismatch: "
                f"src tail={src_arr.shape[2:]}, dst tail={dst_arr.shape[2:]}")
            continue
        dst_arr[:take] = src_arr

    dst_buf._size[0] = take
    dst_buf._top[0]  = take % int(dst_buf._max_replay_buffer_size)
    print(f"[ReplayPrefill] loaded {take} steps × {dst_buf.task_nums} tasks from {dirpath}")
    

def experiment(args):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    import torch.multiprocessing as mp
    mp.set_start_method('spawn', force=True)

    params_copy = copy.deepcopy(params)
    params_copy['param_num'] = {}

    device = torch.device("cuda:{}".format(args.device) if args.cuda else "cpu")
    params['general_setting']['device'] = device

    env_info = get_task_info(params["env"])
    params['general_setting']['env_info'] = env_info

    if args.cuda:
        torch.backends.cudnn.deterministic = True

    if 'base_type' in params['net']:
        params['net']['base_type']=networks.BASENET_DICT[params['net']['base_type']]
    
    # Build actor net
    pf = policies.POLICY_DICT[params['policy_net']](
        input_shape = env_info['obs_shape'], 
        output_shape = 2 * env_info['action_shape'][0],
        **params['net'])
    
    
    pf_param_num = get_parameters_num(pf.parameters())
    params_copy['param_num']['pf'] = pf_param_num
    

    # Build critic net
    qf_input_shape = env_info['obs_shape']
    qf_input_shape[0] += env_info['action_shape'][0]
    qf1 = networks.NETWORK_DICT[params['value_net']]( 
        input_shape = qf_input_shape,
        output_shape = 1,
        **params['net'])
    qf2 = networks.NETWORK_DICT[params['value_net']]( 
        input_shape = qf_input_shape,
        output_shape = 1,
        **params['net'])
    qf_param_num = get_parameters_num(qf1.parameters())
    params_copy['param_num']['qf'] = qf_param_num
   
    # Set logger
    resume = bool(getattr(args, "resume", False))
    experiment_name = os.path.split(os.path.splitext(args.config)[0])[-1] if args.id is None else args.id
    log_time = "resume" if resume else time.strftime("%Y-%m-%d,%H:%M:%S", time.gmtime())

    work_dir = os.path.join(args.log_dir, experiment_name,
                            params_copy['algorithm'], log_time + '-' + str(args.seed))
    ckpt_dir = os.path.join(work_dir, "checkpoint")

    if resume and os.path.exists(os.path.join(ckpt_dir, "DONE")):
        print(f"[ckpt] run already complete (DONE exists at {ckpt_dir}), skipping.")
        return

    logger = Logger(experiment_name, params_copy['env']['env_name'], params_copy['algorithm'], args.seed, log_time, params_copy, args.log_dir, resume=resume)
    params['general_setting']['logger'] = logger
    eval_logger_args = dict(
        experiment_id = experiment_name, 
        env_name =  params_copy['env']['env_name'], 
        alg_name = params_copy['algorithm'], 
        seed = args.seed, 
        log_time = log_time,
        log_dir = args.log_dir,
        resume = resume,
    )

    # Build replay buffer
    example_ob = env_info['observation_sample']
    example_dict = { 
        "obs": (example_ob, np.float32),
        "next_obs": (example_ob, np.float32),
        "acts": (env_info['action_sample'], np.float32),
        "rewards": ([0], np.float32),
        "terminals": ([False], np.float32),
        "task_idxs": ([0], np.int32)
    }
    buffer_param = params['replay_buffer']
    replay_buffer = SharedReplayBuffer(
        int(buffer_param['size']),
        env_info['task_nums']
    )
    replay_buffer.build_by_example(example_dict)
    params['general_setting']['replay_buffer'] = replay_buffer

    #   --set replay_buffer.load_from_dir=".../replay_after_pretrain_xxx"
    #   --set general_setting.load_replay_dir=".../replay_after_pretrain_xxx"
    load_dir = (params.get('replay_buffer', {}) or {}).get('load_from_dir') \
            or (params.get('general_setting', {}) or {}).get('load_replay_dir')
    prefill_steps = (params.get('replay_buffer', {}) or {}).get('prefill_steps')

    if load_dir:
        if isinstance(load_dir, (list, tuple)):
            load_dirs = list(load_dir)
        else:
            load_dirs = [str(load_dir)]

        for i, d in enumerate(load_dirs):
            d = d.strip()
            if not d:
                continue

            if os.path.isfile(d) and d.endswith(".npz"):
                d = os.path.dirname(d)

            meta = os.path.join(d, "meta.json")
            data = os.path.join(d, "data.npz")
            if not (os.path.isfile(meta) and os.path.isfile(data)):
                raise FileNotFoundError(
                    f"[ReplayPrefill] expect meta.json & data.npz under {d}, "
                    f"got meta={os.path.exists(meta)} data={os.path.exists(data)}"
                )

            remaining = int(replay_buffer._max_replay_buffer_size) - int(replay_buffer._size[0])
            if remaining <= 0:
                print("[ReplayPrefill] dst buffer full, stop prefill")
                break

            max_copy = None
            if prefill_steps is not None:
                used = int(replay_buffer._size[0])
                left = max(0, int(prefill_steps) - used)
                max_copy = min(remaining, left)
                if max_copy <= 0:
                    print("[ReplayPrefill] reach prefill_steps quota, stop prefill")
                    break

            print(f"[ReplayPrefill] ({i}) loading from {d}")
            _prefill_replay_from_dir(replay_buffer, d, max_steps=max_copy)

        print("[ReplayPrefill] dst size =", int(replay_buffer._size[0]),
            "task_nums =", replay_buffer.task_nums,
            "can_sample =", replay_buffer.num_steps_can_sample())

    params['general_setting']['save_dir'] = os.path.join(logger.work_dir,"model")
    if not params["sac"].get("apss_mode", False):
        params["general_setting"]["num_epochs"] += 1
    params['general_setting']['collector'] = AsyncMultiTaskParallelCollector(
        env_param = params['env'],
        env_seed = args.seed,
        task_names=env_info['task_names'],
        pf = pf,
        replay_buffer = replay_buffer,
        device = device,
        epoch_frames = params['general_setting']['epoch_frames'],
        max_episode_frames = params['general_setting']['max_episode_frames'],
        pre_train_epochs = params['general_setting']['pretrain_epochs'],
        train_epochs = params['general_setting']['num_epochs'],
        eval_epoch_interval = params['general_setting']['eval_epoch_interval'],
        eval_episodes = params['general_setting']['eval_episodes'],
        logger_args = eval_logger_args,
        save_dir = params['general_setting']['save_dir'],
        offline_only = params['general_setting']['offline_only'],
        # APSS paper mode (Algorithm 2) -- collector-side params
        apss_mode=params['sac'].get('apss_mode', False),
        apss_window_size=params['sac'].get('apss_window_size', 5),
        apss_warmup_trajs=params['sac'].get('apss_warmup_trajs', None),
        apss_beta=params['sac'].get('apss_beta', DEFAULT_SOURCE_BETA),
    )

    params['general_setting']['batch_size'] = int(params['general_setting']['batch_size'])
    gs = dict(params['general_setting'])
    gs.pop('offline_only', None)   
    gs.pop('max_episode_frames', None)
    gs.pop('eval_episodes', None)
    gs['ckpt_dir'] = ckpt_dir
    gs['resume'] = resume
    sac_kwargs = dict(params['sac'])
    # Collector-only params: don't pass to MTSAC
    for k in ('apss_window_size', 'apss_warmup_trajs', 'apss_beta'):
        sac_kwargs.pop(k, None)
    # Strip JSON comment keys
    sac_kwargs = {k: v for k, v in sac_kwargs.items() if not k.startswith('__comment')}
    agent = MTSAC(
        algo_name = params['algorithm'],
        pf = pf,
        qf1 = qf1,
        qf2 = qf2,
        **sac_kwargs,
        **gs
    )

    agent.train()


import os, sys, atexit, signal, gc, traceback
import multiprocessing as mp

try:
    import torch
except Exception:
    torch = None

def _cleanup():
    """Clean up subprocesses and GPU memory on exception/exit."""
    for p in mp.active_children():
        try:
            p.terminate()
        except Exception:
            pass
    for p in mp.active_children():
        try:
            p.join(timeout=2)
        except Exception:
            pass

    try:
        if torch is not None:
            torch.cuda.empty_cache()
    except Exception:
        pass
    try:
        gc.collect()
    except Exception:
        pass

def _install_signal_handlers():
    def _handler(signum, frame):
        print(f"\n[Main] Caught signal {signum}. Cleaning up ...", flush=True)
        if signum == signal.SIGHUP:
            return
        _cleanup()
        os._exit(128 + signum)

    import signal
    signal.signal(signal.SIGINT, _handler)
    signal.signal(signal.SIGTERM, _handler)

    if signal.getsignal(signal.SIGHUP) != signal.SIG_IGN:
        signal.signal(signal.SIGHUP, _handler)



if __name__ == "__main__":
    try:
        mp.set_start_method("spawn", force=True)
    except RuntimeError:
        pass

    atexit.register(_cleanup)
    _install_signal_handlers()

    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("CUDA_DEVICE_MAX_CONNECTIONS", "1")
    if "LOCAL_RANK" in os.environ and torch is not None:
        try:
            torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
        except Exception:
            pass

    try:
        experiment(args)
    except KeyboardInterrupt:
        print("\n[Main] KeyboardInterrupt. Cleaning up ...", flush=True)
        _cleanup()
        sys.exit(130)  # 130=SIGINT
    except SystemExit:
        _cleanup()
        raise
    except Exception:
        traceback.print_exc()
        _cleanup()
        sys.exit(1)
    else:
        _cleanup()
