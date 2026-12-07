import numpy as np
import os, json
from typing import Optional

from .utils import get_random_tag, NpShmemArray
from torchrl.apss.success_windows import compute_sample_counts

POLICY_BASE  = np.uint8(0)
POLICY_GROUP = np.uint8(1)



def compute_avg_return_for_task_policy(
    buf,
    task_idx,
    policy="base",               # "base" / "group" / None
    rew_key="rewards",
    done_key="terminals",
):
    size = int(buf._size[0])
    if size == 0:
        return np.nan, []

    rew_arr = getattr(buf, "_" + rew_key)[:size, task_idx]
    done_arr = getattr(buf, "_" + done_key)[:size, task_idx]

    rew_arr  = np.asarray(rew_arr, dtype=np.float64).reshape(-1)
    done_arr = np.asarray(done_arr).reshape(-1).astype(bool)

    pm_arr = np.asarray(buf._policy_mode[:size, task_idx], dtype=np.uint8)

    if policy == "base":
        mask_policy = (pm_arr == POLICY_BASE)
    elif policy == "group":
        mask_policy = (pm_arr == POLICY_GROUP)
    else:
        mask_policy = np.ones_like(pm_arr, dtype=bool)

    traj_returns = []
    curr_ret = 0.0
    curr_len = 0

    for t in range(size):
        if mask_policy[t]:
            curr_ret += rew_arr[t]
            curr_len += 1

        if done_arr[t]:
            if curr_len > 0:
                traj_returns.append(curr_ret)
            curr_ret = 0.0
            curr_len = 0

    # if curr_len > 0:
    #     traj_returns.append(curr_ret)

    if len(traj_returns) == 0:
        avg_return = np.nan
    else:
        avg_return = float(np.mean(traj_returns))

    return avg_return, traj_returns


class SharedReplayBuffer():

    def __init__(self, 
        max_replay_buffer_size,
        task_nums
    ):
        self._max_replay_buffer_size = max_replay_buffer_size
        self.task_nums = task_nums

        assert self._max_replay_buffer_size % self.task_nums == 0, \
            "buffer size is not dividable by worker num"
        self._max_replay_buffer_size //= self.task_nums

        if not hasattr(self, "tag"):
            self.tag = get_random_tag()

    def build_by_example(self, example_dict):
        self._size = NpShmemArray(1, np.int32, self.tag + "_size")
        self._top  = NpShmemArray(1, np.int32, self.tag + "_top")

        self.tags = {}
        self.shapes = {}
        self.types = {}

        self.tags["_policy_mode"]   = self.tag + "_policy_mode"
        self.shapes["_policy_mode"] = (self._max_replay_buffer_size, self.task_nums)
        self.types["_policy_mode"]  = np.uint8
        self._policy_mode = NpShmemArray(self.shapes["_policy_mode"],
                                        self.types["_policy_mode"],
                                        self.tags["_policy_mode"])

        for key in example_dict:
            if not hasattr(self, "_" + key):
                current_tag = "_" + key
                self.tags[current_tag] = self.tag + current_tag
                shape = (self._max_replay_buffer_size, self.task_nums) + np.shape(example_dict[key][0])
                self.shapes[current_tag] = shape
                self.types[current_tag] = example_dict[key][1]
                np_array = NpShmemArray(shape, example_dict[key][1], self.tag + current_tag)
                setattr(self, current_tag, np_array)

    def rebuild_from_tag(self):
        self._size  = NpShmemArray(1, np.int32, 
            self.tag+"_size", create=False)
        self._top   = NpShmemArray(1, np.int32,
            self.tag+"_top", create=False)

        for key in self.tags:
            np_array = NpShmemArray(self.shapes[key], self.types[key],
                self.tags[key], create=False)
            self.__setattr__(key, np_array )

    def add_sample(self, sample_dict, policy_mode="base"):
        for key in sample_dict:
            getattr(self, "_" + key)[self._top[0], :] = sample_dict[key]

        if isinstance(policy_mode, str):
            flag = POLICY_BASE if policy_mode == "base" else POLICY_GROUP
            self._policy_mode[self._top[0], :] = flag
        else:
            pm = np.asarray(policy_mode, dtype=np.uint8)
            assert pm.shape == (self.task_nums,)
            self._policy_mode[self._top[0], :] = pm

        self._advance()

    def terminate_episode(self):
        pass

    def _advance(self):
        self._top[0] = (self._top[0] + 1) % \
            self._max_replay_buffer_size
        if self._size[0] < self._max_replay_buffer_size:
            self._size[0] = self._size[0] + 1

    def random_batch(
        self,
        batch_size,
        sample_key,
        reshape: bool = True,
        base_ratio_vec: Optional[np.ndarray] = None,
        strict_source_mix: bool = False,
    ):
        """
        Sample a batch. APSS adaptive sampling uses base_ratio_vec (shape=(task_nums,)).
        When not provided, samples uniformly at random from all data.
        In strict mode, return None until each source has the requested count.
        """
        assert batch_size % self.task_nums == 0, \
            "batch size should be dividable by task_nums"

        per_steps = batch_size // self.task_nums
        size = self.num_steps_can_sample()
        assert size > 0, "no samples to draw"

        if base_ratio_vec is not None:
            base_ratio_vec = np.asarray(base_ratio_vec, dtype=np.float32)
            assert base_ratio_vec.shape == (self.task_nums,), \
                f"base_ratio_vec shape should be ({self.task_nums},), got {base_ratio_vec.shape}"
            base_ratio_vec = np.clip(base_ratio_vec, 0.0, 1.0)

            base_counts, group_counts = compute_sample_counts(base_ratio_vec, per_steps)
            chosen_per_task = []
            for ti in range(self.task_nums):
                pm_t = np.asarray(self._policy_mode[:size, ti])  # [size]
                idx_base_t  = np.flatnonzero(pm_t == POLICY_BASE)
                idx_group_t = np.flatnonzero(pm_t == POLICY_GROUP)

                if not strict_source_mix and (len(idx_base_t) + len(idx_group_t)) == 0:
                    idx_base_t = np.arange(size, dtype=np.int64)
                    idx_group_t = np.empty(0, dtype=np.int64)

                n_base = int(base_counts[ti])
                n_group = int(group_counts[ti])
                if strict_source_mix:
                    if len(idx_base_t) < n_base or len(idx_group_t) < n_group:
                        return None
                else:
                    n_base = min(n_base, len(idx_base_t))
                    n_group = min(per_steps - n_base, len(idx_group_t))
                    n_base = per_steps - n_group

                take_base = (np.random.choice(
                    idx_base_t, size=n_base,
                    replace=(len(idx_base_t) < n_base)
                ) if n_base > 0 else np.empty(0, dtype=np.int64))

                take_group = (np.random.choice(
                    idx_group_t, size=n_group,
                    replace=(len(idx_group_t) < n_group)
                ) if n_group > 0 else np.empty(0, dtype=np.int64))

                choose_t = np.concatenate([take_base, take_group], axis=0)
                if choose_t.shape[0] == 0:
                    raise ValueError(f"task {ti} sampling is empty, check buffer contents and ratio")
                np.random.shuffle(choose_t)

                chosen_per_task.append(choose_t)

            out = {}
            for key in sample_key:
                arr = getattr(self, "_" + key)  # [size, task_nums, *]
                sample_shape = arr.shape[2:]
                batch_arr = np.empty(
                    (per_steps, self.task_nums) + sample_shape,
                    dtype=arr.dtype
                )
                for ti in range(self.task_nums):
                    idx_t = chosen_per_task[ti]   # [per_steps]
                    # arr[idx_t, ti, ...] -> [per_steps, *sample_shape]
                    batch_arr[:, ti, ...] = arr[idx_t, ti, ...]

                if reshape:
                    out[key] = batch_arr.reshape((per_steps * self.task_nums, -1))
                else:
                    out[key] = batch_arr

            return out

        chosen = np.random.randint(0, size, per_steps)
        out = {}
        for key in sample_key:
            arr = getattr(self, "_" + key)[chosen]
            out[key] = arr if not reshape else arr.reshape((per_steps * self.task_nums, -1))
        return out

    def random_batch_for_tasks(
        self,
        batch_size,
        sample_key,
        task_ids,
        reshape: bool = True,
    ):
        """Sample uniformly from specified task_ids for independent training.
        task_ids: list or set of int, specifying which task IDs to sample from.
        """
        task_ids = list(task_ids)
        if not task_ids:
            return None
        n_tasks = len(task_ids)

        per_task = batch_size // n_tasks
        if per_task == 0:
            per_task = 1
        effective_batch = per_task * n_tasks

        size = self.num_steps_can_sample()
        assert size > 0, "no samples to draw"

        chosen_per_task = []
        for ti in task_ids:
            idx_t = np.random.randint(0, size, per_task)
            chosen_per_task.append(idx_t)

        out = {}
        for key in sample_key:
            arr = getattr(self, "_" + key)
            sample_shape = arr.shape[2:]
            batch_arr = np.empty(
                (per_task, n_tasks) + sample_shape,
                dtype=arr.dtype,
            )
            for i, ti in enumerate(task_ids):
                idx_t = chosen_per_task[i]
                batch_arr[:, i, ...] = arr[idx_t, ti, ...]

            if reshape:
                out[key] = batch_arr.reshape((effective_batch, -1))
            else:
                out[key] = batch_arr

        return out

    def num_steps_can_sample(self):
        # Use asynchronized sampling could cause sample collected is 
        # different across different workers but actually it's find
        min_size = np.min(self._size)
        return min_size

    def _stable_read_counters(self, max_tries: int = 8):
        s1, t1 = int(self._size[0]), int(self._top[0])
        for _ in range(max_tries):
            s2, t2 = int(self._size[0]), int(self._top[0])
            if s2 == s1 and t2 == t1:
                return s1, t1
            s1, t1 = s2, t2
        return s1, t1

    def _snapshot_indices(self, take_size: int):
        cap = int(self._max_replay_buffer_size)
        if take_size <= 0:
            return np.empty((0,), dtype=np.int64)
        size, top = self._stable_read_counters()
        take_size = min(take_size, size)
        start = (top - take_size) % cap
        if start + take_size <= cap:
            return np.arange(start, start + take_size, dtype=np.int64)
        # wrap-around
        first = np.arange(start, cap, dtype=np.int64)
        second = np.arange(0, (start + take_size) % cap, dtype=np.int64)
        return np.concatenate([first, second], axis=0)

    def save_to_dir(
        self,
        dirpath: str,
        last_k: Optional[int] = None,
        chronological: bool = True,
        use_compression: bool = True,
        stats_only: bool = False,
        stats_filename: str = "traj_return_stats.csv",
        epoch: Optional[int] = None,
    ) -> str:
        """
        dirpath: save directory
        last_k:  only save last K entries (along step dim); None saves all filled data
        chronological: True to export in chronological order
        use_compression: use np.savez_compressed
        """
        import csv, os
        
        os.makedirs(dirpath, exist_ok=True)
        size_now, _ = self._stable_read_counters()


        if stats_only:
            csv_path = os.path.join(dirpath, stats_filename)
            file_exists = os.path.exists(csv_path)

            with open(csv_path, "a", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                if not file_exists:
                    writer.writerow(["epoch", "task_idx",
                                    "avg_return_base",
                                    "avg_return_group",
                                    "avg_return_all"])

                if size_now == 0:
                    return csv_path

                for ti in range(int(self.task_nums)):
                    avg_base,  _ = compute_avg_return_for_task_policy(self, ti, policy="base")
                    avg_group, _ = compute_avg_return_for_task_policy(self, ti, policy="group")
                    avg_all,   _ = compute_avg_return_for_task_policy(self, ti, policy=None)

                    writer.writerow([
                        -1 if epoch is None else int(epoch),
                        ti,
                        avg_base,
                        avg_group,
                        avg_all,
                    ])

            return csv_path
        
        if size_now == 0:
            meta = {
                "version": 1,
                "task_nums": int(self.task_nums),
                "per_task_capacity": int(self._max_replay_buffer_size),
                "orig_max_replay_buffer_size": int(self._max_replay_buffer_size * self.task_nums),
                "size": 0,
                "keys": list(self.tags.keys()),
                "sample_shapes": {k: tuple(np.shape(self.__getattribute__(k))[2:]) for k in self.tags},
                "dtypes": {k: np.dtype(self.types[k]).str for k in self.tags},
                "chronological": bool(chronological),
            }
            with open(os.path.join(dirpath, "meta.json"), "w", encoding="utf-8") as f:
                json.dump(meta, f, ensure_ascii=False, indent=2)
            np.savez_compressed(os.path.join(dirpath, "data.npz"))
            return os.path.join(dirpath, "data.npz")

        take_size = min(size_now, last_k) if last_k is not None else size_now
        idx = self._snapshot_indices(take_size) if chronological else np.arange(take_size, dtype=np.int64)

        meta = {
            "version": 1,
            "task_nums": int(self.task_nums),
            "per_task_capacity": int(self._max_replay_buffer_size),
            "orig_max_replay_buffer_size": int(self._max_replay_buffer_size * self.task_nums),
            "size": int(take_size),
            "keys": list(self.tags.keys()),
            "sample_shapes": {k: tuple(np.shape(self.__getattribute__(k))[2:]) for k in self.tags},
            "dtypes": {k: np.dtype(self.types[k]).str for k in self.tags},
            "chronological": bool(chronological),
        }
        with open(os.path.join(dirpath, "meta.json"), "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)

        payload = {}
        for k in self.tags.keys():
            arr_k = self.__getattribute__(k)  # NpShmemArray
            payload[k] = np.array(arr_k[idx], copy=True)

       

        save_path = os.path.join(dirpath, "data.npz")
        (np.savez_compressed if use_compression else np.savez)(save_path, **payload)
        return save_path

    @classmethod
    def load_from_dir(cls, dirpath: str):
        meta_path = os.path.join(dirpath, "meta.json")
        data_path = os.path.join(dirpath, "data.npz")
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)

        task_nums = int(meta["task_nums"])
        orig_max = int(meta["orig_max_replay_buffer_size"])
        take_size = int(meta["size"])
        keys = list(meta["keys"])

        buf = cls(max_replay_buffer_size=orig_max, task_nums=task_nums)

        example = {}
        for k in keys:
            base_name = k[1:] if k.startswith("_") else k
            dtype = np.dtype(meta["dtypes"][k])
            sample_shape = tuple(meta["sample_shapes"][k])
            example[base_name] = (np.zeros(sample_shape, dtype=dtype), dtype)
        buf.build_by_example(example)

        if take_size > 0:
            data = np.load(data_path, allow_pickle=False)
            for k in keys:
                arr_dst = buf.__getattribute__(k)  # shape: [cap, task_nums, *]
                arr_src = data[k]                 # shape: [take_size, task_nums, *]
                arr_dst[:take_size] = arr_src


            buf._size[0] = take_size
            buf._top[0]  = take_size % int(buf._max_replay_buffer_size)

        return buf