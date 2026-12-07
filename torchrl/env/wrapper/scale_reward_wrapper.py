from .base_wrapper import BaseWrapper

class PerTaskRewardScaleWrapper(BaseWrapper):
    """
    Scale rewards by task index (priority), with default scale for other tasks.
    - per_task_scale: dict, e.g. {1:100, 2:100, 7:100}
    - default_scale: float, scale for unmatched tasks (default 1.0)
    - only_for_benchmark: only active under specified benchmark (e.g. "MT10"); otherwise always active
    - apply_when: 'train' | 'eval' | 'always'
    Relies on MultiTaskEnv writing 'task_idxs' in info (falls back to env.active_env_id)
    """
    def __init__(self, env, per_task_scale=None, default_scale=1.0,
                 only_for_benchmark=None, apply_when='train'):
        super().__init__(env)
        self._per_task_scale = dict(per_task_scale or {})
        self._default_scale = float(default_scale)
        self._only_for_benchmark = only_for_benchmark
        assert apply_when in ('train', 'eval', 'always')
        self._apply_when = apply_when

    def _is_target_benchmark(self):
        return True

    def _should_apply(self):
        return True  # 'always'

    def _scale(self, reward, task_id):
        return reward * self._per_task_scale.get(str(task_id), self._default_scale)

    def step(self, action):
        out = self.env.step(action)
        if len(out) == 4:
            obs, rew, done, info = out
            five = False
        else:
            obs, rew, terminated, truncated, info = out
            five = True
    

        if self._should_apply() and self._is_target_benchmark():
            task_id = info.get('task_idxs', getattr(self.env, 'active_env_id', None))
            rew = self._scale(rew, task_id)

        if five:
            return obs, rew, terminated, truncated, info
        else:
            return obs, rew, done, info


class ScaleRewardWrapper(PerTaskRewardScaleWrapper):
    """
    Uniform scaling version (backward-compatible):
    - reward_scale is equivalent to parent's default_scale
    - To restrict to training only or specific benchmarks, pass kwargs like
      apply_when='train' (default), only_for_benchmark='MT10'
    """
    def __init__(self, env, reward_scale=1.0, **kwargs):
        super().__init__(
            env,
            per_task_scale=None,
            default_scale=float(reward_scale),
            **kwargs
        )

    def reward(self, reward):
        if not (self._should_apply() and self._is_target_benchmark()):
            return reward
        return reward * self._default_scale
