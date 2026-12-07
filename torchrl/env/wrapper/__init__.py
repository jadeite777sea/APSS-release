from .base_wrapper import BaseWrapper
from .scale_reward_wrapper import ScaleRewardWrapper
from .scale_reward_wrapper import PerTaskRewardScaleWrapper
wrapper_dict = {
    'base_wrapper': BaseWrapper,
    'scale_reward_wrapper': ScaleRewardWrapper,
     "per_task_reward_scale": PerTaskRewardScaleWrapper,
}
