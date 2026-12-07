# APSS: Adaptive Policy Sample Sharing with Dynamic Task-Group Specialization for Multi-Task Off-Policy Reinforcement Learning

PyTorch implementation of the **APSS** method on the [Meta-World](https://github.com/Farama-Foundation/Metaworld) MT10 and MT50 benchmarks.

## Method Overview

1. Maintain a FIFO window of the latest five binary outcomes for each task and
   policy source. Use uniform source probabilities until each task-source pair
   has collected 50 trajectories.
2. Compute task-wise source weights with
   `softmax(beta * [generalist_success, auxiliary_success])`. These weights
   guide behavior-policy selection and task- and source-aware replay sampling.
3. Sample `floor(w_g * batch_per_task)` generalist transitions per task and fill
   the remainder with auxiliary transitions. Update both actor-critic pairs on
   the same batch once the required samples are available.
4. Periodically cluster tasks by their auxiliary success rates using
   complete linkage cut at threshold `delta`. Build one new specialized
   module per group and retain the shared encoders, temperature, replay buffer,
   and success windows.

## Project Structure

```
├── train.py                          # Entry point
├── config/mt10/default.json          # Default MT10 hyperparameters
├── torchrl/
│   ├── algo/mt_sac.py                # MTSAC trainer: base + group updates, regrouping
│   ├── apss/
│   │   ├── grouping.py               # Agglomerative clustering (Eq. 4-6)
│   │   └── success_windows.py        # FIFO windows + source weighting (Eq. 3, 10)
│   ├── collector/
│   │   └── async_mt_para_collector.py # Parallel rollout with adaptive source selection
│   ├── networks/
│   │   ├── routing_net.py             # RoutingNet: shared trunk + routing + group heads
│   │   └── critic_net.py              # CriticNet (critic wrapper)
│   ├── policies/
│   │   ├── routing_policy.py          # RoutingPolicy: actor with base/group modes
│   │   └── distribution.py            # Tanh-Normal distribution
│   └── replay_buffers/
│       └── shared.py                  # Shared replay buffer with source-aware sampling
└── requirements.txt
```

## Setup

The replay buffer uses POSIX shared memory. Use a Linux environment with Python 3.10 and an appropriate MuJoCo installation.

```bash
conda create -n apss python=3.10
conda activate apss
pip install -r requirements.txt
pip install git+https://github.com/Farama-Foundation/Metaworld.git@04be337a12305e393c0caf0cbf5ec7755c7c8feb
```

> **Note:** Meta-World experiments require commit `04be337`.

## Training

```bash
# MT10
python train.py --config config/mt10/default.json --id mt10_apss --seed 1 --device 0

# MT50
python train.py --config config/mt50/default.json --id mt50_apss --seed 1 --device 0

# Override hyperparameters via CLI
python train.py --config config/mt10/default.json --id mt10_delta03 --seed 1 --device 0 \
    --set sac.apss_delta=0.3 --set sac.apss_hgrp_steps=5000000
```

Logs are saved under `log/`. Monitor with TensorBoard:

```bash
tensorboard --logdir log/
```

## Key Hyperparameters

| Parameter | Config key | MT10 | MT50 |
|---|---|---:|---:|
| Total environment interactions | `num_epochs ? epoch_frames ? task count` | 15,000,000 | 50,000,000 |
| Replay capacity per task | `replay_buffer.size` | 2,000,000 | 400,000 |
| Success-window size | `sac.apss_window_size` | 5 | 5 |
| Warm-up trajectories per task and source | `sac.apss_warmup_trajs` | 50 | 50 |
| Source-weight inverse temperature | `sac.apss_beta` | 1.0 | 1.0 |
| Complete-linkage distance threshold | `sac.apss_delta` | 0.2 | 0.2 |
| Regrouping interval in environment steps | `sac.apss_hgrp_steps` | 3,000,000 | 7,500,000 |
| Per-policy update-budget share | `sac.apss_update_budget_share` | 0.5 | 0.5 |
| Replay minibatch size per task | `general_setting.batch_size / task count` | 128 | 128 |
| Evaluation episodes per task | `general_setting.eval_episodes` | 100 | 100 |

## Citation

```bibtex
@inproceedings{zhang2027apss,
  title   = {APSS: Adaptive Policy Sample Sharing with Dynamic Task-Group Specialization for Multi-Task Off-Policy Reinforcement Learning},
  author  = {Zhang, Yan and Wang, Binhui},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year    = {2027},
}
```