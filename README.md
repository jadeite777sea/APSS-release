# APSS: Adaptive Policy Sample Sharing with Dynamic Task-Group Specialization for Multi-Task Off-Policy Reinforcement Learning

PyTorch implementation of the **APSS** method on the [Meta-World](https://github.com/Farama-Foundation/Metaworld) MT10 and MT50 benchmarks.

## Setup

The replay buffer uses POSIX shared memory; run on Linux with Python 3.10 and MuJoCo 2.1 installed.

```bash
conda create -n apss python=3.10
conda activate apss
pip install -r requirements.txt
```

`requirements.txt` installs Meta-World from Git commit `04be337a12305e393c0caf0cbf5ec7755c7c8feb` (not from PyPI).

## Training

```bash
# MT10
python train.py --config config/mt10/default.json --id mt10_apss --seed 1 --device 0

# MT50
python train.py --config config/mt50/default.json --id mt50_apss --seed 1 --device 0
```

Logs are saved under `log/` (monitor with `tensorboard --logdir log/`).

## Key Hyperparameters

Full settings are in `config/mt10/default.json` and `config/mt50/default.json`. The main APSS settings match the paper:

| Parameter | Config key | MT10 | MT50 |
|---|---|---:|---:|
| Total environment interactions | `num_epochs * epoch_frames * task count` | 15,000,000 | 50,000,000 |
| Success-window size (`W`) | `sac.apss_window_size` | 5 | 5 |
| Warm-up trajectories per task and source | equals `W` (`sac.apss_window_size`) | 5 | 5 |
| Source-weight inverse temperature (`beta`) | `sac.apss_beta` | 1.0 | 1.0 |
| Grouping threshold (`delta`) | `sac.apss_delta` | 0.2 | 0.2 |
| Regrouping interval in environment steps | `sac.apss_hgrp_steps` | 3,000,000 | 7,500,000 |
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
