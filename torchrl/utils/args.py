import argparse
import json5 as json
import torch

def get_args():
    parser = argparse.ArgumentParser(description='APSS-v1 / MTSAC training')

    parser.add_argument('--seed', type=int, default=1,
                        help='random seed (default: 1)')

    parser.add_argument("--config", type=str, default=None,
                        help="config file")

    parser.add_argument('--log_dir', type=str, default='./log',
                        help='directory for tensorboard logs (default: ./log)')

    parser.add_argument('--no_cuda', action='store_true', default=False,
                        help='disables CUDA training')

    parser.add_argument("--device", type=int, default=0,
                        help="gpu specification")

    parser.add_argument("--id", type=str, default=None,
                        help="experiment id for logging")

    parser.add_argument("--resume", action="store_true", default=False,
                        help="Resume from checkpoint: reuse work_dir, continue training; skip if DONE")

    parser.add_argument(
        "--set", dest="set", action="append", default=[],
        metavar="KEY=VALUE",
        help="Override JSON config with dotted keys, e.g. --set sac.is_group_policy=true"
    )

    args = parser.parse_args()
    args.cuda = not args.no_cuda and torch.cuda.is_available()
    return args

def get_params(file_name):
    with open(file_name) as f:
        params = json.load(f)
    return params
