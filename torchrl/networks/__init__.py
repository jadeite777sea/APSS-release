from .utils.base import MLPBase
from .routing_net import RoutingNet
from .critic_net import FlattenRoutingNet

NETWORK_DICT = {
    "RoutingNet": RoutingNet,
    "FlattenRoutingNet": FlattenRoutingNet,
}

BASENET_DICT = {
    "mlp": MLPBase,
}