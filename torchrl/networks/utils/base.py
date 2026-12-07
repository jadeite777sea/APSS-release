import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import torchrl.networks.utils.init as init

class MLPBase(nn.Module):
    def __init__(self, input_shape, hidden_shapes, activation_func=F.relu, init_func = init.basic_init, last_activation_func = None ):
        super().__init__()

        self.init_func = init_func
        self.activation_func = activation_func
        self.fcs = []
        if last_activation_func is not None:
            self.last_activation_func = last_activation_func
        else:
            self.last_activation_func = activation_func
        input_shape = np.prod(input_shape)

        self.output_shape = input_shape
        for i, next_shape in enumerate( hidden_shapes ):
            fc = nn.Linear(input_shape, next_shape)
            init_func(fc)
            self.fcs.append(fc)
            # set attr for pytorch to track parameters( device )
            self.__setattr__("fc{}".format(i), fc)

            input_shape = next_shape
            self.output_shape = next_shape

    def forward(self, x):

        out = x
        for fc in self.fcs[:-1]:
            out = fc(out)
            out = self.activation_func(out)
        out = self.fcs[-1](out)
        out = self.last_activation_func(out)
        return out

    def reset_parameters(self):
        """
        Reset all network parameters. Uses provided init_func or default basic_init.
        init_func: function to reinitialize the network. Uses default initialization if not provided.
        """
        
        for i, fc in enumerate(self.fcs):
            #print(f"Before resetting fc{i} weights:")

            self.init_func(fc)

            #print(f"After resetting fc{i} weights:")

