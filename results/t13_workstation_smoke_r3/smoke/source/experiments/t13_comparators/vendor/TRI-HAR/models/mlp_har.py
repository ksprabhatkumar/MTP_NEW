import torch.nn as nn

from models.mlp import Data_Embedding_Module, Mixer_Module

class MLP_HAR(nn.Module):
    def __init__(self, input_shape, args): 
        super().__init__()
        self.time_length = input_shape[2]
        self.num_channels = input_shape[3]

        self.tau = args.tau
        self.T = self.time_length // self.tau
        self.d = args.mlp_har_dim
        self.sigma = args.sigma
        self.num_layers = args.num_layers_mlphar
        self.num_classes = args.num_classes

        assert self.time_length % self.tau == 0, "L must be divisible by tau"

        self.Data_Embedding_Module = Data_Embedding_Module(self.time_length, self.tau, self.d)
        self.mixers = [Mixer_Module(self.time_length, self.num_channels, self.tau, self.d, self.sigma) 
                           for _ in range(self.num_layers)]
        self.Mixer_List = nn.ModuleList(self.mixers)

        self.linear1 = nn.Linear(self.T*self.d*2, self.d)
        self.relu = nn.ReLU()
        self.feature_dim = self.num_channels * self.d
        self.linear2 = nn.Linear(self.num_channels*self.d, self.num_classes)

    def forward_features(self, x):
        B = x.size(0)
        x = x.squeeze(1).transpose(-1,-2).contiguous()
        x = self.Data_Embedding_Module(x)

        for mixer in self.Mixer_List:
            x = mixer(x)

        x = x.view(B, self.num_channels, self.T*self.d*2)
        x = self.relu(self.linear1(x))

        x = x.view(B, self.num_channels*self.d)
        return x

    def classify_features(self, x):
        return self.linear2(x)

    def forward(self, x):
        out = self.classify_features(self.forward_features(x))

        return out
