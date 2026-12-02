
import torch.nn as nn
from models.ev_layers import *
from models.ev_util import *

import models.rotm_util as rmutil
from models.ev_mlp import EVN_Data_Embedding_Module, EVN_Mixer_Module
from models.ev_layers import EVNStdFeature
from utils import dim_reshape

class EV_MLP_HAR(nn.Module):
    def __init__(self, args, vn_input_shape, num_classes):
        super().__init__()
        self.time_length = vn_input_shape[3]
        self.num_channels = vn_input_shape[1]

        self.num_pos = args.num_pos
        self.num_sensor = args.num_sensor
        self.reshape_axis = args.shape

        if args.shape == 1:
            n_feat = 3 * self.num_pos * self.num_sensor
        elif args.shape == 2:
            n_feat = 3 
        elif args.shape == 3:
            n_feat = 3 * self.num_pos
        elif args.shape == 4:
            n_feat = 3 * self.num_sensor

        # EV
        dim_list = list(range(int(args.rot_order.split('-')[0]), int(args.rot_order.split('-')[1])+1))
        args.dim_list = dim_list
        self.rot_configs = rmutil.init_rot_config(args.seed, dim_list, args.rot_type)
        self.rot_configs['constant_scale'] = args.psi_scale_type

        if args.psi_scale_type >= 2:
            self.make_feature = MakeHDFeature(self.rot_configs, args, n_feat) # n_feat adjusted as sensor channel instead of 3 (1 * 3 from get_graph_feature_cross)
        else:
            self.scale_params = nn.Parameter(data=torch.Tensor(torch.ones(len(self.rot_configs['dim_list']))), requires_grad=True)
            self.make_feature = lambda x: make_features(x, self.rot_configs, self.scale_params, 2)

        # midfeat_dim = np.minimum(feat_dim, 8)

        # VN_MLPHAR
        self.tau = args.tau
        self.T = self.time_length // self.tau
        self.d = args.mlp_har_dim
        self.sigma = args.sigma
        self.num_layers = args.num_layers_mlphar
        self.num_classes = args.num_classes

        self.num_pos = args.num_pos
        self.num_sensor = args.num_sensor
        self.reshape_axis = args.shape

        assert self.time_length % self.tau == 0, "L must be divisible by tau"

        self.EV_Data_Embedding_Module = EVN_Data_Embedding_Module(args, self.time_length, self.tau, self.d, self.num_channels)
        self.mixers = [EVN_Mixer_Module(args, self.time_length, self.num_channels, self.tau, self.d, self.sigma) 
                           for _ in range(self.num_layers)]
        self.VN_Mixer_List = nn.ModuleList(self.mixers)

        # on temp dim
        # self.std_feature = VNStdFeature(self.T*self.d*4, dim=4, normalize_frame=False)

        # self.linear1 = nn.Linear(self.T*self.d*4, self.d)
        # self.relu = nn.ReLU()
        # self.linear2 = nn.Linear(self.num_channels*self.d*3, self.num_classes)

        # on channel dim
        self.std_feature = EVNStdFeature(self.num_channels*2, dim=4, normalize_frame=False)
        self.linear1 = nn.Linear(self.num_channels*6, self.num_channels)
        self.relu = nn.ReLU()
        self.linear2 = nn.Linear(self.num_channels*self.d*2*self.T, self.num_classes)
