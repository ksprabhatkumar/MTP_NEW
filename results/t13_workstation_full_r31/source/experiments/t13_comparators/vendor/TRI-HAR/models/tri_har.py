import torch
import torch.nn as nn
import torch.nn.init as init
import torch.nn.functional as F
from models.ev_layers import *
from models.ev_util import *

import models.rotm_util as rmutil
from utils import dim_reshape
from .mlp import to_fft_real_img


class TRI_HAR(nn.Module):
    def __init__(self, args, num_class):
        super(TRI_HAR, self).__init__()
        self.args = args
        self.gpu_idx = args.gpu
        self.k = args.num_neighbors
        dim_list = list(range(int(args.rot_order.split('-')[0]), int(args.rot_order.split('-')[1])+1))
        args.dim_list = dim_list
        self.rot_configs = rmutil.init_rot_config(args.seed, dim_list, args.rot_type, args.gpu)
        self.rot_configs['constant_scale'] = args.psi_scale_type

        feat_dim = np.sum(2*np.array(dim_list)+1)
        args.feat_dim = feat_dim
        in_dim = int(args.in_dim)
        
        #########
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

        #########
        if args.psi_scale_type >= 2:
            self.make_feature = MakeHDFeature(self.rot_configs, args, n_feat) # n_feat adjusted as sensor channel instead of 3 (1 * 3 from get_graph_feature_cross)
        else:
            self.scale_params = nn.Parameter(data=torch.Tensor(torch.ones(len(self.rot_configs['dim_list']))), requires_grad=True)
            self.make_feature = lambda x: make_features(x, self.rot_configs, self.scale_params, 2)

        midfeat_dim = np.minimum(feat_dim, 8)
        # self.conv1 = EVLinearLeakyReLU(n_feat, 64//midfeat_dim, args)
        # self.conv2 = EVLinearLeakyReLU(64//midfeat_dim*2, 64//midfeat_dim, args)
        # self.conv3 = EVLinearLeakyReLU(64//midfeat_dim*2, 128//midfeat_dim, args)
        # self.conv4 = EVLinearLeakyReLU(128//midfeat_dim*2, 256//midfeat_dim, args)

        # self.conv5 = EVLinearLeakyReLU(256//midfeat_dim+128//midfeat_dim+64//midfeat_dim*2, 1024//feat_dim, args)

        # self.std_feature = EVNStdFeature(1024//feat_dim*2, args, dim=4, normalize_frame=False)
        # self.linear1 = nn.Linear((1024//feat_dim)*4*feat_dim, 512)
        
        # self.bn1 = nn.BatchNorm1d(512)
        # self.dp1 = nn.Dropout(p=0.5)
        # self.linear2 = nn.Linear(512, 256)
        # self.bn2 = nn.BatchNorm1d(256)
        # self.dp2 = nn.Dropout(p=0.5)
        # self.linear3 = nn.Linear(256, num_class)

        self.conv1 = EVLinearLeakyReLU(n_feat, in_dim//midfeat_dim, args)                   
        self.conv2 = EVLinearLeakyReLU(in_dim//midfeat_dim*2, in_dim//midfeat_dim, args)
        self.conv3 = EVLinearLeakyReLU(in_dim//midfeat_dim*2, 2*in_dim//midfeat_dim, args)
        self.conv4 = EVLinearLeakyReLU(2*in_dim//midfeat_dim*2, 4*in_dim//midfeat_dim, args)

        self.conv5 = EVLinearLeakyReLU(4*in_dim//midfeat_dim+2*in_dim//midfeat_dim+in_dim//midfeat_dim*2, 2*8*in_dim//feat_dim, args)

        self.std_feature = EVNStdFeature(2*8*in_dim//feat_dim*2, args, dim=4, normalize_frame=False)
        self.linear1 = nn.Linear((2*8*in_dim//feat_dim)*4*feat_dim, 8*in_dim//feat_dim)
        
        self.bn1 = nn.BatchNorm1d(8*in_dim//feat_dim)
        self.dp1 = nn.Dropout(p=0.5)
        self.linear2 = nn.Linear(8*in_dim//feat_dim, 4*in_dim//feat_dim)
        self.bn2 = nn.BatchNorm1d(4*in_dim//feat_dim)
        self.dp2 = nn.Dropout(p=0.5)
        self.linear3 = nn.Linear(4*in_dim//feat_dim, num_class)

        
        
        # without max pool
        # self.fc1 = nn.Linear((1024//feat_dim)*2*8*30, 512) 
 
        # self.relu = nn.ReLU()
        
        # self.dropout = nn.Dropout(p=0.2)

        # self.fc_out = nn.Linear(512, num_class)  

    def forward(self, x):
        x = dim_reshape(x, self.num_pos, self.num_sensor, self.reshape_axis)
        x = x.contiguous()                                               

        batch_size = x.size(0)

        x = get_graph_feature_cross(x, k=self.k)
        x = self.make_feature(x)
        x = self.conv1(x)
        x1 = torch.mean(x, -1)

        x = get_graph_feature(x1, k=self.k)
        x = self.conv2(x)
        x2 = torch.mean(x, -1)
        
        x = get_graph_feature(x2, k=self.k)
        x = self.conv3(x)
        x3 = torch.mean(x, -1)
        
        x = get_graph_feature(x3, k=self.k)
        x = self.conv4(x)
        x4 = torch.mean(x, -1)
        x = torch.cat((x1, x2, x3, x4), dim=1)

        x = self.conv5(x)
        
        num_points = x.size(-1)
        x_mean = x.mean(dim=-1, keepdim=True).expand(x.size())
        x = torch.cat((x, x_mean), 1)
        x, trans = self.std_feature(x)
        inv_feat = x
        x = x.view(batch_size, -1, num_points)
        
        x1 = F.adaptive_max_pool1d(x, 1).view(batch_size, -1)
        x2 = F.adaptive_avg_pool1d(x, 1).view(batch_size, -1)
        x = torch.cat((x1, x2), 1)
        
        x = F.leaky_relu(self.bn1(self.linear1(x)), negative_slope=self.args.negative_slope)
        x = self.dp1(x)
        x = F.leaky_relu(self.bn2(self.linear2(x)), negative_slope=self.args.negative_slope)
        x = self.dp2(x)
        x = self.linear3(x)

        # without max pool
        # inv_x = x.reshape(batch_size, -1)    
        # x = self.fc1(inv_x)                                               
        # x = self.relu(x)
        # x = self.dropout(x)
        # x = self.fc_out(x)
        
        # return x, inv_feat
        return x