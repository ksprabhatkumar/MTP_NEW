import torch
import torch.nn as nn

from models.vn_mlp import VN_Data_Embedding_Module, VN_Mixer_Module, VNStdFeature_Temp
from models.vn_layers import VNStdFeature, VNLinearLeakyReLU
from utils import dim_reshape

class VN_MLP_HAR(nn.Module):
    def __init__(self, vn_input_shape, args): 
        super().__init__()
        self.time_length = vn_input_shape[3]
        self.num_channels = vn_input_shape[1]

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

        self.VN_Data_Embedding_Module = VN_Data_Embedding_Module(self.time_length, self.tau, self.d, self.num_channels)
        self.mixers = [VN_Mixer_Module(self.time_length, self.num_channels, self.tau, self.d, self.sigma) 
                           for _ in range(self.num_layers)]
        self.VN_Mixer_List = nn.ModuleList(self.mixers)

        # on temp dim
        # self.std_feature = VNStdFeature(self.T*self.d*4, dim=4, normalize_frame=False)

        # self.linear1 = nn.Linear(self.T*self.d*4, self.d)
        # self.relu = nn.ReLU()
        # self.linear2 = nn.Linear(self.num_channels*self.d*3, self.num_classes)

        # on channel dim
        # self.std_feature = VNStdFeature(self.num_channels*2, dim=4, normalize_frame=False)

        # self.linear1 = nn.Linear(self.num_channels*6, self.num_channels)
        # self.relu = nn.ReLU()
        # self.linear2 = nn.Linear(self.num_channels*self.d*2*self.T, self.num_classes)

        # on chnl*temp dim
        self.std_feature = VNLinearLeakyReLU(self.T*self.d*2*self.num_channels, 3)
        # self.std_feature = VNStdFeature(self.T*self.d*2*self.num_channels, dim=3, normalize_frame=False)
        self.linear_out1 = nn.Linear(self.T*self.d*2, self.d)
        self.relu_out = nn.ReLU()
        self.linear_out2 = nn.Linear(3*self.d*self.num_channels, self.num_classes)


    def forward(self, x):
        B = x.size(0)
        x = dim_reshape(x, 
                        self.num_pos, 
                        self.num_sensor, 
                        self.reshape_axis)                      # (B, C*V, 3, L) (ex)                

        x = x.permute(0, 3, 1, 2).contiguous()                  # [B, L, C, 3]
        x = self.VN_Data_Embedding_Module(x)                    # [B, 2d, T, C, 3]

        for mixer in self.VN_Mixer_List:
            x = mixer(x)                                        # [B, 2d, T, C, 3]

        # x = x.view(B, self.T*self.d*2, self.num_channels, 3)    # [B, 2dT, C, 3]

        # on temp dim
        # x_mean = x.mean(dim=2, keepdim=True).expand(x.size())  
        # x_mean_concat = torch.cat((x, x_mean), 1)               # [B, 4dT, C, 3]

        # on channel dim
        # x_mean = x.mean(dim=1, keepdim=True).expand(x.size())  
        # x_mean_concat = torch.cat((x, x_mean), 2)                       # [B, 2dT, 2*C, 3]
        # x_mean_concat = x_mean_concat.permute(0, 2, 3, 1).contiguous()  # [B, 2*C, 3, 2dT]

        # 4dT from Temp
        # x, _ = self.std_feature(x_mean_concat)
        

        # temp
        # x = x.permute(0,2,3,1).contiguous()                     # [B, 2C, 3, 2dT]

        #chnl
        # x = x.view(B, self.num_channels*6, -1).transpose(1,-1)  # [B, 2dT, 6C]
        # x = self.relu(self.linear1(x))                          # [B, 2dT, C]

        # x = x.view(B, self.num_channels*self.d*2*self.T)               # [B, 2dTC]
        # out = self.linear2(x) 

        # on temp*chnl dim
        x = x.view(B, self.T*self.d*2*self.num_channels, 3)             # [B, 2dTC, 3]
        z0 = self.std_feature(x)                                        # [B, dTC, 3]
        x_std = torch.einsum('bij,bkj->bik', x, z0)                     # [B, 2dTC, 3]

        x_std = x_std.view(B, self.T*self.d*2, self.num_channels*3).transpose(1,-1)
        x = self.relu_out(self.linear_out1(x_std))                      # [B, C, d]
        x = x.view(B, -1)
        out = self.linear_out2(x)


        return out
