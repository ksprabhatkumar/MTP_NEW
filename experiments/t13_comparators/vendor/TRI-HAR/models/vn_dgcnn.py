import torch
import torch.nn as nn
import torch.nn.functional as F


from models.vn_layers import VNLinearLeakyReLU, VNStdFeature
from utils import dim_reshape
from .mlp import to_fft_real_img

def knn(x, k):
    inner = -2*torch.matmul(x.transpose(2, 1), x)        # (B, L, L)
    xx = torch.sum(x**2, dim=1, keepdim=True)
    pairwise_distance = -xx - inner - xx.transpose(2, 1) # (B, L, L)
 
    idx = pairwise_distance.topk(k=k, dim=-1)[1]         # (B, L, k)
    return idx

def get_graph_feature(x, k=20):
    batch_size = x.shape[0]
    num_pts = x.shape[3]

    x = x.view(batch_size, -1, num_pts)

    idx = knn(x, k=k)
    idx_base = torch.arange(0, batch_size, device=idx.device).unsqueeze(1).unsqueeze(2) * num_pts
    idx = idx + idx_base
    idx = idx.view(-1)

    num_dims = x.shape[1] // 3

    x = x.transpose(2, 1).contiguous()
    feature = x.view(batch_size*num_pts, -1)[idx]
    feature = feature.view(batch_size, num_pts, k, num_dims, 3)
    x = x.view(batch_size, num_pts, 1, num_dims, 3).repeat(1, 1, k, 1, 1)

    feature = torch.cat((feature-x, x), dim=3).permute(0, 3, 4, 1, 2).contiguous()

    return feature

class VNDGCNNEncoder(nn.Module):
    def __init__(self, num_neighbors, dims=[1, 21, 21, 42, 85, 341], use_bn=False):
        super().__init__()

        self.num_neighbors = num_neighbors
        self.dims = dims

        layers = []

        for dim_in, dim_out in zip(dims[:-2], dims[1:-1]):
            layers += [VNLinearLeakyReLU(2 * dim_in, dim_out, batch_norm=use_bn, dim=5)]

        layers += [VNLinearLeakyReLU(sum(dims[1:-1]), dims[-1], batch_norm=use_bn, dim=4, share_nonlinearity=True)]

        self.layers = nn.ModuleList(layers)

    def forward(self, x):
        '''
        input shape: (B, 1, 3, L)
        '''
        x_list = []

        for layer in self.layers[:-1]:
            x = get_graph_feature(x, k=self.num_neighbors)
            x = layer(x)
            x = x.mean(dim=-1)

            x_list += [x]

        x = torch.cat(x_list, dim=1)

        x = self.layers[-1](x)

        return x


class VNDGCNN(nn.Module):
    def __init__(self, 
                 input_shape, 
                 nb_classes, 
                 num_pos, 
                 num_sensor, 
                 reshape_axis, 
                 num_neighbors, 
                 f_in,
                 f_out):
        super().__init__()
        # input_shape: (B, D, 3, L)

        # 1. (B, 2*f_out, 3, L)
        
        # 2. (B, 1, 3, L*V)

        # 3. (B, P, 3, L*S)

        # 4. (B, S, 3, L*P)
        self.time_length = input_shape[3]

        self.num_neighbors = num_neighbors

        self.num_pos = num_pos
        self.num_sensor = num_sensor
        self.reshape_axis = reshape_axis

        self.f_in = f_in
        self.f_out = f_out

        self.VNDGCNNEncoder = VNDGCNNEncoder(self.num_neighbors, 
                                             dims=[input_shape[1], 
                                                   self.f_in,
                                                   self.f_in,
                                                   2*self.f_in,
                                                   4*self.f_in,
                                                   self.f_out
                                                   ]
                                            #  dims=[input_shape[1], 21, 21, 42, 85, 341,self.f_out]
                                             ) # 1 to 2

        self.std_feature = VNStdFeature(2*self.f_out, dim=4, normalize_frame=False)

        self.linear1 = nn.Linear(4*self.f_out*3, 512) 
        # self.linear1 = nn.Linear(2*self.f_out*3*self.time_length, 512) 
        self.bn1 = nn.BatchNorm1d(512)
        self.dp1 = nn.Dropout(p=0.5)
        self.linear2 = nn.Linear(512, 256)
        self.bn2 = nn.BatchNorm1d(256)
        self.dp2 = nn.Dropout(p=0.5)
        self.linear3 = nn.Linear(256, nb_classes)

        # # no max pool
        # self.fc1 = nn.Linear(2*self.f_out*3*self.time_length, 4*nb_classes) 
 
        # self.relu = nn.ReLU()
        
        # self.dropout = nn.Dropout(p=0.2)

        # self.fc_out = nn.Linear(4*nb_classes, nb_classes)     


    def forward(self, x):                                                 # (B, 1, L, 3*V)
        B = x.shape[0]

        # Reshape
        x = dim_reshape(x, self.num_pos, self.num_sensor, self.reshape_axis) 
        
        # x =  to_fft_real_img(x, -1)                                              

        eq_x = self.VNDGCNNEncoder(x) # B, C, 3, L

        eq_x_mean = eq_x.mean(dim=-1, keepdim=True).expand(eq_x.size()) # -1 => L
        eq_x_mean_concat = torch.cat((eq_x, eq_x_mean), 1)    # 1 => C           

        x, _ = self.std_feature(eq_x_mean_concat)                  
    
        # with max pool
        x = x.reshape(B, -1, self.time_length)          

        x1 = F.adaptive_max_pool1d(x, 1).view(B, -1)
        x2 = F.adaptive_avg_pool1d(x, 1).view(B, -1)
        x = torch.cat((x1, x2), 1)

        # leaky_relu
        x = F.leaky_relu(self.bn1(self.linear1(x)), negative_slope=0.2)
        x = self.dp1(x)
        x = F.leaky_relu(self.bn2(self.linear2(x)), negative_slope=0.2)
        x = self.dp2(x)
        out = self.linear3(x)
    
        # # without max pool
        # x = x.reshape(B, -1)    
        # x = self.fc1(x)                                               
        # x = self.relu(x)
        # x = self.dropout(x)
        # out = self.fc_out(x)
        
        return out

# TODO: config to args
class VNDGCNN_LSTM(nn.Module):
    def __init__(self, 
                 input_shape, 
                 nb_classes, 
                 num_pos, 
                 num_sensor, 
                 reshape_axis,
                 config):
        super().__init__()

        self.time_length = input_shape[3]
        self.nb_channels = num_pos * num_sensor

        self.num_neighbors = config["num_neighbors"]

        self.num_pos        = num_pos
        self.num_sensor     = num_sensor
        self.reshape_axis   = reshape_axis

        self.f_out = config["f_out"]

        self.nb_layers_lstm = config["nb_layers_lstm"]
        self.drop_prob      = config["drop_prob"]
        self.nb_units_lstm  = int(config["nb_units_lstm"])
        

        # VN DGCNN
        self.VNDGCNNEncoder = VNDGCNNEncoder(self.num_neighbors, dims=[input_shape[1], 
                                                                       input_shape[1],
                                                                       11, 11, 22, 44, self.f_out]) # 1 to 2

        # Invariant Layer
        self.std_feature = VNStdFeature(2*self.f_out, dim=4, normalize_frame=False)

        # LSTM Layers
        self.lstm_layers = []
        for i in range(self.nb_layers_lstm):
            if i == 0:
                self.lstm_layers.append(nn.LSTM(2*self.f_out*3, self.nb_units_lstm, batch_first =True))
            else:
                self.lstm_layers.append(nn.LSTM(self.nb_units_lstm, self.nb_units_lstm, batch_first =True))
        self.lstm_layers = nn.ModuleList(self.lstm_layers)

        # Linear Classifier        
        self.fc = nn.Linear(self.nb_units_lstm, nb_classes) # 4*nb_classes
        # self.relu = nn.ReLU()
        # self.dropout = nn.Dropout(p=0.2)
        # self.fc_out = nn.Linear(4*nb_classes, nb_classes)      

    def forward(self, x):                                                        # (B, 1, L, 3*V)
        B = x.shape[0]

        # Reshape
        x = dim_reshape(x, self.num_pos, self.num_sensor, self.reshape_axis)                                               

        eq_x = self.VNDGCNNEncoder(x)

        eq_x_mean = eq_x.mean(dim=-1, keepdim=True).expand(eq_x.size())
        eq_x_mean_concat = torch.cat((eq_x, eq_x_mean), 1)               

        inv_x, _ = self.std_feature(eq_x_mean_concat)                           # (B, 2*C, 3, L)    

        x = inv_x.permute(0, 3, 1, 2)                                           # (B, L, 2*C, 3)
        x = x.reshape(B, self.time_length, 2*self.f_out*3)

        for lstm_layer in self.lstm_layers:
            x, _ = lstm_layer(x)

        x = x[:, -1, :]

        x = self.fc(x)

        return x
                

class VNDGCNN_LSTM_ATTN(nn.Module):
    def __init__(self, 
                 input_shape, 
                 nb_classes, 
                 num_pos, 
                 num_sensor, 
                 reshape_axis,
                 config):
        super().__init__()

        self.time_length = input_shape[3]
        self.nb_channels = num_pos * num_sensor
        self.nb_classes = nb_classes

        self.num_neighbors = config["num_neighbors"]

        self.num_pos        = num_pos
        self.num_sensor     = num_sensor
        self.reshape_axis   = reshape_axis

        self.f_out = config["f_out"]

        self.nb_layers_lstm = config["nb_layers_lstm"]
        self.drop_prob      = config["drop_prob"]
        self.nb_units_lstm  = int(config["nb_units_lstm"])
        

        # VN DGCNN
        self.VNDGCNNEncoder = VNDGCNNEncoder(self.num_neighbors, dims=[input_shape[1], 11, 11, 22, 44, self.f_out]) # 1 to 2

        # Invariant Layer
        self.std_feature = VNStdFeature(2*self.f_out, dim=4, normalize_frame=False)

        # LSTM Layers
        self.lstm_layers = []
        for i in range(self.nb_layers_lstm):
            if i == 0:
                self.lstm_layers.append(nn.LSTM(2*self.f_out*3, self.nb_units_lstm, batch_first =True))
            else:
                self.lstm_layers.append(nn.LSTM(self.nb_units_lstm, self.nb_units_lstm, batch_first =True))
        self.lstm_layers = nn.ModuleList(self.lstm_layers)

        # attention
        self.linear_1 = nn.Linear(self.nb_units_lstm, self.nb_units_lstm)
        self.tanh = nn.Tanh()
        self.dropout_2 = nn.Dropout(0.2)
        self.linear_2 = nn.Linear(self.nb_units_lstm, 1, bias=False)

        # define classifier
        self.fc = nn.Linear(self.nb_units_lstm, self.nb_classes)


    def forward(self, x):                                                        # (B, 1, L, 3*V)
        B = x.shape[0]

        # Reshape
        x = dim_reshape(x, self.num_pos, self.num_sensor, self.reshape_axis)                                               

        eq_x = self.VNDGCNNEncoder(x)

        eq_x_mean = eq_x.mean(dim=-1, keepdim=True).expand(eq_x.size())
        eq_x_mean_concat = torch.cat((eq_x, eq_x_mean), 1)               

        inv_x, _ = self.std_feature(eq_x_mean_concat)                           # (B, 2*C, 3, L)    

        x = inv_x.permute(0, 3, 1, 2)                                           # (B, L, 2*C, 3)
        x = x.reshape(B, self.time_length, 2*self.f_out*3)

        for lstm_layer in self.lstm_layers:
            x, _ = lstm_layer(x)

        # attention 
        context = x[:, :-1, :]
        out = x[:, -1, :]

        uit = self.linear_1(context)
        uit = self.tanh(uit)
        uit = self.dropout_2(uit)
        ait = self.linear_2(uit)
        attn = torch.matmul(F.softmax(ait, dim=1).transpose(-1, -2),context).squeeze(-2)

        out = self.fc(out+attn)

        return out