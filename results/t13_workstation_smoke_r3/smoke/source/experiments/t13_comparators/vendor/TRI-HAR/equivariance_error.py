import os
from dotmap import DotMap
import numpy as np
import random
import yaml
import torch
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, f1_score
import torch.nn as nn
from einops import rearrange


from dataloaders.dataloader_PAMAP_har import PAMAP2_HAR_DATA
from dataloaders.dataloader import get_data
from models.vn_dgcnn import VNDGCNNEncoder
from models.vn_attn import VNEncoderLayer, VNEncoder, VNAttentionLayer, VNAttention
from models.vn_inv_attn import VNInvAttentionWithContext
from models.vn_layers import VNLinear, VNLeakyReLU
from models.sa_har import SA_HAR
from models.vn_mlp import VN_Data_Embedding_Module, VN_Modality_Mixing_Block

from train.rotation import Rotate, apply_rotation
from utils import dim_reshape, dim_reshape_undo

def get_error(output_rotated, output_from_rot):
    delta = output_rotated - output_from_rot
    numerator = torch.norm(delta)
    denom = torch.norm(output_rotated)
    rel_error = numerator / denom

    error_mean = torch.mean(delta)

    print(f"Relative Error: {rel_error}")
    # print(f"Mean: {error_mean}")
    
    return rel_error.cpu().detach().numpy()

def random_rotation_matrix():
    theta = torch.rand(3) * 2 * torch.pi
    R_x = torch.tensor([[1, 0, 0],
                        [0, torch.cos(theta[0]), -torch.sin(theta[0])],
                        [0, torch.sin(theta[0]), torch.cos(theta[0])]], device=device)
    R_y = torch.tensor([[torch.cos(theta[1]), 0, torch.sin(theta[1])],
                        [0, 1, 0],
                        [-torch.sin(theta[1]), 0, torch.cos(theta[1])]], device=device)
    R_z = torch.tensor([[torch.cos(theta[2]), -torch.sin(theta[2]), 0],
                        [torch.sin(theta[2]), torch.cos(theta[2]), 0],
                        [0, 0, 1]], device=device)
                        
    rot_mat = R_z @ R_y @ R_x
    return rot_mat.double()

class VN_T_Encoder(nn.Module):
    def __init__(self, nb_units):
        super().__init__()

        self.nb_units = nb_units

        self.fc1 = VNLinear(1, self.nb_units)
        # self.vn_act = VNLeakyReLU(self.nb_units, share_nonlinearity=False, negative_slope=0.0)

        # Self-Attention Encoder
        self.VNEncoder1 = VNEncoder(d_model = self.nb_units, n_heads=4 , d_ff = self.nb_units*4, share_nonlinearity=False, negative_slope=0.0)
        self.VNEncoder2 = VNEncoder(d_model = self.nb_units, n_heads=4 , d_ff = self.nb_units*4, share_nonlinearity=False, negative_slope=0.0)

    def forward(self, x):
        x = self.fc1(x)
        # x = self.vn_act(x)

        x = self.VNEncoder1(x)
        # x = self.VNEncoder2(x)

        return x
    
if __name__ == '__main__': 
    config_file = open('configs/data.yaml', mode='r')
    config = yaml.load(config_file, Loader=yaml.FullLoader)

    args = DotMap()
    args.data_name = "pamap2"
    config = config[args.data_name]

    args.data_path = os.path.join("datasets", config['filename'])

    window_seconds = config["window_seconds"]
    args.windowsize = int(window_seconds * config["sampling_freq"])
    args.sampling_freq = config["sampling_freq"]
    args.exp_mode = "LOCV"
    args.seed = 10
    args.batch_size= 32

    # Gravity Filtering
    args.filtering = True
    # Freq Range
    args.freq1 = 0.001
    args.freq2 = 25.0

    # Position and Sensor Type Filtering

    args.reshape_axis = 1
    args.pos_select = None
    args.sensor_select = ["acc", "gyro"]    

    args.num_pos = 3 if not args.pos_select else len(args.pos_select)
    args.num_sensor = 2 if not args.sensor_select else len(args.sensor_select)
    
    # Normalization Type
    args.datanorm_type = "standardization"

    # Preprocessed Data Save Path
    args.pkl_save_path = os.path.join("datasets", args.data_name, f"window_size_{args.windowsize}")

    # Train Valid Split Ratio
    args.train_vali_quote = 0.90


    # VN_DGCNN
    args.k = 20 # num_neighbors


    dataset = PAMAP2_HAR_DATA(args)

    k = 5

    if args.reshape_axis == 1:
        input_dim = args.num_pos * args.num_sensor

    elif args.reshape_axis == 2:
        input_dim = 1 

    elif args.reshape_axis == 3:
        input_dim = args.num_pos

    elif args.reshape_axis == 4:
        input_dim = args.num_sensor

    output_dim = 341
    device = "cuda:0"

    vn_mlp = VN_Data_Embedding_Module(time_length = 168, tau=21, d=6, num_channels=6).to(device).double()

    vn_mlp_c = VN_Modality_Mixing_Block(time_length = 168, tau=21, d=6, sigma=0.5, num_channels=6).to(device).double()

    dg_encoder = VNDGCNNEncoder(num_neighbors=k, 
                            dims = [input_dim, 21, 21, 42, 85, output_dim]).to(device).double()
    
    t_encoder = VN_T_Encoder(nb_units=120).to(device).double()

    test_encoder = VNInvAttentionWithContext(120).to(device).double()


    config_file = open('./configs/model.yaml', mode='r')
    config = yaml.load(config_file, Loader=yaml.FullLoader)["sa_har"]

    sa_har_model = SA_HAR([args.batch_size, 1, 168, 3], 12, config)
    
    rel_error_list = []

    for test_sub in range(1,9):
        # updates the test subject for cross validation
        dataset.update_train_val_test_keys()
        print(f"Test Subject: {dataset.index_of_cv}")

        train_loader = get_data(dataset, args.batch_size, exp_mode=args.exp_mode, flag = "train")
        # valid_loader = get_data(dataset, args.batch_size, flag = "valid")
        # test_loader = get_data(dataset, args.batch_size, flag = "test") 

        rel_error_sub = []
        
        for batch_x1, _ in train_loader:
            batch_x1 = batch_x1.double().to(device)

            B, _, L, D = batch_x1.shape

            # Rotation R
            trot = Rotate(batch_x1.shape[0], 'z', device, torch.float64)

            ######
            batch_x1_rot = apply_rotation(batch_x1, trot, args.num_pos, args.num_sensor, args.reshape_axis)

            # f(Rx)
            batch_x1_rot_reshaped = dim_reshape(batch_x1_rot, args.num_pos, args.num_sensor, args.reshape_axis)   # (B, V, 3, L)
            # output_from_rot = dg_encoder(batch_x1_rot_reshaped)

            batch_x1_rot_reshaped = batch_x1_rot_reshaped.permute(0,3,1,2).contiguous() # [B, L, C, 3]
            batch_x1_rot_reshaped = batch_x1_rot_reshaped.reshape(32, 21, 8, 6, 3)

            output_from_rot = vn_mlp_c(batch_x1_rot_reshaped)                             # [B, 2d, T, C, 3], # [B, 2d, T, C, 3]


            # Rf(x)
            batch_x1_reshaped = dim_reshape(batch_x1, args.num_pos, args.num_sensor, args.reshape_axis)
            # dgcnn
            # output_from_reg = dg_encoder(batch_x1_reshaped)
            # output_rotated = trot.transform_points(output_from_reg)

            batch_x1_reshaped = batch_x1_reshaped.permute(0,3,1,2).contiguous()
            batch_x1_reshaped = batch_x1_reshaped.view(32, 21, 8, 6, 3)
            output_from_reg = vn_mlp_c(batch_x1_reshaped)

            output_from_reg = output_from_reg.permute(0,1,3,4,2).contiguous()           # [B, 2d, T, C, 3] -> [B, 2d, C, 3, T]
            output_rotated = trot.transform_points(output_from_reg).permute(0,1,4,2,3)  
            # output_rotated = torch.einsum('bij, bdtcj -> bdtci', trot.rotation, output_from_reg)


            ######
            
            # # # f(Rx)
            # V = D//3
            # batch_x1_reshaped = batch_x1.reshape(B, 1, L, V, 3).permute(0, 1, 3, 4, 2) 

            # B, C, V, _, L = batch_x1_reshaped.shape
            # batch_x1_reshaped = batch_x1_reshaped.reshape(B, V*C, 3, L)
    
            # batch_x1_rot = trot.transform_points(batch_x1_reshaped)

            # batch_x1_rot = batch_x1_rot.reshape(B, C, V, 3, L).permute(0, 1, 4, 2, 3) # (B, C, L, V, 3)  
            # batch_x1_rot = batch_x1_rot.reshape(B, C, L, V*3)                         # (B, C, L, D)

            ############
            # # Test: Rx * Rx = x*x
            # batch_x1_rot = batch_x1_rot.transpose(-1,-2)
            # batch_x1_rot, batch_x1_reshaped = map(lambda t: rearrange(t, 'b c v l -> b (c v) l'), (batch_x1_rot, batch_x1_reshaped))

            # rot_rot = torch.einsum("b c l, b c i -> b l i", batch_x1_rot, batch_x1_rot)
            # reg_reg = torch.einsum("b c l, b c i -> b l i", batch_x1_reshaped, batch_x1_reshaped)

            ###########

            ###########
            # # Test: computing norm
            # # # f(Rx)
            # batch_x1_reshaped = batch_x1_reshaped(batch_x1)     # B, C, V, 3, L

            # batch_x1_rot = trot.transform_points(batch_x1_reshaped)

            # out_from_rot = sa_har_model(batch_x1_rot)

        

            # Test unreshape
            # batch_x1_rot = vn_reshape(batch_x1_rot)     # (B, C, V, 3, L)
            # B, C, V, _, L = batch_x1_rot.shape
            # # batch_x1_rot = batch_x1_rot.transpose(2,3)
            # batch_x1_rot = batch_x1_rot.reshape(B, C, 3, L*V) # .transpose(2,3)
            
            # output_from_rot = dg_encoder(batch_x1_rot)

            # # R*f(x)
            # batch_x1_reshaped = batch_x1_reshaped.transpose(2,3)

            # output_from_reg = dg_encoder(batch_x1_reshaped.reshape(B, C, 3, L*V))
            # output_rotated = trot.transform_points(output_from_reg) 
            
            # Get Relative Error
            rel_error = get_error(output_rotated, output_from_rot)

            # rel_error = get_error(output_from_rot, output_from_reg)

            # rel_error = get_error(rot_rot, reg_reg)
            rel_error_sub.append(rel_error)

        rel_error_list.append(np.mean(rel_error_sub))

    print(rel_error_list)


             