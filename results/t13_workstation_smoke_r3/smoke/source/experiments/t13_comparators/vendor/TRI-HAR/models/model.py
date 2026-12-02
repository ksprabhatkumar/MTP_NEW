import os
import torch
import torch.nn as nn
from torch import optim
import yaml

from .baseline import Baseline, Baseline_Attn
from .baseline_locwise import (
    DeepConvLSTM_LocWise,
    MC_CNN_LocWise,
    MLP_HAR_LocWise,
    SA_HAR_LocWise,
    TinyHAR_LocWise,
)
from .vnn_mlp import VNN_MLP
from .sa_har import SA_HAR
from .deepconvlstm import DeepConvLSTM
from .deepconvlstm_attn import DeepConvLSTM_ATTN
from .vn_baseline_attn import VN_Baseline_Attn, VN_Inv_Baseline_Attn
from .vn_sa_har import VN_With_SA_HAR
from .vn_dgcnn import VNDGCNN, VNDGCNN_LSTM, VNDGCNN_LSTM_ATTN
from .vn_dgcnn_attn import VNDGCNN_ATTN
from .dgcnn import DGCNN
from .tri_har import TRI_HAR
from .tri_har_locwise import TRI_HAR_LocWise
from .mlp_har import MLP_HAR
from .vn_mlphar import VN_MLP_HAR
from .mc_cnn import MC_CNN
from .tf_tri_har import TFV_DGCNN
from .TinyHAR import TinyHAR_Model
# from .eq_deepconvlstm import EqDeepConvLSTM

class Model(object):
    def __init__(self, args):
        self.args = args

        self.device = self.acquire_device()

        self.optimizer_dict = {"Adam":optim.Adam}
        self.criterion_dict = {"MSE":nn.MSELoss, "CrossEntropy":nn.CrossEntropyLoss(reduction="mean")}

        self.model  = self.build_model().to(self.device)

    def acquire_device(self):
        if self.args.use_gpu:
            os.environ["CUDA_VISIBLE_DEVICES"] = str(self.args.gpu) if not self.args.use_multi_gpu else self.args.devices
            device = torch.device('cuda:{}'.format(self.args.gpu))
            print('Device: GPU, cuda:{}'.format(self.args.gpu))
        else:
            device = torch.device('cpu')
            print('Device: CPU')
        return device
    
    def build_model(self):
        model = model_builder(self.args)
        return model.double()

    def select_optimizer(self):
        if self.args.optimizer not in self.optimizer_dict.keys():
            raise NotImplementedError
        
        model_optim = self.optimizer_dict[self.args.optimizer](self.model.parameters(), lr=self.args.learning_rate)
        return model_optim
    
    def select_criterion(self):
        if self.args.criterion not in self.criterion_dict.keys():
            raise NotImplementedError
        
        criterion = self.criterion_dict[self.args.criterion]
        return criterion
    
    def forward(self, x):
        return self.model(x)
    

class model_builder(nn.Module):
    def __init__(self, args, input_f_channel=None):
        super(model_builder, self).__init__()
        self.activation_fn_dict = {"relu":nn.ReLU, 
                                   "leakyrelu":nn.LeakyReLU, 
                                   #"vnleakyrelu":VLeakyReLU
                                   }
        # config_file = open('./configs/model.yaml', mode='r')
        # config = yaml.load(config_file, Loader=yaml.FullLoader)[args.model_name]
        with open('./configs/model.yaml', mode='r') as config_file:
            configs = yaml.load(config_file, Loader=yaml.FullLoader)

            base_model_name = args.model_name[:-len("_locwise")] if args.model_name.endswith("_locwise") else args.model_name
            config = configs.get(args.model_name)
            if config is None:
                config = configs.get(base_model_name)

        if input_f_channel is None:
            f_in = args.f_in
        else:
            f_in = input_f_channel

        self.num_pos = args.num_pos
        self.num_sensor = args.num_sensor
    
        # input shape for all models: (B, f_in, L, D) ; f_in = 1
        input_shape = [args.batch_size, f_in, args.input_length, 3*int(self.num_pos*self.num_sensor)]
        print(f"Input Size: {input_shape}")

        if args.shape == 1:
            input_dim = self.num_pos * self.num_sensor
            adjusted_length = args.input_length

        elif args.shape == 2:
            input_dim = 1 
            adjusted_length = args.input_length*self.num_pos * self.num_sensor

        elif args.shape == 3:
            input_dim = self.num_pos
            adjusted_length = args.input_length*self.num_sensor

        elif args.shape == 4:
            input_dim = self.num_sensor
            adjusted_length = args.input_length*self.num_pos

        vn_input_shape = [args.batch_size, input_dim, 3, adjusted_length]

        if args.model_name == "sa_har":
            self.model = SA_HAR(input_shape,
                                args.num_classes,
                                config
                                )
            print(f"Model: sa_har")

        elif args.model_name == "sa_har_locwise":
            self.model = SA_HAR_LocWise(input_shape,
                                        args.num_classes,
                                        config,
                                        args
                                        )
            print(f"Model: sa_har_locwise")

        elif args.model_name == "mlphar":
            self.model = MLP_HAR(input_shape, args)
            print(f"Model: mlphar")

        elif args.model_name == "mlphar_locwise":
            self.model = MLP_HAR_LocWise(input_shape, args)
            print(f"Model: mlphar_locwise")
        
        elif args.model_name == "vn_mlphar":
            self.model = VN_MLP_HAR(vn_input_shape, args)
            print(f"Model: vn_mlphar")
        
        elif args.model_name == "vn_sa_har":
            self.model = VN_With_SA_HAR(input_shape,
                                        args.num_classes,
                                        self.num_pos,
                                        self.num_sensor,
                                        args.shape,
                                        config)
                                   
            print(f"Model: vn_sa_har")

        elif args.model_name == "deepconvlstm":
            self.model = DeepConvLSTM(input_shape,
                                      args.num_classes,
                                      config
                                      )
            print(f"Model: deepconvlstm")

        elif args.model_name == "deepconvlstm_locwise":
            self.model = DeepConvLSTM_LocWise(input_shape,
                                              args.num_classes,
                                              config,
                                              args
                                              )
            print(f"Model: deepconvlstm_locwise")
        
        elif args.model_name == "deepconvlstm_attn":
            self.model = DeepConvLSTM_ATTN(input_shape, 
                                           args.num_classes,
                                           config
                                           )
            print(f"Model: deepconvlstm_attn")

        # elif args.model_name == "eq_deepconvlstm":
        #     self.model = EqDeepConvLSTM(input_shape,
        #                                 args.num_classes,
        #                                 config)
        #     print(f"Model: eq_deepconvlstm")
        
        elif args.model_name =="baseline_attn":
            self.model = Baseline_Attn(input_shape,
                                       args.num_classes,
                                       config["nb_units"],
                                       self.activation_fn_dict[args.activation_fn]
                                      )
            print("Model: baseline_attn")
        
        elif args.model_name == "vn_baseline_attn":
            self.model = VN_Baseline_Attn(input_shape,
                                          args.num_classes,
                                          config["nb_units"],
                                          config["activation_fn"]
                                          )
            print("Model: vn_baseline_attn")

        elif args.model_name == "vn_inv_baseline_attn":
            self.model = VN_Inv_Baseline_Attn(input_shape,
                                          args.num_classes,
                                          config["nb_units"],
                                          )
            print("Model: vn_inv_baseline_attn")

        elif args.model_name == "vn_dgcnn":
            self.model = VNDGCNN(vn_input_shape,
                                 args.num_classes,
                                 self.num_pos,
                                 self.num_sensor,
                                 args.shape,
                                 args.num_neighbors,
                                 config["f_in"],
                                 config["f_out"]
                                 )
            print("Model: vn_dgcnn")
            print(f"VN Input Size: {vn_input_shape}")

        elif args.model_name == "vn_dgcnn_attn":
            self.model = VNDGCNN_ATTN(vn_input_shape,
                                 args.num_classes,
                                 self.num_pos,
                                 self.num_sensor,
                                 args.shape,
                                 args.num_neighbors,
                                 config["f_in"],
                                 config["f_out"]
                                 )
            print("Model: vn_dgcnn_attn")
            print(f"VN Input Size: {vn_input_shape}")

        elif args.model_name == "vn_dgcnn_lstm":
            self.model = VNDGCNN_LSTM(vn_input_shape,
                                 args.num_classes,
                                 self.num_pos,
                                 self.num_sensor,
                                 args.shape,
                                 config
                                 )
            print("Model: vn_dgcnn_lstm")
            print(f"VN Input Size: {vn_input_shape}")

        elif args.model_name == "vn_dgcnn_lstm_attn":
            self.model = VNDGCNN_LSTM_ATTN(vn_input_shape,
                                 args.num_classes,
                                 self.num_pos,
                                 self.num_sensor,
                                 args.shape,
                                 config
                                 )
            print("Model: vn_dgcnn_lstm_attn")
            print(f"VN Input Size: {vn_input_shape}")

        elif args.model_name == "tri-har":
            self.model = TRI_HAR(args, args.num_classes)
                                #  args.num_classes,
                                #  self.num_pos,
                                #  self.num_sensor,
                                #  args.shape,
                                #  args.num_neighbors,
                                #  config["f_in"],
                                #  config["f_out"]
                                 
            print("Model: tri-har")
            print(f"TRI-HAR Input Size: {vn_input_shape}")

        elif args.model_name == "tri-har_locwise":
            self.model = TRI_HAR_LocWise(args, args.num_classes)
            print("Model: tri-har_locwise")
            print(f"TRI-HAR Input Size: {vn_input_shape}")


        elif args.model_name == "dgcnn":
            self.model = DGCNN(vn_input_shape,
                               args.num_neighbors,
                               args.num_classes,
                               self.num_pos,
                               self.num_sensor,
                               args.shape,
                               config
                               )
            print("Model: dgcnn")

        elif args.model_name =="mc_cnn":
            self.model = MC_CNN(input_shape, args.num_classes)
            print("Model: mc_cnn")

        elif args.model_name =="mc_cnn_locwise":
            self.model = MC_CNN_LocWise(input_shape, args.num_classes, args)
            print("Model: mc_cnn_locwise")

        # elif args.model_name == "baseline":
        #     self.model = Baseline(int(args.input_length * args.c_in),
        #                         args.num_classes,
        #                         self.activation_fn_dict[args.activation_fn]
        #                         )

        #     print("Model: baseline")

        # elif args.model_name == "vnn_mlp":
        #     self.model = VNN_MLP(args.batch_size, args.input_length, args.c_in, args.num_classes)

        #     print("Model: vnn_mlp")

        elif args.model_name =="tfv_dgcnn":
            self.model = TFV_DGCNN(args, args.num_classes, vn_input_shape)
            print("Model: tfv_dgcnn")

        elif args.model_name == "tinyhar":
            self.model = TinyHAR_Model(input_shape, args.num_classes)
            print("Model: tinyhar")

        elif args.model_name == "tinyhar_locwise":
            self.model = TinyHAR_LocWise(input_shape, args.num_classes, args)
            print("Model: tinyhar_locwise")

        # elif args.model_name == "baseline":
        #     self.model = Baseline(int(args.input_length * args.c_in),
        #                         args.num_classes,
        #                         self.activation_fn_dict[args.activation_fn]
        #                         )

        #     print("Model: baseline")

        # elif args.model_name == "vnn_mlp":
        #     self.model = VNN_MLP(args.batch_size, args.input_length, args.c_in, args.num_classes)

        #     print("Model: vnn_mlp")
        
        else:
            raise NotImplementedError
    
        print(f"Model: {args.model_name}")

    def forward(self, x):
        y = self.model(x)
        return y
