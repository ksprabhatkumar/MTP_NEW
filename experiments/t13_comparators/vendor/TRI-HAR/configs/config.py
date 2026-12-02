import argparse
import os
import torch
import yaml

def str2bool(v):
    if isinstance(v, bool):
        return v
    if v.lower() in ('yes', 'true', 't', 'y', '1'):
        return True
    elif v.lower() in ('no', 'false', 'f', 'n', '0'):
        return False
    else:
        raise argparse.ArgumentTypeError('Boolean value expected.')

def get_args():
    parser = argparse.ArgumentParser(description='Rotation-Invariant HAR Classification using Vector Neuron Network')
    parser.add_argument('-d', '--data_name', default='pamap2', type=str, help='Name of the Dataset',
                        choices=['oppo', 'pamap2', 'skodar', 'uschad', 'realdisp', 'dsads'])
    parser.add_argument(
        '--oppo_shoe_frame',
        default='body_only',
        type=str,
        choices=['body_only', 'nav_only', 'body_and_nav'],
        help=(
            "Opportunity shoe-frame selection. "
            "'body_only' drops navigation-frame shoe streams and yields 7 equal-width locations; "
            "'nav_only' drops body-frame shoe streams and yields 7 equal-width locations; "
            "'body_and_nav' keeps the previous body+navigation shoe layout with 9 locations."
        ),
    )

    parser.add_argument('-m', '--model_name', default='deepconvlstm', type=str, help="Name of the Model") 
    '''
    Available Models: deepconvlstm_attn,
                      deepconvlstm,
                      sa_har,
                      vn_sa_har
    '''
    parser.add_argument('-g', '--gpu', default=0, type=int, help="gpu index number")
    parser.add_argument('-b', '--batch_size', default=128, type=int, help="batch size")
    parser.add_argument('-f', '--filtering', default=False, type=str2bool, help='gravity filtering')
    parser.add_argument(
        '--datanorm_scope',
        default='triaxial_scalar',
        type=str,
        choices=['channel', 'channel_wise', 'triaxial_scalar'],
        help=(
            "Normalization statistic scope. "
            "'channel'/'channel_wise' keeps one statistic per sensor axis column; "
            "'triaxial_scalar' applies no offset and one shared scale across each complete xyz stream."
        ),
    )
    
    parser.add_argument('-n', '--train', default=True,  type=str2bool, help="perform training")
    parser.add_argument('-t', '--test', default=True, type=str2bool, help='perform testing')
    parser.add_argument('-p', '--test_path', default="", type=str, help="folder path of the testing model - require only when args.train is False and args.test True")
    parser.add_argument(
        '--save_path',
        default="",
        type=str,
        help=(
            "Optional experiment directory. When training, use this instead of creating "
            "a new timestamped folder; when testing only, this can be used instead of --test_path."
        ),
    )
    parser.add_argument(
        '--cv_start_fold',
        default=1,
        type=int,
        help='1-based CV fold/test-subject group to start from.',
    )
    parser.add_argument(
        '--cv_end_fold',
        default=None,
        type=int,
        help='1-based CV fold/test-subject group to end at, inclusive. Defaults to the last fold.',
    )

    parser.add_argument('--train_rot', type=str, default='aligned', help='Rotation augmentation to input data in training [default: aligned]',
                        choices=['aligned', 'x', 'y', 'z', 'so3'])
    parser.add_argument('--train_rot_group', type=str, default='sample',
                        help='How to share random rotations during training [default: sample]',
                        choices=['sample', 'location'])
    parser.add_argument('--test_rot', type=str, default='aligned', help='Rotation augmentation to input data in testing [default: aligned]',
                        choices=['aligned', 'x', 'y', 'z', 'so3'])
    parser.add_argument('--test_rot_group', type=str, default='class',
                        help='How to share random rotations during testing [default: class]',
                        choices=['class', 'sample', 'location'])
    parser.add_argument('--test_rot_fixed', default=False, type=str2bool,
                        help='Reuse the same sampled test rotations for every batch during testing [default: False]')
    parser.add_argument('-s', '--shape', default=1, type=int, choices=range(1, 5), help="reshaping method index number")

    parser.add_argument('-k', '--num_neighbors', default=5, type=int, help="number of neighrbors for dgcnn variants")
    parser.add_argument('-i', '--psi_scale_type', default=3, type=int)
    parser.add_argument('--in_dim', default=128, type=int, help='start hidden dimension of TRI-HAR and TFN-DGCNN variants')
    parser.add_argument(
        '--location_groups',
        default=None,
        type=str,
        help=(
            "Optional grouping for location-wise models. "
            "Provide a Python-style nested list over triaxial stream indices or raw xyz channel indices."
        ),
    )
    parser.add_argument(
        '--location_fusion',
        default='concat',
        type=str,
        choices=['concat', 'bottleneck_concat', 'mean_max'],
        help='Fusion applied after per-location branch features are formed.',
    )
    parser.add_argument(
        '--location_bottleneck_dim',
        default=256,
        type=int,
        help='Shared per-location bottleneck dimension used by bottleneck_concat fusion.',
    )


    # MLP-HAR
    '''
    num_sliding_windows must be divisible by tau
    '''
    parser.add_argument('--tau', type=int)
    parser.add_argument('--sigma', default=0.5, type=float)
    parser.add_argument('--mlp_har_dim', default=8, type=int)
    parser.add_argument('--num_layers_mlphar', default=2, type=int)

    args = parser.parse_args()
    # MLP-HAR temporal patch length. Choose tau so windowsize / tau stays
    # comparable to OPPO where possible, while still dividing windowsize.
    df_tau ={
        "oppo": 10,
        "pamap2": 56,
        "uschad": 11,
        "realdisp": 40,
        "dsads": 25
    }

    # 5s
    # df_tau ={
    #     "oppo": 25,
    #     "pamap2": 21,
    #     "uschad": 15,
    #     "realdisp": 20
    # }

    if args.tau is None:
        args.tau = df_tau[args.data_name]


    config_file = open('configs/data.yaml', mode='r')
    config = yaml.load(config_file, Loader=yaml.FullLoader)
    config = config[args.data_name]

    args.data_path = os.path.join("datasets", config['filename'])
    args.to_save_path = "saved"


    args.use_gpu = True if torch.cuda.is_available() else False
    args.use_multi_gpu = True
    args.devices = "0,1,2" # available gpus # ,3,4,5,6,7

    args.optimizer = "Adam"
    args.criterion = "CrossEntropy"
    args.exp_mode = "LOCV" # SOCV for skodar
    args.datanorm_type = "standardization"
    args.activation_fn = "relu"

    # training settings
    args.train_epochs = 300
    args.learning_rate = 0.001 # 0.0001
    args.learning_rate_adapter = False
    args.learning_rate_patience = 7
    args.learning_rate_factor = 0.1
    args.early_stop_patience = 20
    args.shuffle = True
    args.drop_last = False
    args.train_vali_quote = 0.90
    args.weighted_sampler = False

    args.f_in = 1 # input filter channel size


    window_seconds = config["window_seconds"]
    args.windowsize = int(window_seconds * config["sampling_freq"])
    args.input_length = args.windowsize
    args.sampling_freq = config["sampling_freq"]
    args.num_classes = config["num_classes"]
    args.filter_scaling_factor = 1
    args.pos_select = None # ["hand", "chest", "ankle"]
    args.sensor_select = ["acc", "gyro"]  
    if args.data_name == 'oppo': 
        args.sensor_select.append('angvel')
    # args.sensor_select = None
    if args.data_name == "skodar":
        args.sensor_select = None
        args.exp_mode = "SOCV"
        print(f"sensor_select set to {args.sensor_select} since using skodar dataset")
        print(f"exp_mode set to {args.exp_mode} since using skodar dataset")

    args.seed = 10
    # args.filtering = True # True

    # freq1 = {"pamap2": 0.0004, # 0.001
    #          "oppo": 0.0002,
    #          "uschad": 0.002,
    #          "realdisp":0.0002} # 0.0015

    # freq1 = {"pamap2": 0.001, # 0.001
    #          "oppo": 0.001,
    #          "uschad": 0.001, #0.4     
    #          "realdisp":0.001} # 0.0003
    
    args.freq1 = 0.001 # freq1[args.data_name]
    args.freq2 = 25.0

    # reshape exp
    args.num_pos = config["num_pos"] if not args.pos_select else len(args.pos_select)
    args.num_sensor = config["num_sensor"] if not args.sensor_select else len([x for x in args.sensor_select if x != "angvel"])
    if args.data_name == "oppo" and args.sensor_select is not None and args.pos_select is None:
        args.num_pos = 9 if args.oppo_shoe_frame == "body_and_nav" else 7
    args.c_in = 3 * args.num_pos * args.num_sensor


    # Test Variations
    # all sensors
    # 1.(B, V, 3, L)
    # 2.(B, 1, 3, L*V)
    # 3.(B, P, 3, L*S)
    # 4.(B, S, 3, L*P)

    
    # only sensor type 
    # (B, 1, 3, L*S)
    # (B, S, 3, L)

    args.drop_transition = False

    ## saved pickle file paths - data preprocessing
    # 1) preprocessed data x and y for all subject
    # 2) window indices 
    # args.pkl_save_path = os.path.join("datasets", args.data_name, f"window_size_{args.windowsize}")

    args.conf_mat = False #

    # tri-har
    args.negative_slope = 0.2
    args.rot_order = '1-2' # '0-2' 
    args.rot_type = 'custom'
    # args.psi_scale_type = 2

    return args
