import numpy as np
import random
import torch
import yaml
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import os
from mpl_toolkits.axes_grid1 import make_axes_locatable

def set_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)  # if you are using multi-GPU
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False # for reproducibility 
    random.seed(seed)
    np.random.seed(seed)

class EarlyStopping:
    """Early stops the training if f1 macro, or validation loss, doesn't improve after a given patience."""
    def __init__(self, metric="f1_macro", patience=7, verbose=False, delta=0):
        """
        Args:
            metric (str): metric used for early stopping - f1_macro or valid_loss
                            Default: "f1_macro"
            patience (int): How long to wait after last time validation loss improved.
                            Default: 7
            verbose (bool): If True, prints a message for each validation loss improvement. 
                            Default: False
            delta (float): Minimum change in the monitored quantity to qualify as an improvement.
                            Default: 0
            path (str): Path for the checkpoint to be saved to.
                            Default: 'checkpoint.pt'
  
        """
        self.patience = patience
        self.verbose = verbose
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.val_loss_min = np.inf
        self.f1_macro_max = -np.inf
        self.delta = delta
        self.metric = str(metric).lower()

    def __call__(self, val_loss, model, path, f_macro, f_weighted = None, log=None):

        if self.metric == "valid_loss":
            score = -val_loss
        elif self.metric == "f1_macro":
            score = f_macro

        if self.best_score is None:
            self.best_score = score
            self.save_checkpoint(val_loss, model, path, f_macro, f_weighted)

        elif score < self.best_score + self.delta:
            self.counter += 1

            print(f'EarlyStopping counter: {self.counter} out of {self.patience}')

            if self.counter >= self.patience:
                self.early_stop = True
        else:
            print("new best score!!!!")
            if log is not None:
                log.write("new best score!!!! Saving model ... \n")
                log.write("++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++ \n")
            self.best_score = score
            self.save_checkpoint(val_loss, model, path, f_macro, f_weighted)
            self.counter = 0

    def save_checkpoint(self, val_loss, model, path, f_macro, f_weighted = None):
        '''Saves model when validation loss decrease.'''
        if self.verbose:
            if self.metric == "valid_loss":
                print(f'Validation loss decreased ({self.val_loss_min:.6f} --> {val_loss:.6f}).  Saving model ...')
                self.val_loss_min = val_loss
            elif self.metric == "f1_macro":
                print(f'F1 Macro increased ({self.f1_macro_max:.6f} --> {f_macro:.6f}).  Saving model ...')
                self.f1_macro_max = f_macro

        torch.save(model.state_dict(), path+'/'+f'best_vali.pth')


class adjust_learning_rate_class:
    def __init__(self, args, verbose):
        self.patience = args.learning_rate_patience
        self.factor   = args.learning_rate_factor
        self.learning_rate = args.learning_rate
        self.args = args
        self.verbose = verbose
        self.val_loss_min = np.inf
        self.counter = 0
        self.best_score = None
    def __call__(self, optimizer, val_loss):
        # val_loss is a positive value, and smaller the better
        # bigger the score, the better
        score = -val_loss

        if self.best_score is None:
            self.best_score = score
            self.counter += 1
        elif score <= self.best_score :
            self.counter += 1
            if self.verbose:
                print(f'Learning rate adjusting counter: {self.counter} out of {self.patience}')
        else:
            if self.verbose:
                print("new best score!!!!")
            self.best_score = score
            self.counter = 0
            
        if self.counter == self.patience:
            self.learning_rate = self.learning_rate * self.factor
            for param_group in optimizer.param_groups:
                param_group['lr'] = self.learning_rate
                if self.verbose:
                    print('Updating learning rate to {}'.format(self.learning_rate))
            self.counter = 0

def get_location_fusion_name(args):
    fusion_name = getattr(args, "location_fusion", "concat")
    if fusion_name == "bottleneck_concat":
        fusion_name = "{}_bdim_{}".format(
            fusion_name,
            getattr(args, "location_bottleneck_dim", 256),
        )
    return fusion_name

def get_setting_name(args):
    # config_file = open('configs/model.yaml', mode='r')
    # config = yaml.load(config_file, Loader=yaml.FullLoader)[args.model_name]
    with open('./configs/model.yaml', mode='r') as config_file:
        configs = yaml.load(config_file, Loader=yaml.FullLoader)

        base_model_name = args.model_name[:-len("_locwise")] if args.model_name.endswith("_locwise") else args.model_name
        config = configs.get(args.model_name)
        if config is None:
            config = configs.get(base_model_name)

    rotation_setting = "_".join([args.train_rot, args.test_rot])
    if getattr(args, "train_rot_group", "sample") != "sample":
        rotation_setting = f"{rotation_setting}_traingrp_{args.train_rot_group}"
    data_name = args.data_name
    if args.data_name == "oppo":
        shoe_frame = getattr(args, "oppo_shoe_frame", "body_and_nav")
        if shoe_frame != "body_and_nav":
            data_name = "{}_{}".format(args.data_name, shoe_frame)

    if args.model_name == "sa_har":
        setting = "sa_har_data_{}_filtering_{}_ws_{}_num_units_{}_lr_{}_rot_{}_sensors_{}_{}".format(
            data_name,
            args.filtering,
            args.windowsize,
            config["nb_units"],
            args.learning_rate,
            rotation_setting,
            args.sensor_select,
            args.timestamp
            )

    elif args.model_name == "sa_har_locwise":
        fusion_name = get_location_fusion_name(args)
        setting = "sa_har_locwise_data_{}_filtering_{}_ws_{}_num_units_{}_fusion_{}_lr_{}_rot_{}_sensors_{}_{}".format(
            data_name,
            args.filtering,
            args.windowsize,
            config["nb_units"],
            fusion_name,
            args.learning_rate,
            rotation_setting,
            args.sensor_select,
            args.timestamp
            )

    elif args.model_name == "vn_sa_har":
        setting = "vn_sa_har_data_{}_lr_{}_rot_{}_num_units_{}_batch_size_{}_sensors_{}_{}".format(
            data_name,
            args.learning_rate,
            rotation_setting,
            config["nb_units"],
            args.batch_size,
            args.sensor_select,
            args.timestamp
            )

    elif args.model_name == "deepconvlstm":
        setting = "deepconvlstm_data_{}_filtering_{}_ws_{}_cvfilter_{}_lstmfilter_{}_lr_{}_rot_{}_{}".format(
            data_name,
            args.filtering,
            args.windowsize,
            config["nb_filters"],
            config["nb_units_lstm"],
            args.learning_rate,
            rotation_setting,
            args.timestamp
            )

    elif args.model_name == "deepconvlstm_locwise":
        fusion_name = get_location_fusion_name(args)
        setting = "deepconvlstm_locwise_data_{}_filtering_{}_ws_{}_cvfilter_{}_lstmfilter_{}_fusion_{}_lr_{}_rot_{}_{}".format(
            data_name,
            args.filtering,
            args.windowsize,
            config["nb_filters"],
            config["nb_units_lstm"],
            fusion_name,
            args.learning_rate,
            rotation_setting,
            args.timestamp
            )
    
    elif args.model_name == "deepconvlstm_attn":
        setting = "deepconvlstm_attn_data_{}_filtering_{}_windowsize_{}_cvfilter_{}_lstmfilter_{}_lr_{}_rot_{}_{}".format(
            data_name,
            args.filtering,
            args.windowsize,
            config["nb_filters"],
            config["nb_units_lstm"],
            args.learning_rate,
            rotation_setting,
            args.timestamp
            )

    # elif args.model_name == "eq_deepconvlstm":
    #     setting = "eq_deepconvlstm_attn_data_{}_seed_{}_windowsize_{}_nb_fields_{}_lstmfilter_{}_{}".format(
    #         args.data_name,
    #         args.seed,
    #         args.windowsize,
    #         config["nb_fields"],
    #         config["nb_units_lstm"],
    #         args.timestamp
    #     )

    elif args.model_name== "baseline_attn":
        setting = "baseline_attn_data_{}_nb_unit_{}_lr_{}_rot_{}_lr_scheduler_{}_seed_{}_{}".format(
            data_name,
            config["nb_units"],
            args.learning_rate,
            rotation_setting,
            args.learning_rate_adapter,
            args.seed,
            args.timestamp
            )

    elif args.model_name== "vn_baseline_attn":
        setting = "vn_baseline_attn_data_{}_nb_unit_{}_lr_{}_rot_{}_lr_scheduler_{}_seed_{}_{}".format(
            data_name,
            config["nb_units"],
            args.learning_rate,
            rotation_setting,
            args.learning_rate_adapter,
            args.seed,
            args.timestamp
            )
        
    elif args.model_name== "vn_inv_baseline_attn":
        setting = "vn_inv_baseline_attn_data_{}_nb_unit_{}_lr_{}_rot_{}_lr_scheduler_{}_seed_{}_{}".format(
            data_name,
            config["nb_units"],
            args.learning_rate,
            rotation_setting,
            args.learning_rate_adapter,
            args.seed,
            args.timestamp
            )
        
    elif args.model_name== "vn_dgcnn":
        setting = "vn_dgcnn_data_{}_filtering_{}_ws_{}_f_in_{}_k_{}_lr_{}_rot_{}_sensors_{}_shape_{}_{}".format(
            data_name,
            args.filtering,
            args.windowsize,
            config["f_in"],
            args.num_neighbors,
            args.learning_rate,
            rotation_setting,
            args.sensor_select,
            args.shape,
            args.timestamp
            )
        
    elif args.model_name== "vn_dgcnn_attn":
        setting = "vn_dgcnn_attn_data_{}_f_out_{}_k_{}_lr_{}_rot_{}_sensors_{}_shape_{}_seed_{}_{}".format(
            data_name,
            config["f_out"],
            args.num_neighbors,
            args.learning_rate,
            rotation_setting,
            args.sensor_select,
            args.shape,
            args.seed,
            args.timestamp
            )
        
    elif args.model_name== "vn_dgcnn_lstm":
        setting = "vn_dgcnn_lstm_data_{}_f_out_{}_lr_{}_rot_{}_sensors_{}_shape_{}_seed_{}_{}".format(
            data_name,
            config["f_out"],
            args.learning_rate,
            rotation_setting,
            args.sensor_select,
            args.shape,
            args.seed,
            args.timestamp
            )
            
    elif args.model_name== "vn_dgcnn_lstm_attn":
        setting = "vn_dgcnn_lstm_attn_data_{}_f_out_{}_lr_{}_rot_{}_sensors_{}_shape_{}_seed_{}_{}".format(
            data_name,
            config["f_out"],
            args.learning_rate,
            rotation_setting,
            args.sensor_select,
            args.shape,
            args.seed,
            args.timestamp
            )

    elif args.model_name== "dgcnn":
        setting = "dgcnn_data_{}_lr_{}_rot_{}_sensors_{}_shape_{}_seed_{}_{}".format(
            data_name,
            args.learning_rate,
            rotation_setting,
            args.sensor_select,
            args.shape,
            args.seed,
            args.timestamp
            )
        
    elif args.model_name== "tri-har":
        setting = "tri-har_data_{}_filtering_{}_ws_{}_k_{}_psi_{}_order_{}_in_dim_{}_lr_{}_b_{}_rot_{}_shape_{}_{}".format(
            data_name,
            args.filtering,
            args.windowsize,
            args.num_neighbors,
            args.psi_scale_type,
            args.rot_order,
            args.in_dim,
            args.learning_rate,
            args.batch_size,
            rotation_setting,
            args.shape,
            args.timestamp
            )

    elif args.model_name== "tri-har_locwise":
        fusion_name = get_location_fusion_name(args)
        setting = "tri-har_locwise_data_{}_filtering_{}_ws_{}_k_{}_psi_{}_order_{}_in_dim_{}_fusion_{}_lr_{}_b_{}_rot_{}_shape_{}_{}".format(
            data_name,
            args.filtering,
            args.windowsize,
            args.num_neighbors,
            args.psi_scale_type,
            args.rot_order,
            args.in_dim,
            fusion_name,
            args.learning_rate,
            args.batch_size,
            rotation_setting,
            args.shape,
            args.timestamp
            )
        
    elif args.model_name== "mlphar":
        setting = "mlphar_data_{}_filtering_{}_ws_{}_tau_{}_dim_{}_sigma_{}_lr_{}_rot_{}_shape_{}_seed_{}_{}".format(
            data_name,
            args.filtering,
            args.windowsize,
            args.tau,
            args.mlp_har_dim,
            args.sigma,
            args.learning_rate,
            rotation_setting,
            args.shape,
            args.seed,
            args.timestamp
            )

    elif args.model_name== "mlphar_locwise":
        fusion_name = get_location_fusion_name(args)
        setting = "mlphar_locwise_data_{}_filtering_{}_ws_{}_tau_{}_dim_{}_sigma_{}_fusion_{}_lr_{}_rot_{}_shape_{}_seed_{}_{}".format(
            data_name,
            args.filtering,
            args.windowsize,
            args.tau,
            args.mlp_har_dim,
            args.sigma,
            fusion_name,
            args.learning_rate,
            rotation_setting,
            args.shape,
            args.seed,
            args.timestamp
            )
        
    elif args.model_name== "vn_mlphar":
        setting = "vn_mlphar_data_{}_tau_{}_dim_{}_sigma_{}_lr_{}_rot_{}_shape_{}_seed_{}_{}".format(
            data_name,
            args.tau,
            args.mlp_har_dim,
            args.sigma,
            args.learning_rate,
            rotation_setting,
            args.shape,
            args.seed,
            args.timestamp
            )
        
    elif args.model_name== "mc_cnn":
        setting = "mc_cnn_data_{}_filtering_{}_ws_{}_batch_size_{}_lr_{}_rot_{}_{}".format(
            data_name,
            args.filtering,
            args.windowsize,
            args.batch_size,
            args.learning_rate,
            rotation_setting,
            args.timestamp
            )

    elif args.model_name== "mc_cnn_locwise":
        fusion_name = get_location_fusion_name(args)
        setting = "mc_cnn_locwise_data_{}_filtering_{}_ws_{}_batch_size_{}_fusion_{}_lr_{}_rot_{}_{}".format(
            data_name,
            args.filtering,
            args.windowsize,
            args.batch_size,
            fusion_name,
            args.learning_rate,
            rotation_setting,
            args.timestamp
            )
    # elif args.model_name== "baseline":
    #     setting = "baseline_data_{}_seed_{}_windowsize_{}_{}".format(
    #         args.data_name,
    #         args.seed,
    #         args.windowsize,
    #         args.timestamp
    #         )

    # elif args.model_name== "vnn_mlp":
    #     setting = "vnn_mlp_data_{}_seed_{}_windowsize_{}_{}".format(
    #         args.data_name,
    #         args.seed,
    #         args.windowsize
    #         )

    elif args.model_name== "tfv_dgcnn":
        setting = "tfv_dgcnn_data_{}_filtering_{}_ws_{}_k_{}_in_dim_{}_lr_{}_b_{}_psi_{}_rot_order_{}_rot_{}_shape_{}_{}".format(
            data_name,
            args.filtering,
            args.windowsize,
            args.num_neighbors,
            args.in_dim,
            args.learning_rate,
            args.batch_size,
            args.psi_scale_type,
            args.rot_order,
            rotation_setting,
            args.shape,
            args.timestamp
            )
        
    elif args.model_name== "tinyhar":
        setting = "tinyhar_data_{}_filtering_{}_ws_{}_batch_size_{}_lr_{}_rot_{}_{}".format(
            data_name,
            args.filtering,
            args.windowsize,
            args.batch_size,
            args.learning_rate,
            rotation_setting,
            args.timestamp
            )
        
    elif args.model_name== "tinyhar_locwise":
        fusion_name = get_location_fusion_name(args)
        setting = "tinyhar_locwise_data_{}_filtering_{}_ws_{}_batch_size_{}_fusion_{}_lr_{}_rot_{}_{}".format(
            data_name,
            args.filtering,
            args.windowsize,
            args.batch_size,
            fusion_name,
            args.learning_rate,
            rotation_setting,
            args.timestamp
            )
    else:
        raise NotImplementedError
    
    return setting

def vn_reshape(x, num_pos, num_sensor):
    """
    Initial Input shape: (B, 1, L, D) 

    V = D // 3 = P*S  where 
    P = 3 (position: hand, chest, ankle)
    S = 2 (sensor: acc, gyro)

    x: (B, 1, L, D) -> (B, 1, L, P, S, 3) where V = D // 3
    """
    # x: (B, 1, L, D)
    B, C, L, _ = x.shape

    # Reshape for by P, S, 3
    x_reshaped = x.reshape(B, C, L, num_pos, num_sensor, 3) # (B, 1, L, P, S, 3)           

    return x_reshaped

def dim_reshape(x, num_pos, num_sensor, reshape_axis):
    '''
    Initial Input shape: (B, 1, L, D) 

    V = D // 3 = P*S  where 
    P = 3 (position: hand, chest, ankle)
    S = 2 (sensor: acc, gyro)

    Test Variations
    All Sensors & Positions

    1. (B, V, 3, L)
    2. (B, 1, 3, L*V)
    3. (B, P, 3, L*S)
    4. (B, S, 3, L*P)
    '''

    x = vn_reshape(x, num_pos, num_sensor)      # (B, 1, L, P, S, 3)

    B, C, L, P, S, _ = x.shape

    # All Sensors

    ## 1. (B, V, 3, L)
    if reshape_axis == 1:
        x = x.permute(0, 1, 3, 4, 5, 2)         # (B, 1, P, S, 3, L)
        x_reshaped = x.reshape(B, C*P*S, 3, L)  # (B, C*V, 3, L)

    ## 2. (B, 1, 3, L*V)
    elif reshape_axis == 2:
        x = x.permute(0, 1, 5, 2, 3, 4)         # (B, C, 3, V, L)
        x_reshaped = x.reshape(B, C, 3, L*P*S)  # (B, C, 3, L*V)

    ## 3. (B, P, 3, L*S)
    elif reshape_axis == 3:
        x = x.permute(0, 1, 3, 5, 2, 4)         # (B, 1, P, 3, L, S)
        x_reshaped = x.reshape(B, C*P, 3, L*S)  # (B, P, 3, L*S)
    
    ## 4. (B, S, 3, L*P)
    elif reshape_axis == 4:
        x = x.permute(0, 1, 4, 5, 2, 3)         # (B, 1, S, 3, L, P)
        x_reshaped = x.reshape(B, C*S, 3, L*P)  # (B, S, 3, L*P) 

    else:
        raise Exception(f'Invalid Input Shape Index: must provide index number between 1-4: got {reshape_axis} instead')

    return x_reshaped

def dim_reshape_undo(x, num_pos, num_sensor, time_length, reshape_axis, channel=1):
    '''
    Input: (B, V, 3, L)

    Output: (B, 1, L, D)
    '''
    B = x.shape[0]
    L = time_length
    C = channel

    ## 1. (B, V, 3, L)
    if reshape_axis == 1:
        x = x.reshape(B, C, num_pos, num_sensor, 3, L)   # (B, 1, P, S, 3, L)
        x_reshaped = x.permute(0, 1, 5, 2, 3, 4)         # (B, 1, L, P, S, 3)  

    ## 2. (B, 1, 3, L*V)
    elif reshape_axis == 2:
        x = x.reshape(B, C, 3, L, num_pos, num_sensor)   # (B, 1, 3, L, P, S)
        x_reshaped = x.permute(0, 1, 3, 4, 5, 2)         # (B, 1, L, P, S, 3)

    ## 3. (B, P, 3, L*S)
    elif reshape_axis == 3:
        x = x.reshape(B, C, num_pos, 3, L, num_sensor)   # (B, 1, P, 3, L, S)
        x_reshaped = x.permute(0, 1, 4, 2, 5, 3)         # (B, 1, L, P, S, 3)
    
    ## 4. (B, S, 3, L*P)
    elif reshape_axis == 4:
        x = x.reshape(B, C, num_sensor, 3, L, num_pos)   # (B, 1, S, 3, L, P)
        x_reshaped = x.permute(0, 1, 4, 5, 2, 3)         # (B, 1, L, P, S, 3)

    else:
        raise Exception(f'Invalid Input Shape Index: must provide index number between 1-4: got {reshape_axis} instead')

    x_reshaped = x_reshaped.reshape(B, C, L, num_pos*num_sensor*3)  # (B, 1, L, D)

    return x_reshaped

    
def compute_norm(x):
    '''
    dim: dimension of xyz (3)
    '''
    x_reshaped = vn_reshape(x)      # (B, 1, V, 3, L)

    x_norm = torch.norm(x_reshaped, dim=3, keepdim=True) # (B, 1, V, 1, L)

    x_norm = x_norm.squeeze(3)      # (B, 1, V, L)

    return x_norm 


def plot_confusion_matrix_combined(y_true, y_pred, path, label_map):
    # --- 1. Filter and sort labels ---
    filtered_items = sorted(
        [(idx, label) for idx, label in label_map if idx != 0 and label.lower() != "other"],
        key=lambda x: x[0]
    )
    label_indices = [idx for idx, _ in filtered_items]
    label_names = [label for _, label in filtered_items]

    # --- 2. Confusion matrix ---
    cm = confusion_matrix(y_true, y_pred, labels=label_indices)

    # --- 3. Convert to percentages ---
    cm_sum = cm.sum(axis=1)[:, np.newaxis]
    cm_percentage = np.divide(cm, cm_sum,
                              out=np.full_like(cm, np.nan, dtype=float),
                              where=cm_sum != 0) * 100
    cm_percentage = np.nan_to_num(cm_percentage)

    # --- 4. Plot ---
    plt.figure(figsize=(14, 12))
    ax = plt.gca()

    disp = ConfusionMatrixDisplay(confusion_matrix=cm_percentage, display_labels=label_names)
    disp.plot(include_values=False, cmap='Blues', xticks_rotation=90, ax=ax, colorbar=False)

    # --- 5. Add colorbar ---
    divider = make_axes_locatable(ax)
    cax = divider.append_axes("right", size="5%", pad=0.1)
    plt.colorbar(disp.im_, cax=cax)

    # --- 6. Annotate cells ---
    cmap, norm = disp.im_.cmap, disp.im_.norm
    for i in range(len(label_names)):
        for j in range(len(label_names)):
            count_val = cm[i, j]
            pct_val = cm_percentage[i, j]
            if np.isnan(pct_val):
                continue

            text_label = f"{pct_val:.0f}%\n({count_val})"
            bg_color = cmap(norm(pct_val))
            luminance = 0.299 * bg_color[0] + 0.587 * bg_color[1] + 0.114 * bg_color[2]
            text_color = 'white' if luminance < 0.5 else 'black'

            fontsize = 18 if i == j else 12
            fontweight = 'bold' if i == j else 'normal'
            ax.text(j, i, text_label, ha='center', va='center',
                    color=text_color, fontsize=fontsize, fontweight=fontweight)

    # --- 7. Style ---
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.tick_params(axis='x', labelsize=22)
    ax.tick_params(axis='y', labelsize=22)
    plt.tight_layout()

    # --- 8. Save ---
    png_path = os.path.join(path, "conf_matrix_combined.png")
    pdf_path = os.path.join(path, "conf_matrix_combined.pdf")
    plt.savefig(png_path)
    plt.savefig(pdf_path, format='pdf')
    plt.close()

'''
RealDISP only
'''
# def plot_confusion_matrix_with_indices(y_true, y_pred, path, label_map):
#     # --- 1. Filter and sort labels ---
#     filtered_items = sorted(
#         [(idx, label) for idx, label in label_map if idx != 0 and label.lower() != "other"],
#         key=lambda x: x[0]
#     )
#     label_indices = [idx for idx, _ in filtered_items]
#     label_names = [label for _, label in filtered_items]
    
#     # Create numeric indices (1, 2, 3...) for the plot
#     display_indices = np.arange(1, len(label_names) + 1)

#     # --- 2. Confusion matrix ---
#     cm = confusion_matrix(y_true, y_pred, labels=label_indices)

#     # --- 3. Convert to percentages ---
#     cm_sum = cm.sum(axis=1)[:, np.newaxis]
#     cm_percentage = np.divide(cm, cm_sum, out=np.full_like(cm, np.nan, dtype=float), where=cm_sum != 0) * 100
#     cm_percentage = np.nan_to_num(cm_percentage)

#     # --- 4. Plot Matrix ---
#     fig, ax = plt.subplots(figsize=(12, 10))  # Slightly smaller since we don't need room for text labels
    
#     # Use display_indices instead of full names
#     disp = ConfusionMatrixDisplay(confusion_matrix=cm_percentage, display_labels=display_indices)
#     disp.plot(include_values=False, cmap='Blues', ax=ax, colorbar=False)

#     # Add Colorbar
#     divider = make_axes_locatable(ax)
#     cax = divider.append_axes("right", size="5%", pad=0.1)
#     plt.colorbar(disp.im_, cax=cax)

#     # --- 5. Smart Annotation (Auto-adjusting) ---
#     # Calculate a dynamic font size based on the number of classes
#     num_classes = len(label_names)
#     base_font = 350 / num_classes  # Heuristic: fewer classes = larger font
#     dynamic_font_size = min(max(base_font, 6), 16) # Clamp between size 6 and 16

#     cmap, norm = disp.im_.cmap, disp.im_.norm
    
#     for i in range(num_classes):
#         for j in range(num_classes):
#             pct_val = cm_percentage[i, j]
            
#             # OPTIMIZATION: Do not annotate zeros or very small values to reduce clutter
#             if pct_val < 1.0: 
#                 continue

#             # OPTIMIZATION: Only show Percentage (drop the count to save space)
#             text_label = f"{pct_val:.0f}" 

#             bg_color = cmap(norm(pct_val))
#             luminance = 0.299 * bg_color[0] + 0.587 * bg_color[1] + 0.114 * bg_color[2]
#             text_color = 'white' if luminance < 0.5 else 'black'
            
#             # Bold diagonal elements
#             weight = 'bold' if i == j else 'normal'
            
#             ax.text(j, i, text_label, ha='center', va='center',
#                     color=text_color, fontsize=dynamic_font_size, fontweight=weight)

#     ax.set_xlabel("Predicted Class Index", fontsize=14)
#     ax.set_ylabel("True Class Index", fontsize=14)
#     plt.tight_layout()
#     plt.savefig(os.path.join(path, "conf_matrix_indices.png"), dpi=300)
#     plt.close()

#     # --- 6. Plot Separate Legend ---
#     fig_leg, ax_leg = plt.subplots(figsize=(8, len(label_names) * 0.3)) # Height scales with list
#     ax_leg.axis('off')
    
#     # Create the text table
#     table_text = "Index Mapping:\n\n"
#     for idx, name in zip(display_indices, label_names):
#         table_text += f"{idx}: {name}\n"
        
#     ax_leg.text(0.1, 0.95, table_text, transform=ax_leg.transAxes, 
#                 va='top', fontsize=12, family='monospace')
    
#     plt.savefig(os.path.join(path, "conf_matrix_legend.png"), bbox_inches='tight')
#     plt.close()


def plot_confusion_matrix_with_indices(y_true, y_pred, path, label_map):
    # --- 1. Filter and sort labels ---
    filtered_items = sorted(
        [(idx, label) for idx, label in label_map if idx != 0 and label.lower() != "other"],
        key=lambda x: x[0]
    )
    label_indices = [idx for idx, _ in filtered_items]
    label_names = [label for _, label in filtered_items]
    display_indices = np.arange(1, len(label_names) + 1)

    # --- 2. Confusion matrix ---
    # Get raw counts
    cm = confusion_matrix(y_true, y_pred, labels=label_indices)

    # Get percentages
    cm_sum = cm.sum(axis=1)[:, np.newaxis]
    cm_percentage = np.divide(cm, cm_sum, out=np.full_like(cm, np.nan, dtype=float), where=cm_sum != 0) * 100
    cm_percentage = np.nan_to_num(cm_percentage)

    # --- 3. Plot Setup ---
    # Increased figure size slightly to accommodate the extra text (counts)
    fig, ax = plt.subplots(figsize=(16, 14))
    
    disp = ConfusionMatrixDisplay(confusion_matrix=cm_percentage, display_labels=display_indices)
    disp.plot(include_values=False, cmap='Blues', ax=ax, colorbar=False)

    # --- 4. Colorbar ---
    divider = make_axes_locatable(ax)
    cax = divider.append_axes("right", size="5%", pad=0.1)
    plt.colorbar(disp.im_, cax=cax)

    # --- 5. Custom Annotation Loop ---
    num_classes = len(label_names)
    # Heuristic: slightly smaller font base because we now have 2 lines of text per box
    base_font = 300 / num_classes 
    dynamic_font_size = min(max(base_font, 5), 14) 

    cmap, norm = disp.im_.cmap, disp.im_.norm
    
    for i in range(num_classes):
        for j in range(num_classes):
            pct_val = cm_percentage[i, j]
            count_val = cm[i, j]
            
            # --- CHANGE: Format text to include Count ---
            # Format: "XX% \n (YY)"
            text_label = f"{pct_val:.0f}%\n({count_val})"
            
            # Determine text color based on background darkness
            bg_color = cmap(norm(pct_val))
            luminance = 0.299 * bg_color[0] + 0.587 * bg_color[1] + 0.114 * bg_color[2]
            text_color = 'white' if luminance < 0.5 else 'black'
            
            # Highlight diagonal elements with bold text or slightly larger font
            weight = 'bold' if i == j else 'normal'
            current_fontsize = dynamic_font_size + 1 if i == j else dynamic_font_size

            ax.text(j, i, text_label, ha='center', va='center',
                    color=text_color, fontsize=current_fontsize, fontweight=weight)

    ax.set_xlabel("Predicted Class Index", fontsize=16)
    ax.set_ylabel("True Class Index", fontsize=16)
    plt.tight_layout()
    
    # Save Main Matrix
    # plt.savefig(os.path.join(path, "conf_matrix_detailed.png"), dpi=300)
    plt.savefig(os.path.join(path, "conf_matrix_detailed.pdf"), dpi=300)

    plt.close()

    # --- 6. Save Separate Legend (Mapping) ---
    fig_leg, ax_leg = plt.subplots(figsize=(8, len(label_names) * 0.35))
    ax_leg.axis('off')
    
    table_text = "Index Mapping:\n\n"
    for idx, name in zip(display_indices, label_names):
        table_text += f"{idx}: {name}\n"
        
    ax_leg.text(0.1, 0.95, table_text, transform=ax_leg.transAxes, 
                va='top', fontsize=12, family='monospace')
    
    plt.savefig(os.path.join(path, "conf_matrix_legend.png"), bbox_inches='tight')

    plt.close()
