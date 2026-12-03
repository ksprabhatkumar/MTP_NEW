import os
import sys
import re
import torch
import pandas as pd
import matplotlib.pyplot as plt
import yaml
import numpy as np
from argparse import Namespace
from thop import profile
import matplotlib.patches as mpatches
 
# --- CONFIGURATION ---
BASE_DIR = "/workspaces/VNN-HAR/saved/ws_1sec"
# Calculate Project Root from BASE_DIR. Assumes BASE_DIR is /.../ProjectRoot/saved/gravity_filtered
PROJECT_ROOT = os.path.abspath(os.path.join(BASE_DIR, "..", ".."))
# ---------------------

# --- Add Project Root to Path ---
# This allows us to import the 'models' module from the parent directory
if PROJECT_ROOT not in sys.path:
    print(f"Adding project root to path: {PROJECT_ROOT}")
    sys.path.append(PROJECT_ROOT)

# --- Model & Data Imports ---
try:
    from models.deepconvlstm import DeepConvLSTM
    from models.sa_har import SA_HAR
    from models.mc_cnn import MC_CNN
    from models.TinyHAR import TinyHAR_Model
    from models.mlp_har import MLP_HAR
    from models.tri_har import TRI_HAR
    from models.tri_har_locwise import TRI_HAR_LocWise

except ImportError:
    print("="*50, file=sys.stderr)
    print("ERROR: Could not import model classes.", file=sys.stderr)
    print(f"Attempted to add {PROJECT_ROOT} to path.", file=sys.stderr)
    print("Please ensure BASE_DIR is correct and 'models' module exists in the project root.", file=sys.stderr)
    print("="*50, file=sys.stderr)
    sys.exit(1)

MODELS_MAP = {
    "deepconvlstm": DeepConvLSTM,
    "sa_har": SA_HAR,
    "tri-har": TRI_HAR,
    "tri-har_locwise": TRI_HAR_LocWise,
    "mlphar": MLP_HAR,
    "tinyhar": TinyHAR_Model,
    "mc_cnn": MC_CNN
}

# Input tensor definitions (used for profiling)
INPUT_TENSORS = {
    "oppo": torch.randn(1, 1, 30, 54),
    "pamap2": torch.randn(1, 1, 42, 18),
    "uschad": torch.randn(1, 1, 33, 6),
    "realdisp": torch.randn(1, 1, 30, 54)
}

# ---------------------

def get_model_details(model_run_name):
    """
    Parses the model run name to extract model_name, dataset_name, and rotation_aug.
    """
    model_name, dataset_name, rotation_aug = "unknown", "unknown", "unknown"
    
    model_match = re.search(r"(deepconvlstm|sa_har|mlphar|mc_cnn|tinyhar|tri-har_locwise|tri-har)", model_run_name)
    if model_match: model_name = model_match.group(1)
        
    dataset_match = re.search(r"_data_(pamap2|oppo|uschad|realdisp)_", model_run_name)
    if dataset_match: dataset_name = dataset_match.group(1)
        
    if "rot_so3" in model_run_name: rotation_aug = "rot_so3"
    elif "rot_aligned" in model_run_name: rotation_aug = "rot_aligned"
        
    return model_name, dataset_name, rotation_aug

def get_lite_args_and_config(model_name, dataset_name, project_root):
    """
    Loads configs and simulates the 'args' object needed for model instantiation.
    """
    args = Namespace()
    args.model_name = model_name
    args.data_name = dataset_name
    args.gpu = 0

    args.negative_slope = 0.2
    args.rot_order = '0-2' # '0-2' 
    args.rot_type = 'custom'
    args.psi_scale_type = 3
    args.num_neighbors = 30
    args.in_dim = 128
    args.seed = 10

    args.sigma = 0.5
    args.mlp_har_dim = 8
    args.num_layers_mlphar = 2

    # # 1s
    df_tau ={
        "oppo": 10,
        "pamap2": 14,
        "uschad": 11,
        "realdisp": 10
    }

    # 5 sec
    # df_tau ={
    #     "oppo": 25,
    #     "pamap2": 21,
    #     "uschad": 15,
    #     "realdisp": 20
    # }

    args.tau = df_tau[args.data_name]

    # --- Load data.yaml ---
    data_yaml_path = os.path.join(project_root, 'configs', 'data.yaml')
    if not os.path.exists(data_yaml_path):
        print(f"  [ERROR] data.yaml not found at {data_yaml_path}", file=sys.stderr)
        return None, None
    with open(data_yaml_path, mode='r') as f:
        data_config_full = yaml.load(f, Loader=yaml.FullLoader)
    data_config = data_config_full[dataset_name]

    # --- Load model.yaml ---
    model_yaml_path = os.path.join(project_root, 'configs', 'model.yaml')
    if os.path.exists(model_yaml_path):
        with open(model_yaml_path, mode='r') as f:
            model_config_full = yaml.load(f, Loader=yaml.FullLoader)
        
        try:
            model_config = model_config_full[model_name]
        except:
            print("[EXCEPTION] model.yaml skipped")
            model_config = None

    # --- Replicate args from config.py ---
    args.f_in = 1  # from config.py
    args.batch_size = 1 # Use 1 for profiling, was 256
    
    window_seconds = data_config["window_seconds"]
    args.windowsize = int(window_seconds * data_config["sampling_freq"])
    args.input_length = args.windowsize
    args.num_classes = data_config["num_classes"]
    
    # Sensor/position selection logic from config.py
    args.pos_select = None 
    args.sensor_select = ["acc", "gyro"]  
    if args.data_name == 'oppo': 
        args.sensor_select.append('angvel')
        
    args.num_pos = data_config["num_pos"] if not args.pos_select else len(args.pos_select)
    args.num_sensor = data_config["num_sensor"] if not args.sensor_select else len([x for x in args.sensor_select if x != "angvel"])

    # Defaults from config.py needed for models
    args.shape = 4
    args.num_neighbors = 5

    return args, model_config

def get_flops_and_size(model_name, dataset_name, project_root):
    """
    Calculates MFLOPs and Model Size (MB) by correctly instantiating the model.
    """
    if model_name not in MODELS_MAP or dataset_name == "unknown":
        return None, None, None

    # --- Get simulated args and model config ---
    args, model_config = get_lite_args_and_config(model_name, dataset_name, project_root)
    if args is None:
        return None, None, None # Error already printed

    model_class = MODELS_MAP[model_name]
    model = None
    input_tensor = None

    try:
        # --- Instantiate model with correct arguments ---
        # This logic MUST match your model.py's model_builder
        
        if model_name in {"tri-har", "tri-har_locwise"}:
            # Replicate vn_input_shape logic from model.py
            # if args.shape == 1:
            #     input_dim, adjusted_length = args.num_pos * args.num_sensor, args.input_length
            # elif args.shape == 2:
            #     input_dim, adjusted_length = 1, args.input_length*args.num_pos * args.num_sensor
            # elif args.shape == 3:
            #     input_dim, adjusted_length = args.num_pos, args.input_length*args.num_sensor
            # elif args.shape == 4:
            #     input_dim, adjusted_length = args.num_sensor, args.input_length*args.num_pos
                        
            model = model_class(args, args.num_classes).to(torch.device("cuda:0"))
            input_tensor = INPUT_TENSORS[dataset_name].to(torch.device("cuda:0"))

        elif model_name != "tri-har":
            input_shape = [args.batch_size, args.f_in, args.input_length, 3*int(args.num_pos*args.num_sensor)]
            input_tensor = INPUT_TENSORS[dataset_name]

            if model_name == "deepconvlstm" or model_name =="sa_har":
                model = model_class(input_shape, args.num_classes, model_config)

            elif model_name == "mlphar":
                model = model_class(input_shape, args)

            elif model_name == "mc_cnn":
                model = model_class(input_shape, args.num_classes)
            elif model_name == "tinyhar":
                model = model_class(input_shape, args.num_classes)
        
        else:
            print(f"  [ERROR] Model instantiation logic not defined for {model_name}", file=sys.stderr)
            return None, None, None

        # --- Profile the instantiated model ---
        flops, params = profile(model.double(), inputs=(input_tensor.double(), ), verbose=False)
        
        mflops = flops / 1e6

        bytes_per_param = next(model.parameters()).element_size()
        model_size_mb = params * bytes_per_param / (1024 ** 2)
        # model_size_mb = (params * 4) / (1024 * 1024) # 4 bytes/param (float32)
        params_m = params / 1e6
        
        return mflops, model_size_mb, params_m

    except Exception as e:
        print(f"  [ERROR] Could not instantiate or profile model {model_name}: {e}", file=sys.stderr)
        import traceback
        traceback.print_exc(file=sys.stderr)
        return None, None, None


def plot_metrics(df, output_dir, dataset_name):
    if df.empty:
        print(f"[INFO] No data to plot for {dataset_name}.")
        return

    # --- Configuration ---
    NAME_MAP = {
        "mc_cnn": "MC-CNN",
        "deepconvlstm": "DeepConvLSTM",
        "mlphar": "MLP-HAR",
        "sa_har": "SA-HAR",
        "tinyhar": "TinyHAR",
        "tri-har": "TRI-HAR",
        "tri-har_locwise": "TRI-HAR-LocWise"
    }
    # Enforced X-axis order
    MODEL_ORDER = ["MC-CNN", "DeepConvLSTM", "MLP-HAR", "SA-HAR", "TinyHAR", "TRI-HAR", "TRI-HAR-LocWise"]
    
    # Map internal names and filter to only include models in our order list
    df['display_name'] = df['model_name'].map(NAME_MAP)
    df = df[df['display_name'].isin(MODEL_ORDER)]
    
    # Assign consistent colors
    colors = plt.cm.get_cmap('tab10', len(MODEL_ORDER))
    color_map = {model: colors(i) for i, model in enumerate(MODEL_ORDER)}

    fig, axes = plt.subplots(1, 3, figsize=(18, 7))
    # fig.suptitle(f'Model Resource Metrics Comparison - {dataset_name.upper()}', fontsize=16, y=0.98)

    # --- 1 & 2: MFLOPs and Model Size (Single Bar per Model) ---
    # We use 'rot_so3' as the representative value as requested
    static_df = df[df['rotation_aug'] == 'rot_so3'].set_index('display_name').reindex(MODEL_ORDER)
    
    metrics = [
        ('MFLOPs per Inference', 'mflops', 'MFLOPs (Log Scale)'),
        ('Model Size (MB)', 'model_size_mb', 'Size in MB (Log Scale)')
    ]

    for i, (title, key, ylabel) in enumerate(metrics):
        ax = axes[i]
        bars = ax.bar(MODEL_ORDER, static_df[key], color=[color_map[m] for m in MODEL_ORDER], edgecolor='black', alpha=0.8)
        
        ax.set_title(title, fontweight='bold')
        ax.set_ylabel(ylabel, fontsize=16)
        ax.set_yscale('log')
        ax.grid(axis='y', linestyle='--', alpha=0.5)
        ax.bar_label(bars, fmt='%.1f', padding=3, fontsize=10, fontweight='bold')

    # --- 3: Average Training Time (Grouped Bar with Hatching) ---
    ax = axes[2]
    width = 0.35
    x = np.arange(len(MODEL_ORDER))

    # Split data for the time plot
    time_aligned = df[df['rotation_aug'] == 'rot_aligned'].set_index('display_name').reindex(MODEL_ORDER)
    time_so3 = df[df['rotation_aug'] == 'rot_so3'].set_index('display_name').reindex(MODEL_ORDER)

    # Plot Aligned (Solid)
    rects1 = ax.bar(x - width/2, time_aligned['avg_time_min'], width, 
                    label='No Augmentation', 
                    color=[color_map[m] for m in MODEL_ORDER], 
                    edgecolor='black', alpha=0.6)
    
    # Plot SO3 (Hatched)
    rects2 = ax.bar(x + width/2, time_so3['avg_time_min'], width, 
                    label='Rotation Augmnentation', 
                    color=[color_map[m] for m in MODEL_ORDER], 
                    hatch='///', edgecolor='black', alpha=0.9)
    
    # grey_no_aug = mpatches.Patch(facecolor='lightgrey', edgecolor='black', 
    #                          label='No Augmentation', alpha=0.8)

    # grey_rot_aug = mpatches.Patch(facecolor='lightgrey', edgecolor='black', 
    #                             hatch='///', label='Rotation Augmentation', alpha=0.9)
    
    # ax.legend(handles=[grey_no_aug, grey_rot_aug], loc='upper left', fontsize='small')
    

    ax.set_title('Average Training Time (min)', fontweight='bold')
    ax.set_ylabel('Minutes (Log Scale)', fontsize=16)
    ax.set_yscale('log')
    ax.set_xticks(x)
    ax.set_xticklabels(MODEL_ORDER)
    ax.grid(axis='y', linestyle='--', alpha=0.5)
    ax.legend(loc='upper left', fontsize=16)
    
    # Custom labels for time
    def label_time(rects):
        for rect in rects:
            height = rect.get_height()
            if height > 0:
                label = f'{height:.1f}m' if height >= 1 else f'{height*60:.0f}s'
                ax.annotate(label, xy=(rect.get_x() + rect.get_width() / 2, height),
                            xytext=(0, 3), textcoords="offset points",
                            ha='center', va='bottom', fontsize=10, fontweight='bold')

    label_time(rects1)
    label_time(rects2)

    # Cleanup formatting
    for ax in axes:
        ax.tick_params(axis='x', rotation=45, labelsize=16)
        ax.tick_params(axis='y', labelsize=16)
        plt.setp(ax.get_xticklabels(), ha='right', rotation_mode='anchor')

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plot_path = os.path.join(output_dir, f"model_metrics_comparison_{dataset_name}.png")
    plt.savefig(plot_path, dpi=300)
    plot_path_pdf = os.path.join(output_dir, f"model_metrics_comparison_{dataset_name}.pdf")
    plt.savefig(plot_path_pdf)
    print(f"Professional plot saved to: {plot_path}")
    plt.close(fig)

def process_model_logs(base_dir, project_root):
    """
    Processes all model run folders, calculates metrics,
    appends to score.txt, and gathers data for plotting.
    """
    print(f"Starting processing in: {base_dir}")
    if not os.path.exists(base_dir):
        print(f"ERROR: Base directory not found: {base_dir}", file=sys.stderr)
        return

    all_metrics_data = []

    for model_folder in sorted(os.listdir(base_dir)):
        model_folder_path = os.path.join(base_dir, model_folder)

        if not os.path.isdir(model_folder_path):
            continue
    
        print(f"\n{'='*20}")
        print(f"Entering Model Group: {model_folder}")
        print(f"{'='*20}")


        for model_run_name in sorted(os.listdir(model_folder_path)):
            model_run_path = os.path.join(model_folder_path, model_run_name)
            if not os.path.isdir(model_run_path): continue

            print(f"\nProcessing Model Run: {model_run_name}")
        
            model_name, dataset_name, rotation_aug = get_model_details(model_run_name)
            if model_name == "unknown" or dataset_name == "unknown":
                print("  [WARN] Could not parse model/dataset. Skipping...")
                continue
                
            print(f"  -> Model: {model_name}, Dataset: {dataset_name}, Aug: {rotation_aug}")

            # --- Calculate MFLOPs and Model Size ---
            mflops, model_size_mb, params_m = get_flops_and_size(model_name, dataset_name, project_root)
            if mflops:
                print(f"  -> Metrics: {mflops:.1f} MFLOPs, {model_size_mb:.1f} MB ({params_m:.1f}M params)")
            
            # --- Find Training Times ---
            fold_times_sec = []
            for fold_name in os.listdir(model_run_path):
                fold_path = os.path.join(model_run_path, fold_name)
                if os.path.isdir(fold_path) and fold_name.isdigit():
                    log_file_path = os.path.join(fold_path, 'epoch_log.txt')
                    if os.path.exists(log_file_path):
                        try:
                            with open(log_file_path, 'r') as f:
                                lines = f.readlines()
                                if not lines: continue
                                last_line = lines[-1].strip()
                                if "Total Training Time:" in last_line:
                                    time_str = last_line.split(':')[1].strip().split(' ')[0]
                                    fold_times_sec.append(float(time_str))
                        except Exception as e:
                            print(f"  [ERROR] Could not read {log_file_path}: {e}", file=sys.stderr)
                    else:
                        print(f"  [WARN] Missing log file: {log_file_path}")

            # --- Calculate Average and Write to score.txt ---
            if fold_times_sec:
                avg_time_sec = sum(fold_times_sec) / len(fold_times_sec)
                avg_time_min = avg_time_sec / 60.0
                avg_time_hrs = avg_time_sec / 3600.0
                
                print(f"  -> Avg. Time: {avg_time_sec:.1f}s ({avg_time_min:.1f} min) across {len(fold_times_sec)} folds.")
                
                score_file_path = os.path.join(model_run_path, 'score.txt')
                try:
                    # Write in 'a' (append) mode
                    with open(score_file_path, 'a') as f:
                        f.write("\n\n--- Resource Metrics Analysis (v3 - MFLOPs) ---\n")
                        f.write(f"Processed {len(fold_times_sec)} folds.\n")
                        f.write(f"Average Training Time: {avg_time_sec:.4f} (s) | {avg_time_min:.1f} (min) | {avg_time_hrs:.1f} (hrs)\n")
                        if mflops:
                            f.write(f"MFLOPs per Inference: {mflops:.4f}\n")
                            f.write(f"Model Size: {model_size_mb:.4f} (MB)\n")
                            f.write(f"Model Parameters: {params_m:.4f} (M)\n")
                        else:
                            f.write("MFLOPs/Model Size: Not calculated (see script error).\n")
                        
                    print(f"  -> Successfully appended metrics to {score_file_path}")

                except Exception as e:
                    print(f"  [ERROR] Could not write to {score_file_path}: {e}", file=sys.stderr)

                # --- Store data for final plot ---
                all_metrics_data.append({
                    "model_run": model_run_name,
                    "model_name": model_name,
                    "dataset_name": dataset_name,
                    "rotation_aug": rotation_aug,
                    "avg_time_sec": avg_time_sec,
                    "avg_time_min": avg_time_min,
                    "avg_time_hrs": avg_time_hrs,
                    "mflops": mflops,
                    "model_size_mb": model_size_mb,
                    "params_M": params_m
                })
                
            else:
                print(f"  [INFO] No training times found for model {model_run_name}.")

    # --- After processing all models, generate plot and CSV ---
    if all_metrics_data:
        df = pd.DataFrame(all_metrics_data)
        
        csv_path = os.path.join(base_dir, "all_model_metrics.csv")
        try:
            df.to_csv(csv_path, index=False)
            print(f"\nAggregated metrics saved to: {csv_path}")
        except Exception as e:
            print(f"\n[ERROR] Could not save CSV file: {e}", file=sys.stderr)
            
        # --- Generate plots per dataset ---
        datasets = df['dataset_name'].unique()
        for dataset in datasets:
            if dataset == "unknown":
                continue
            
            dataset_df = df[df['dataset_name'] == dataset].copy()
            
            # Create a simpler label for the X-axis
            # dataset_df['plot_label'] = dataset_df['model_name'] + '\n' + dataset_df['rotation_aug']
            
            plot_metrics(dataset_df, base_dir, dataset) # Pass dataset_name
            
    else:
        print("\nNo data collected, skipping plot and CSV generation.")

    print("\nProcessing complete.")

if __name__ == "__main__":
    # PROJECT_ROOT is now defined at the top of the file
    process_model_logs(BASE_DIR, PROJECT_ROOT)





