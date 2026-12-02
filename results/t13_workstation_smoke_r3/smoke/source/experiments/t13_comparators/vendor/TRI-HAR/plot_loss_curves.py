import os
import re
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.legend_handler import HandlerTuple

DATASET_NAME = {
    "pamap2": "PAMAP2",
    "oppo": "Opportunity",
    "uschad": "USC-HAD",
    "realdisp": "RealDISP"
}

def parse_log_file(filepath):
    """Extract epoch, train_loss, and valid_loss from a log file."""
    with open(filepath, "r") as f:
        text = f.read()
    
    # Regular expressions for parsing
    epoch_pattern = r"Epoch:\s*(\d+)"
    train_loss_pattern = r"train_loss:\s*([\d\.eE+-]+)"
    # valid_loss_pattern = r"Valid Loss:\s*([\d\.eE+-]+)"

    # epochs = [int(e) for e in re.findall(epoch_pattern, text)]
    train_losses = [float(v) for v in re.findall(train_loss_pattern, text)]
    epochs = list(range(1, len(train_losses) + 1))
    # valid_losses = [float(v) for v in re.findall(valid_loss_pattern, text)]

    return epochs, train_losses #, valid_losses

def get_dataset_name(filepaths):
    """Infer dataset name from any of the experiment paths."""
    dataset_pattern = r"_data_(pamap2|oppo|uschad|realdisp)_"
    for path in filepaths:
        match = re.search(dataset_pattern, path)
        if match:
            return match.group(1)
    return "unknown"  # fallback

def plot_multiple_logs(sub, filepaths):
    plt.figure(figsize=(8, 6))

    model_colors = {
        "deepconvlstm": "tab:blue",
        "sa_har": "tab:green",
        "vn_dgcnn": "tab:orange",
    }
    
    for path in filepaths:
        match = re.search(r"(deepconvlstm|sa_har|vn_dgcnn)", path)
        model_name = match.group(1) if match else "unknown"
        assert model_name in model_colors.keys(), f"Unknown model: {model_name}"

        is_aug = "rot_so3" in path
        epoch_log_path = os.path.join(path,str(sub),"epoch_log.txt")

        if not os.path.exists(epoch_log_path):
            print(f"[Warning] Missing file: {epoch_log_path}")
            continue

        linestyle = ":" if is_aug else "-"
        label = f"{model_name} ({'aug' if is_aug else 'no aug'})"
        alpha = 1.0 if is_aug else 0.7

        epochs, train_loss = parse_log_file(epoch_log_path)

        plt.plot(
            epochs,
            train_loss,
            label=label,
            color=model_colors[model_name],
            linestyle=linestyle,
            linewidth=1.8,
            alpha=alpha
        )

    # custom legend
    color_legend = [
        Line2D([0], [0], color=c, lw=3, label=m)
        for m, c in model_colors.items()
    ]
    # Legend 2: augmentation styles
    style_legend = [
        Line2D([0], [0], color="black", lw=2, linestyle="-", alpha=0.7, label="No augmentation"),
        Line2D([0], [0], color="black", lw=2, linestyle=":", label="Rotational augmentation"),
    ]

    dataset_name_key = get_dataset_name(filepaths)
    dataset_name = DATASET_NAME.get(dataset_name_key, dataset_name_key.capitalize())


    plt.xlabel("Epoch", fontsize=14)
    plt.ylabel("Train Loss", fontsize=14)
    # plt.title(f"{dataset_name}", fontsize=18)
    plt.grid(True, alpha=0.3)

    first_legend = plt.legend(handles=color_legend, title="Model", fontsize=18, title_fontsize=18,
                            loc="upper right", bbox_to_anchor=(1, 1))
    plt.gca().add_artist(first_legend)
    plt.legend(handles=style_legend, title="Augmentation", fontsize=18, title_fontsize=18,
            loc="upper right", bbox_to_anchor=(1, 0.66))  # move right next to the first
    plt.tight_layout()

    # Save figure as PDF

    save_dir = "./loss_curves"
    os.makedirs(save_dir, exist_ok=True)
    
    # Use the simple dataset key for the filename
    save_path = os.path.join(save_dir, f"{dataset_name_key}.pdf")
    save_path_jpg = os.path.join(save_dir, f"{dataset_name_key}.jpg")


    plt.savefig(save_path, format="pdf")
    plt.savefig(save_path_jpg, format="jpg")
    print(f"Saved plot to {save_path} and {save_path_jpg}")

    plt.close()


if __name__ == "__main__":
    # python plot_loss_curves.py

    # Subject Number
    sub = 1 

    # Base directory containing all model folders
    BASE_DIR = "/workspaces/VNN-HAR/saved/gravity_filtered"

    # --- Automatically find and group model folders by dataset ---

    # 1. Initialize a dictionary to hold the paths for each dataset
    #    We use the keys from the DATASET_NAME dict defined at the top
    dataset_folders = {dataset_key: [] for dataset_key in DATASET_NAME.keys()}

    # 2. Compile regex patterns for efficiency
    # Pattern to identify a model folder (must be one of these)
    model_pattern = re.compile(r"(deepconvlstm|sa_har|vn_dgcnn)")
    # Pattern to extract the dataset name
    dataset_pattern = re.compile(r"_data_(pamap2|oppo|uschad|realdisp)_")

    print(f"Scanning for model folders in: {BASE_DIR}")

    # 3. Iterate over all items in the base directory
    if not os.path.exists(BASE_DIR):
        print(f"[Error] Base directory not found: {BASE_DIR}")
        exit()
        
    for folder_name in os.listdir(BASE_DIR):
        full_path = os.path.join(BASE_DIR, folder_name)

        # Skip if it's not a directory
        if not os.path.isdir(full_path):
            continue
        
        # Skip if it's not one of our target models
        if not model_pattern.search(folder_name):
            continue

        # Check which dataset it belongs to
        dataset_match = dataset_pattern.search(folder_name)
        
        if dataset_match:
            dataset_key = dataset_match.group(1)
            # Add the full path to the correct dataset list
            if dataset_key in dataset_folders:
                dataset_folders[dataset_key].append(full_path)
            else:
                print(f"[Warning] Found folder for unknown dataset key: {dataset_key} in {folder_name}")

    # --- Generate a plot for each dataset ---

    print("\nStarting plot generation...")
    
    for dataset_name, filepaths in dataset_folders.items():
        if not filepaths:
            print(f"\n[Info] No model folders found for dataset: {dataset_name}. Skipping.")
            continue
        
        print(f"\n--- Generating plot for: {DATASET_NAME[dataset_name]} ---")
        print(f"Found {len(filepaths)} model runs:")
        for p in filepaths:
            print(f"  - {os.path.basename(p)}")
        
        try:
            plot_multiple_logs(sub, filepaths)
        except Exception as e:
            print(f"[Error] Failed to plot {dataset_name}: {e}")
    
    print("\nAll plots generated.")