import os
import datetime
import numpy as np

from configs.config import get_args
from dataloaders import data_dict
from dataloaders.dataloader import get_data
from models.model import Model
from utils import set_seed, get_setting_name
from train.trainer import Trainer, test_predictions

if __name__ == '__main__': 
    args = get_args() # from configs/config.py
    print(args.freq1)

    # Random Seed 
    set_seed(args.seed)
    print("Random Seed: ", args.seed)

    if args.train: 
        if args.save_path:
            save_path = args.save_path
            os.makedirs(save_path, exist_ok=True)
        else:
            # Timestamp
            timestamp = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
            args.timestamp = timestamp

            # Log file setting
            setting = get_setting_name(args) # model_config + timestamp
            save_path = os.path.join(args.to_save_path, setting)
            os.makedirs(save_path, exist_ok=True)

    else: 
        save_path = args.test_path or args.save_path

        if save_path == "":
            raise ValueError("Missing required argument: args.test_path or args.save_path")
        if not os.path.isdir(save_path):
            raise FileNotFoundError(f"The save/test path does not exist: {save_path}")
    
    # for test performance aggregation (if args.test==True)
    acc_list = []
    # f_w_list = []
    f_macro_list = []
    # f_micro_list = []

    # Dataset
    dataset = data_dict[args.data_name](args)
    label_map = list(dataset.label_map)
    print(f"Dataset: {args.data_name} Loaded") 

    num_of_cv = dataset.num_of_cv
    cv_start_fold = args.cv_start_fold
    cv_end_fold = args.cv_end_fold if args.cv_end_fold is not None else num_of_cv

    if cv_start_fold < 1:
        raise ValueError(f"args.cv_start_fold must be >= 1, got {cv_start_fold}")
    if cv_end_fold > num_of_cv:
        raise ValueError(f"args.cv_end_fold must be <= {num_of_cv}, got {cv_end_fold}")
    if cv_start_fold > cv_end_fold:
        raise ValueError(
            f"args.cv_start_fold must be <= args.cv_end_fold, got {cv_start_fold} > {cv_end_fold}"
        )

    dataset.index_of_cv = cv_start_fold - 1
    print(f"Running CV folds {cv_start_fold} to {cv_end_fold} of {num_of_cv}")

    # testing each subject as test subject 
    for test_sub in range(cv_start_fold, cv_end_fold + 1):
        # updates the test subject for cross validation
        set_seed(args.seed)
        curr_fold = dataset.index_of_cv + 1
        dataset.update_train_val_test_keys()

        # curr_save_path = model_name/(test_subject_num)
        curr_save_path = os.path.join(save_path, str(curr_fold))
        if args.train:
            os.makedirs(curr_save_path, exist_ok=True)
        elif args.test and not os.path.isdir(curr_save_path):
            raise FileNotFoundError(f"Missing fold directory for testing: {curr_save_path}")

        train_loader = get_data(dataset, args.batch_size, args.exp_mode, "train", args.weighted_sampler)
        valid_loader = get_data(dataset, args.batch_size, args.exp_mode, "valid", args.weighted_sampler)
        test_loader = get_data(dataset, args.batch_size, args.exp_mode, "test", args.weighted_sampler) 

        # Perform Training
        if args.train: 
            # Model Initialization
            model = Model(args)

            # Trainer Initialization
            trainer = Trainer(args, model, curr_save_path)

            # Training starts
            print("Training the Model...")
            model = trainer.train(train_loader, valid_loader)

            print("Training completed!")

        if args.test: 
            print(f"Testing with Model - {curr_save_path} | test subject: {curr_fold}")

            # Log setting for the test performance
            score_log_file_path = os.path.join(save_path, "score.txt")            

            print("Score Log File: ", score_log_file_path)

            with open(score_log_file_path, "a") as score_log:
                acc, f_macro = test_predictions(args, test_loader, curr_save_path, score_log, curr_fold, label_map)

            acc_list.append(acc)
            # f_w_list.append(f_w)
            f_macro_list.append(f_macro)
            # f_micro_list.append(f_micro)



    # Final mean and std of models tested during this invocation.
    if args.test and acc_list:
        score_lines = [
            "",
            f" Model: {save_path} ",
            f"CV folds: {cv_start_fold}-{cv_end_fold} of {num_of_cv}",
            f"F1 Macro: mean={np.mean(f_macro_list):.7f}, std={np.std(f_macro_list):.7f}",
            f"Accuracy: mean={np.mean(acc_list):.7f}, std={np.std(acc_list):.7f}",
        ]
        score_str = os.linesep.join(score_lines) + os.linesep
        print(score_str)
        with open(os.path.join(save_path, "score.txt"), "a") as score_log:
            score_log.write(score_str)
            score_log.flush()

        print("Testing completed!")
