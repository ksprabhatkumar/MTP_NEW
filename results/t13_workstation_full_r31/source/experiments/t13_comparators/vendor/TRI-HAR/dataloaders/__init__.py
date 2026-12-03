from torch.utils.data import Dataset

import numpy as np
import os
import pickle

from .dataloader_OPPO_har import Opportunity_HAR_DATA
from .dataloader_PAMAP_har import PAMAP2_HAR_DATA
from .dataloader_SKODAR_har import SkodaR_HAR_DATA
from .dataloader_USCHAD_har import USC_HAD_HAR_DATA
from .dataloader_REALDISP_har import REALDISP_HAR_DATA
from .dataloader_DSADS_har import DSADS_HAR_DATA


data_dict = {"oppo"  : Opportunity_HAR_DATA,
             "pamap2": PAMAP2_HAR_DATA,
             "skodar": SkodaR_HAR_DATA, # not used
             "uschad": USC_HAD_HAR_DATA,
             "realdisp": REALDISP_HAR_DATA,
             "dsads": DSADS_HAR_DATA
             }

class data_set(Dataset):
    def __init__(self, dataset, flag, exp_mode): # args
        """
        # args : a dict , In addition to the parameters for building the model, the parameters for reading the data are also in here
        dataset : It should be implmented dataset object, it contarins train_x, train_y, vali_x,vali_y,test_x,test_y
        flag : (str) "train","test","valid"
        """
        self.flag = flag
        # self.load_all = args.load_all

        self.data_x = dataset.normalized_data_x     
        self.data_y = dataset.data_y               

        self._X_np = self.data_x.iloc[:, 1:-1].to_numpy(copy=False)
        y_np = self.data_y.to_numpy(copy=False)
        self._y_np = y_np.astype(int) if y_np.dtype != int else y_np

        
        if flag in ["train","valid"] or exp_mode in ["SOCV","FOCV"]:
            self.slidingwindows = dataset.train_slidingwindows
        else:
            self.slidingwindows = dataset.test_slidingwindows
        self.act_weights = dataset.act_weights

        # if self.args.representation_type in ["freq","time_freq"]:
        #     if flag in  ["train","vali"]:
        #         self.freq_path      = dataset.train_freq_path
        #         self.freq_file_name = dataset.train_freq_file_name
        #         if self.load_all :
        #             self.data_freq   = dataset.data_freq
        #     else:
        #         self.freq_path      = dataset.test_freq_path
        #         self.freq_file_name = dataset.test_freq_file_name
        #         self.load_all = False

        if self.flag == "train":
            # load train
            self.window_index =  dataset.train_window_index
            print("Train data number : ", len(self.window_index))


        elif self.flag == "valid":
            # load vali

            self.window_index =  dataset.vali_window_index
            print("Validation data number : ",  len(self.window_index))  


        else:
            # load test
            self.window_index = dataset.test_window_index
            print("Test data number : ", len(self.window_index))  
            
            
        all_labels = list(np.unique(dataset.data_y))
        to_drop = list(dataset.drop_activities)
        label = [item for item in all_labels if item not in to_drop]
        self.nb_classes = len(label)
        assert self.nb_classes==len(dataset.no_drop_activites)

        classes = dataset.no_drop_activites
        self.class_transform = {x: i for i, x in enumerate(classes)}
        self.class_back_transform = {i: x for i, x in enumerate(classes)}
        self.input_length = self.slidingwindows[0][2]-self.slidingwindows[0][1]
        self.channel_in = self.data_x.shape[1]-2

    def __getitem__(self, index):
        index = self.window_index[index]
        start_index = self.slidingwindows[index][1]
        end_index = self.slidingwindows[index][2]

        x = self._X_np[start_index:end_index, :]
        sample_x = np.expand_dims(x, 0)
        # sample_y = self.class_transform[self.data_y.iloc[start_index:end_index].mode().loc[0]]

        y_window = self._y_np[start_index:end_index]
        # Use bincount for fast majority voting
        majority_label = np.bincount(y_window).argmax()
        sample_y = self.class_transform[majority_label]

        return sample_x, sample_y

    def __len__(self):
        return len(self.window_index)
