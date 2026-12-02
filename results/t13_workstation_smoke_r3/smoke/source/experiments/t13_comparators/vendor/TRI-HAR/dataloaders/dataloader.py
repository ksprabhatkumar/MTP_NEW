import os
import pickle
import numpy as np
import pandas as pd
import random
from collections import Counter
from torch.utils.data import DataLoader
from torch.utils.data.sampler import WeightedRandomSampler
from sklearn.model_selection import train_test_split

from dataloaders import data_set

def get_data(dataset, batch_size, exp_mode, flag="train", weighted_sampler = False):
    if flag == 'train':
        shuffle_flag = True 
    else:
        shuffle_flag = False

    dataset  = data_set(dataset,flag,exp_mode)
    if weighted_sampler and flag == 'train':

        sampler = WeightedRandomSampler(
            dataset.act_weights, len(dataset.act_weights)
        )

        data_loader = DataLoader(dataset, 
                                    batch_size   =  batch_size,
                                    #shuffle      =  shuffle_flag,
                                    num_workers  =  0,
                                    sampler=sampler,
                                    drop_last    =  False)
    else:
        data_loader = DataLoader(dataset, 
                                    batch_size   =  batch_size,
                                    shuffle      =  shuffle_flag,
                                    num_workers  =  0,
                                    drop_last    =  False)
    return data_loader

