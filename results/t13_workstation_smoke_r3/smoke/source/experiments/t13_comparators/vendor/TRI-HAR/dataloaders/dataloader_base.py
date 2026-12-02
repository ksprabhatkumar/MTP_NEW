import pandas as pd
import numpy as np
import os
import random
# import pywt
import pickle
from tqdm import tqdm
import torch
from random import sample
from dataloaders.utils import Normalizer,components_selection_one_signal # ,mag_3_signals,PrepareWavelets,FiltersExtention
# freq1 = 0.3
# freq2 = 20


# ========================================       Data loader Base class               =============================
class BASE_DATA():

    def __init__(self, args):
        """
        data_path                      : Root directory of the data set
        freq_save_path                 : The path to save genarated Spectrogram. If the file has already been generated, Load it directly
        window_save_path               : The path to save genarated Window index. If the file has already been generated, Load it directly
                                         This could save time by avoiding generate them again.

        data_name (Str)                : the name of data set
                                       --->[TODO]

        freq (int)                     :Sampling Frequency of the correponding dataset
        representation_type (Str)      :  What kind of representation should be load 
                                       --->[time, freq, time_freq]

        difference  (Bool)             : Whether to calculate the first order derivative of the original data
        datanorm_type (Str)            : How to normalize the data 
                                       --->[standardization, minmax, per_sample_std, per_sample_minmax]

        load_all (Bool)                : This is for Freq representation data. Whether load all files in one time. this could save time by training, but it needs a lot RAM
        train_vali_quote (float)       : train vali split quote , default as 0.8

        windowsize                     :  the size of Sliding Window
        -------------------------------------------------------
		if training mode, The sliding step is 50% of the windowsize
        if test mode, The step is 10% of the windowsize. (It should be as one, But it results in to many window samples, it is difficult to generate the spectrogram)
        -------------------------------------------------------        
        drop_transition  (Bool)        : Whether to drop the transition parts between different activities
        wavelet_function (Str)         : Method to generate Spectrogram
                                       ---> []

        """
        self.data_path              = args.data_path
        # self.freq_save_path         = args.freq_save_path
        self.data_name              = args.data_name

        self.pkl_save_path          =  os.path.join("datasets", args.data_name, f"window_size_{args.windowsize}")

        if not os.path.exists(self.pkl_save_path):
            os.mkdir(self.pkl_save_path)
        # self.representation_type    = args.representation_type
        #assert self.data_name in []
        self.freq                   = args.sampling_freq  

        # self.difference             = args.difference
        self.filtering              = args.filtering
        self.freq1                  = args.freq1
        self.freq2                  = args.freq2
        # self.magnitude              = args.magnitude
        self.datanorm_type          = args.datanorm_type
        self.datanorm_scope         = getattr(args, "datanorm_scope", "triaxial_scalar")
        # self.load_all               = args.load_all
        self.train_vali_quote       = args.train_vali_quote
        self.windowsize             = args.windowsize
        self.drop_transition        = args.drop_transition
        # self.wavelet_function       = args.wavelet_function
        #self.wavelet_filtering      = args.wavelet_filtering
        #self.number_wavelet_filtering = args.number_wavelet_filtering


        # ======================= Load the Data =================================
        self.data_x, self.data_y = self.load_all_the_data(self.data_path)
        # data_x : sub_id, sensor_1, sensor_2,..., sensor_n , sub
        # data_y : activity_id   index:sub_id
        # update col_names
        self.col_names = list(self.data_x.columns)[1:-1]

        # # ======================= Differencing the Data =================================
        # if self.difference:
        #     print("Channel Augmentation : Differencing")
        #     self.data_x = self.differencing(self.data_x.set_index('sub_id').copy())

        # data_x : sub_id, sensor_1, sensor_2,..., sensor_n , sub


        # ======================== Filtering the Data =========================================
        if self.filtering:
            print("Channel Augmentation : Acc Gyro Gravitational Filtering")
            self.data_x = self.Sensor_data_noise_grav_filtering(self.data_x.set_index('sub_id'))

        # ======================== Mag the Data =====================================

        # if self.magnitude:
        #     print("Channel Augmentation : Magnitute Calculating for acc and Gyro")
        #     self.data_x.columns , columns_groups = self.regroup_and_reindex_all_cols(self.data_x.set_index('sub_id').copy())

        #     temp_columns = list(self.data_x.columns[1:-1])
        #     for cols in columns_groups:
        #         if len(cols)== 3:
        #             col1, col2, col3 = cols
        #             col = "_".join(col1.split("_")[:-1])+"_mag"
        #             temp_columns.append(col)
        #             self.data_x[col] = mag_3_signals(np.array(self.data_x[col1]),
        #                                              np.array(self.data_x[col2]),
        #                                              np.array(self.data_x[col3]))
        #     self.data_x = self.data_x[["sub_id"]+temp_columns+["sub"] ]
        

        # ======================= Generate the Sliding window for Train/Test =================================
        # train/test is different by the sliding step.
        if self.exp_mode == "LOCV":
            self.train_slidingwindows = self.get_the_sliding_index(self.data_x.copy(), self.data_y.copy(), "train")
            self.test_slidingwindows  = self.get_the_sliding_index(self.data_x.copy(), self.data_y.copy(), "test")

        elif self.exp_mode in ["SOCV","FOCV"]:
            # TODO: change to session specific sliding index split
            self.train_slidingwindows = self.get_the_sliding_index(self.data_x.copy(), self.data_y.copy(), "train")


        else: 
            raise ValueError("exp_mode: {self.exp_mode}")


        # # ----------------------- TODO ----------------------------------------
        # if self.representation_type in ["freq", "time_freq"]:
        #     print("------------freq representation is needed -----------------")
        #     assert self.freq_save_path is not None
        #     # train/test is different by the sliding step.
        #     self.genarate_spectrogram(flag = "train")
        #     self.genarate_spectrogram(flag = "test")

        #     if self.load_all:
        #         print("-------load all freq DATA --------")
        #         self.data_freq = {}
        #         for file in tqdm(self.train_freq_file_name):
        #             with open(os.path.join(self.train_freq_path,"{}.pickle".format(file)), 'rb') as handle:
        #                 sample_x = pickle.load(handle)
        #             self.data_freq[file] = sample_x


        # ----------------------- TODO ----------------------------------------
        if self.exp_mode in ["SOCV","FOCV"]:    # skodar
            self.num_of_cv = 5
            self.index_of_cv = 0
            self.step = int(len(self.train_slidingwindows)/self.num_of_cv)
            self.window_index_list = list(np.arange(len(self.train_slidingwindows)))
            random.shuffle(self.window_index_list)
            # if self.datanorm_type is not None:
            #     self.normalized_data_x = self.normalization(self.data_x.copy())
            # else:
            #     self.normalized_data_x = self.data_x.copy()

        elif self.exp_mode == "LOCV":
            self.num_of_cv = len(self.LOCV_keys)
            self.index_of_cv = 0

        else:
            self.num_of_cv = 1


    def update_train_val_test_keys(self):
        """
        It should be called at the begin of each iteration
        it will update:
        1. train_window_index
        2. vali_window_index
        3. test_window_index
        it will also:
        normalize the data , because each iteration uses different training data
        calculate the weights of each class
        """
        if self.exp_mode in ["Given", "LOCV"]:
            if self.exp_mode == "LOCV":
                print("Leave One Subject Out : Subject {} used as the test".format(self.index_of_cv+1))
                self.test_keys =  self.LOCV_keys[self.index_of_cv]
                self.train_keys = [key for key in self.all_keys if key not in self.test_keys]
                # update the index_of_cv for the next iteration
                self.index_of_cv = self.index_of_cv + 1

            # Normalization the data
            if self.datanorm_type is not None:
                train_vali_x = self.data_x[self.data_x[self.split_tag].isin(self.train_keys)]
                test_x = self.data_x[self.data_x[self.split_tag].isin(self.test_keys)]

                train_vali_x, test_x = self.normalization(train_vali_x, test_x)

                self.normalized_data_x = pd.concat([train_vali_x,test_x])
                self.normalized_data_x.sort_index(inplace=True)
            else:
                self.normalized_data_x = self.data_x.copy()

            # extend data by subjects
            all_test_keys = []
            if self.split_tag == "sub":
                for sub in self.test_keys:
                    all_test_keys.extend(self.sub_ids_of_each_sub[sub])
            else:
                all_test_keys = self.test_keys.copy()

            # -----------------test_window_index---------------------
            test_file_name = os.path.join(self.pkl_save_path,
                                            "{}_test_windowsize_{}_subject_{}_droptrans_{}_filtered_{}.pickle".format(
                                            self.data_name, 
                                            self.windowsize, 
                                            self.index_of_cv,
                                            self.drop_transition,
                                            self.filtering
                                            ))
            if os.path.exists(test_file_name):  # load from previously saved indices, or
                with open(test_file_name, 'rb') as handle:
                    self.test_window_index = pickle.load(handle)
            else:                               # generate new indices 
                self.test_window_index = []
                for index, window in enumerate(self.test_slidingwindows):
                    sub_id = window[0]
                    if sub_id in all_test_keys:
                        self.test_window_index.append(index)

                # save sliding window indices 
                with open(test_file_name, 'wb') as handle:
                    pickle.dump(self.test_window_index, handle, protocol=pickle.HIGHEST_PROTOCOL)

            # -----------------train_vali_window_index---------------------

            train_file_name = os.path.join(self.pkl_save_path,
                                            "{}_train_windowsize_{}_subject_{}_droptrans_{}_filtered_{}.pickle".format(
                                            self.data_name, 
                                            self.windowsize, 
                                            self.index_of_cv,
                                            self.drop_transition,
                                            self.filtering
                                            ))
            if os.path.exists(train_file_name):
                with open(train_file_name, 'rb') as handle:
                    train_vali_window_index = pickle.load(handle)
            else:
                train_vali_window_index = []
                for index, window in enumerate(self.train_slidingwindows):
                    sub_id = window[0]
                    if sub_id not in all_test_keys:
                        train_vali_window_index.append(index)
                
                # save sliding window indices 
                with open(train_file_name, 'wb') as handle:
                    pickle.dump(train_vali_window_index, handle, protocol=pickle.HIGHEST_PROTOCOL)

            random.shuffle(train_vali_window_index)
            self.train_window_index = train_vali_window_index[:int(self.train_vali_quote*len(train_vali_window_index))]
            self.vali_window_index = train_vali_window_index[int(self.train_vali_quote*len(train_vali_window_index)):]

        # TODO
        elif self.exp_mode in ["SOCV","FOCV"]:
            print("Overlapping random Experiment : The {} Part as the test".format(self.index_of_cv+1))
            start = self.index_of_cv * self.step
            if self.index_of_cv < self.num_of_cv-1:
                end = (self.index_of_cv+1) * self.step
            else:
                end = len(self.train_slidingwindows)

            train_vali_index = self.window_index_list[0:start] + self.window_index_list[end:len(self.window_index_list)]
            self.test_window_index = self.window_index_list[start:end] 

            cut = int(self.train_vali_quote * len(train_vali_index))
            self.train_window_index = train_vali_index[:cut]
            self.vali_window_index  = train_vali_index[cut:]

            # Ensure no overlap
            buffer_rows = 0 # int(0.5 * self.windowsize)

            # 1) Build a row-occupancy mask for TRAIN+VAL (with buffer)
            n_rows = len(self.data_x)  # assumes data_x is row-aligned to windows
            occupied = np.zeros(n_rows + buffer_rows + 1, dtype=bool)
            
            for wi in (self.train_window_index + self.vali_window_index):
                _, s, e = self.train_slidingwindows[wi]  # half-open [s, e)
                s_b = max(0, s, e, buffer_rows)
                e_b = min(occupied.size, e + buffer_rows)


            # 2) Keep only test windows that do NOT touch TRAIN+VAL rows
            kept_test = []
            dropped = 0
            for wi in self.test_window_index:
                _, s, e = self.train_slidingwindows[wi]
                if not occupied[s:e].any():
                    kept_test.append(wi)
                else:
                    dropped += 1

            self.test_window_index = kept_test


            # Generalization 
            if self.datanorm_type is not None:
                # 0) rows AFTER you have purged overlaps from test
                train_rows = self._rows_from_windows(self.train_slidingwindows, self.train_window_index)
                vali_rows  = self._rows_from_windows(self.train_slidingwindows, self.vali_window_index)
                test_rows  = self._rows_from_windows(self.train_slidingwindows, self.test_window_index)

                # 1) Slice raw frames
                train_x = self.data_x.iloc[train_rows, :].copy()
                vali_x  = self.data_x.iloc[vali_rows,  :].copy()
                test_x  = self.data_x.iloc[test_rows,  :].copy()

                # 2) Fit on TRAIN features only
                self.normalizer = Normalizer(self.datanorm_type, self.datanorm_scope)
                self.normalizer.fit(train_x.iloc[:, 1:-1])  # exclude sub_id (col 0) and last column (label/sub)

                # 3) Transform each split with the same normalizer
                def _tf(df):
                    feats = self.normalizer.normalize(df.iloc[:, 1:-1])
                    return pd.concat([df.iloc[:, 0], feats, df.iloc[:, -1]], axis=1)

                train_x_n = _tf(train_x)
                vali_x_n  = _tf(vali_x)  if len(vali_x)  else vali_x
                test_x_n  = _tf(test_x)  if len(test_x)  else test_x

                # 4) (Optional) keep a single normalized frame for downstream code that expects it
                self.normalized_data_x = pd.concat([train_x_n, vali_x_n, test_x_n]).sort_index()

            else:
                self.normalized_data_x = self.data_x.copy()



            self.index_of_cv = self.index_of_cv + 1


        else:
            raise NotImplementedError

        self.act_weights = self.update_classes_weight()


    def update_classes_weight(self):
        class_transform = {x: i for i, x in enumerate(self.no_drop_activites)}

        y_of_all_windows  = []
        # get all labels of all windows
        for index in self.train_window_index:

            start_index = self.train_slidingwindows[index][1]
            end_index = self.train_slidingwindows[index][2]

            y_of_all_windows.append(class_transform[self.data_y.iloc[start_index:end_index].mode().loc[0]])
        y_of_all_windows = np.array(y_of_all_windows)


        target_count = np.array([np.sum(y_of_all_windows == label) for label in set(y_of_all_windows)])
        weight_target = 1.0 / target_count
        weight_samples = np.array([weight_target[t] for t in y_of_all_windows])
        weight_samples = torch.from_numpy(weight_samples)
        weight_samples = weight_samples.double()


        print("[-] Target sampling weights: ", weight_target)


        return weight_samples

    def load_all_the_data(self, data_path):
        raise NotImplementedError

    # def Sensor_data_noise_grav_filtering(self, df):
    #     """
    #     An optimized version of the filtering function that uses groupby().apply()
    #     to reduce memory consumption and improve performance.

    #     df : sensor_1, sensor_2, sub
    #        index=sub_id
    #     """
    #     # --- Helper function to process each subject's data ---
    #     def _process_group(group):
    #         # Use a dictionary to build the new DataFrame, which is more efficient
    #         # than adding columns one by one.
    #         processed_cols = {}
    #         for col in group.columns:
    #             signal = group[col].values  # Get signal as a NumPy array

    #             if 'acc' in col and "diff" not in col:
    #                 # The 2nd output is body_acc
    #                 _, body_acc = components_selection_one_signal(
    #                     signal, self.freq1, self.freq2, self.freq
    #                 )
    #                 processed_cols[col] = body_acc
    #             elif 'gyro' in col and "diff" not in col:
    #                 # The 2nd output is body_gyro
    #                 _, body_gyro = components_selection_one_signal(
    #                     signal, self.freq1, self.freq2, self.freq
    #                 )
    #                 processed_cols[col] = body_gyro
    #             else:
    #                 # Keep the original signal if no specific processing is needed
    #                 processed_cols[col] = signal
            
    #         # Return a new DataFrame for this group, preserving the original index
    #         return pd.DataFrame(processed_cols, index=group.index)

    #     # --- Main logic ---
    #     # Get the names of the sensor columns (all but the last one)
    #     sensor_columns = list(df.columns)[:-1]

    #     # 1. Group the DataFrame by its index (sub_id).
    #     # 2. Select only the sensor columns for processing.
    #     # 3. Apply the helper function to each group. Pandas handles the iteration
    #     #    and stitches the results back together efficiently.
    #     filtered_sensors = df[sensor_columns].groupby(level=0, group_keys=False).apply(_process_group)

    #     # Re-attach the subject column ('sub') which was not processed
    #     filtered_data = pd.concat([filtered_sensors, df.iloc[:, -1]], axis=1)

    #     # Reset the index to match the original function's output format
    #     return filtered_data.reset_index()

    def Sensor_data_noise_grav_filtering(self, df):
        """
        df : sensor_1, sensor_2, sub
           index=sub_id
        """
        filtered_df = df.copy(deep=True)
        all_columns = list(df.columns)[:-1]
        #rest_columns = list(set(all_columns) - set(self.col_names))

        # filtered_data = []
        for sub_id in df.index.unique():
            # temp = df.loc[sub_id,all_columns]
            # filtered_temp = pd.DataFrame()
            sub_indices = filtered_df.index == sub_id
        
            for col in all_columns:
                is_acc = 'acc' in col and "diff" not in col
                is_gyro = 'gyro' in col and "diff" not in col
                
                if is_acc or is_gyro:
                    t_signal = filtered_df.loc[sub_indices, col].values 

                    if is_acc:
                        *_, grav_acc, body_acc = components_selection_one_signal(t_signal, self.freq1, self.freq2, self.freq) 
                    
                        # Store the result directly back into the filtered_df copy
                        filtered_df.loc[sub_indices, col] = body_acc

                    elif is_gyro:
                        # Only the body_gyro component is stored (3rd output)
                        # Assuming components_selection_one_signal returns (..., body_gyro)
                        *_, body_gyro = components_selection_one_signal(t_signal, self.freq1, self.freq2, self.freq)
                        
                        # Store the result directly back into the filtered_df copy
                        filtered_df.loc[sub_indices, col] = body_gyro

        return filtered_df.reset_index()




    # def differencing(self, df):
    #     # columns = [, "acc_x"..."acc_y", "sub"], index is sub_id
    #     # define the name for differenced columns
    #     all_columns = list(df.columns)[:-1]
    #     rest_columns = list(set(all_columns) - set(self.col_names))

    #     columns = ["diff_"+i for i in self.col_names]

    #     # The original data has been divided into segments by sub_id: a segment belongs to a same user 
    #     # There is no continuity between different segments, so diffrecne is only done within each segment

    #     # ALL data Diff
    #     diff_data = []
    #     for id in df.index.unique():
    #         diff_data.append(df.loc[id,self.col_names].diff())
    #     diff_data = pd.concat(diff_data)
    #     diff_data.columns = columns
    #     diff_data.fillna(method ="backfill",inplace=True)

    #     data = pd.concat([df.iloc[:,:-1],  diff_data], axis=1)
    #     #data = data[sorted(list(data.columns))]
    #     data = pd.concat([data, df.iloc[:,-1]], axis=1)

    #     return data.reset_index()

    def normalization(self, train_vali, test=None):
        train_vali_sensors = train_vali.iloc[:,1:-1]
        self.normalizer = Normalizer(self.datanorm_type, self.datanorm_scope)
        self.normalizer.fit(train_vali_sensors)
        train_vali_sensors = self.normalizer.normalize(train_vali_sensors)
        train_vali_sensors = pd.concat([train_vali.iloc[:,0],train_vali_sensors,train_vali.iloc[:,-1]], axis=1)
        if test is None:
            return train_vali_sensors
        else:
            test_sensors  = test.iloc[:,1:-1]
            test_sensors  = self.normalizer.normalize(test_sensors)
            test_sensors  =  pd.concat([test.iloc[:,0],test_sensors,test.iloc[:,-1]], axis=1)
            return train_vali_sensors, test_sensors

    def get_the_sliding_index(self, data_x, data_y , flag = "train"):
        """
        Because of the large amount of data, it is not necessary to store all the contents of the slidingwindow, 
        but only to access the index of the slidingwindow
        Each window consists of three parts: sub_ID , start_index , end_index
        The sub_ID ist used for train test split, if the subject train test split is applied
        """
        if os.path.exists(os.path.join(self.pkl_save_path,
                                       "{}_total_{}_drop_trans_{}_windowsize{}.pickle".format(self.data_name, 
                                                                                        flag, 
                                                                                        self.drop_transition,
                                                                                        self.windowsize))):
            print(f"----------------{flag} Dataset Sliding Window Indices generated -----------------------")
            with open(os.path.join(self.pkl_save_path,
                                   "{}_total_{}_drop_trans_{}_windowsize{}.pickle".format(self.data_name, 
                                                                                    flag, 
                                                                                    self.drop_transition,
                                                                                    self.windowsize)), 'rb') as handle:
                window_index = pickle.load(handle)
        else:
            print(f"------- Getting the {flag} Dataset Sliding Window Indices from pkl files -------------")

            data_y = data_y.reset_index()
            data_x["activity_id"] = data_y["activity_id"]

            # Split every transition between different activities, even within the same subject.
            if self.drop_transition:
                data_x['act_block'] = ((data_x['activity_id'].shift(1) != data_x['activity_id']) | (data_x['sub_id'].shift(1) != data_x['sub_id'])).astype(int).cumsum()
            # Split every transition only between different subjects
            else:
                data_x['act_block'] = (data_x['sub_id'].shift(1) != data_x['sub_id']).astype(int).cumsum()

            # freq         = self.freq   
            # windowsize   = self.windowsize

            if flag == "train":
                displacement = int(0.5 * self.windowsize)
                #drop_for_augmentation = int(0.2 * self.windowsize)
            elif flag == "test":
                # displacement = int(0.1 * self.windowsize)   #TODO: 0.5
                displacement = int(0.5 * self.windowsize)
                #drop_for_augmentation = 1

            window_index = []
            for index in data_x.act_block.unique():

                temp_df = data_x[data_x["act_block"]==index]
                assert len(temp_df["sub_id"].unique()) == 1
                sub_id = temp_df["sub_id"].unique()[0]
                start = temp_df.index[0]# + drop_for_augmentation 
                end   = start+self.windowsize

                while end <= temp_df.index[-1]+1:# + drop_for_augmentation :

                    if temp_df.loc[start:end-1,"activity_id"].mode().loc[0] not in self.drop_activities:
                        window_index.append([sub_id, start, end])

                    start = start + displacement
                    end   = start + self.windowsize

            with open(os.path.join(self.pkl_save_path,"{}_{}_drop_trans_{}_windowsize{}.pickle".format(self.data_name, flag, self.drop_transition, self.windowsize)), 'wb') as handle:
                pickle.dump(window_index, handle, protocol=pickle.HIGHEST_PROTOCOL)

        return window_index


    # def genarate_spectrogram(self, flag="train"):
    #     save_path = os.path.join(self.freq_save_path,self.data_name)
    #     if not os.path.exists(save_path):
    #         os.mkdir(save_path)

    #     if flag == "train":
    #         displacement = int(0.5 * self.windowsize)
    #         slidingwindows = self.train_slidingwindows
    #         self.train_freq_path = os.path.join(save_path,"diff_{}_window_{}_step_{}_drop_trans_{}".format(self.difference, self.windowsize,displacement, self.drop_transition))
    #         freq_path = self.train_freq_path
    #     elif flag == "test":
    #         displacement = int(0.1 * self.windowsize)
    #         slidingwindows = self.test_slidingwindows
    #         self.test_freq_path = os.path.join(save_path,"diff_{}_window_{}_step_{}_drop_trans_{}".format(self.difference, self.windowsize, displacement, self.drop_transition))
    #         freq_path = self.test_freq_path




    #     if os.path.exists(freq_path):
    #         print("----------------------- file are generated -----------------------")
    #         if flag == "train":
    #             with open(os.path.join(freq_path,"freq_file_name.pickle"), 'rb') as handle:
    #                 self.train_freq_file_name = pickle.load(handle)
    #         else:
    #             with open(os.path.join(freq_path,"freq_file_name.pickle"), 'rb') as handle:
    #                 self.test_freq_file_name = pickle.load(handle)

    #     else:
    #         print("----------------------- spetrogram generating for {} -----------------------".format(flag))
    #         os.mkdir(freq_path)

    #         scales1 = np.arange(1, self.freq + 1) 

    #         totalscal = self.freq 
    #         fc = pywt.central_frequency(self.wavename)#计算小波函数的中心频率
    #         cparam = 2 * fc * totalscal  #常数c
    #         scales2 = cparam/np.arange(totalscal,0,-1) #为使转换后的频率序列是一等差序列，尺度序列必须取为这一形式（也即小波尺度）

    #         if self.windowsize >= 60 and "synthetic" not in self.data_name:
    #             l_scale = 2
    #         else:
    #             l_scale = 1

    #         if self.freq >=40 and "synthetic" not in self.data_name:
    #             f_scale = 2
    #         else:
    #             f_scale = 1

    #         if f_scale>1 or l_scale>1:
    #             resize_flag = True
    #         else:
    #             resize_flag = False
            

    #         freq_file_name = []

    #         temp_data = self.normalization(self.data_x.copy())
    #         for window in slidingwindows:
    #             sub_id = window[0]
    #             start_index = window[1]
    #             end_index = window[2]
	
    #             name = "{}_{}_{}".format(sub_id,start_index,end_index)
    #             freq_file_name.append(name)

    #             sample_x = temp_data.iloc[start_index:end_index,1:-1].values
    #             scalogram = []

    #             for j in range(sample_x.shape[1]):
    #                 if self.difference and j>= int(sample_x.shape[1]/2):
    #                     [cwtmatr, frequencies] = pywt.cwt(sample_x[:,j],   scales2,  self.wavename, sampling_period = 1.0/self.freq)#连续小波变换模块
    #                 else:
    #                     [cwtmatr, frequencies] = pywt.cwt(sample_x[:,j],   scales1,  self.wavename, sampling_period = 1.0/self.freq)#连续小波变换模块
    #                 if resize_flag:
    #                     cwtmatr = resize(cwtmatr, (int(self.freq/f_scale), int(self.windowsize/l_scale)), mode = 'constant')
    #                 scalogram.append(cwtmatr)

    #             scalogram = np.stack(scalogram)

    #             with open(os.path.join(freq_path,"{}.pickle".format(name)), 'wb') as handle:
    #                 pickle.dump(scalogram, handle, protocol=pickle.HIGHEST_PROTOCOL)

    #         with open(os.path.join(freq_path,"freq_file_name.pickle"), 'wb') as handle:
    #             pickle.dump(freq_file_name, handle, protocol=pickle.HIGHEST_PROTOCOL)
    #         if flag == "train":
    #             self.train_freq_file_name = freq_file_name
    #         else:
    #             self.test_freq_file_name = freq_file_name

    def Sensor_filter_acoording_to_pos_and_type(self, select, filter, all_col_names, filtertype):
        """
        select  (list or None): What location should be chosen
        filter  (list or None): whether all sensors can be filtered 
        all_col_names     (list)  : Columns currently available for Filtering
        """ 
        if filter is not None:
            filter = [d.lower() for d in filter]
        if select is not None:
            if filter is None:
                raise Exception('This dataset cannot be selected by sensor {}!'.format(filtertype))
            else:
                col_names = []
                for col in all_col_names:
                    selected = False
                    for one_select in select:
                        assert one_select in filter
                        if one_select in col.lower():
                            selected = True
                    if selected:
                        col_names.append(col)
                return col_names
        else:
            return None

    def regroup_and_reindex_all_cols(self, df):
        columns = df.columns[:-1]
        # big gourps
        groups = {}
        for col in columns:
            index = col.split("_")[-1]
            if index in groups.keys():
                groups[index].append(col)
            else:
                groups[index] = [col]
        # sub_groups
        index = 1
        columns_mapping = {}
        columns_groups = []
        for key in groups.keys():
            cols = groups[key]
            cols_set = []
            for col in cols:
                cols_set.append(col.split("_")[0])
            cols_set = set(cols_set)

            for col_begin in cols_set:
                sub_groups= []
                for col in cols:
                    if col.split("_")[0]==col_begin:
                        columns_mapping[col] = "_".join(col.split("_")[:-1])+"_"+str(index)
                        sub_groups.append("_".join(col.split("_")[:-1])+"_"+str(index))
                index= index+1
                if col_begin in ["acc","gyro","gravacc"]:
                    columns_groups.append(sub_groups)
        columns = ["sub_id"]+[columns_mapping[col] for col in df.columns[:-1]] + ["sub"]
        return columns,columns_groups
    
    def _rows_from_windows(self, windows, window_index_list):
        """Expand window indices into sorted unique row indices [start:end)."""
        rows = set()
        for wi in window_index_list:
            _, s, e = windows[wi]
            rows.update(range(s, e))
        return sorted(rows)
    