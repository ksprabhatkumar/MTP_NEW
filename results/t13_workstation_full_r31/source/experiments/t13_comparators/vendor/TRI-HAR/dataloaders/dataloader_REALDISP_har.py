import pandas as pd
import numpy as np
import os

from dataloaders.dataloader_base import BASE_DATA

# ================================= REALDISP HAR DATASET ============================================
class REALDISP_HAR_DATA(BASE_DATA):
    """
    REALDISP Dataset: Real-world, real-time activity recognition dataset.

    BASIC INFO ABOUT THE DATA:
    ---------------------------------
    The dataset was collected from 17 users performing 34 activities.
    This dataloader uses data from 7 of those users (ID 11 to 17).

    The data is pre-processed into feature vectors. Each instance corresponds to a
    time window and contains 600 features. These features are derived from various
    sensors, but the raw sensor data is not provided directly. The features are split
    across three files per user (x, y, z), each containing 200 features.

    - 17 subjects (users)
    - 33 activities

    The data for each subject is contained in four files:
    - data_x1_test_{id}.csv: features 1-200
    - data_y1_test_{id}.csv: features 201-400
    - data_z1_test_{id}.csv: features 401-600
    - answers_test_{id}.csv: activity labels for each sample
    """
    def __init__(self, args):
        """
        args:
            data_path (str): Root directory of the dataset.
            ... (other arguments from BASE_DATA)
        """
        all_columns=["Timestamp (second)"," Timestamp (microsecond)",
                     # Position: RLA
                     "RLA_ACC_X", "RLA_ACC_Y", "RLA_ACC_Z", "RLA_GYRO_X", "RLA_GYRO_Y", "RLA_GYRO_Z", 
                     "RLA_MAG_X", "RLA_MAG_Y", "RLA_MAG_Z", "RLA_QUAT_1", "RLA_QUAT_2", "RLA_QUAT_3", "RLA_QUAT_4",
                     # Position: LLA
                     "LLA_ACC_X", "LLA_ACC_Y", "LLA_ACC_Z", "LLA_GYRO_X", "LLA_GYRO_Y", "LLA_GYRO_Z", 
                     "LLA_MAG_X", "LLA_MAG_Y", "LLA_MAG_Z", "LLA_QUAT_1", "LLA_QUAT_2", "LLA_QUAT_3", "LLA_QUAT_4",
                     # Position: RUA
                     "RUA_ACC_X", "RUA_ACC_Y", "RUA_ACC_Z", "RUA_GYRO_X", "RUA_GYRO_Y", "RUA_GYRO_Z", 
                     "RUA_MAG_X", "RUA_MAG_Y", "RUA_MAG_Z", "RUA_QUAT_1", "RUA_QUAT_2", "RUA_QUAT_3", "RUA_QUAT_4",
                     # Position: LUA
                     "LUA_ACC_X", "LUA_ACC_Y", "LUA_ACC_Z", "LUA_GYRO_X", "LUA_GYRO_Y", "LUA_GYRO_Z", 
                     "LUA_MAG_X", "LUA_MAG_Y", "LUA_MAG_Z", "LUA_QUAT_1", "LUA_QUAT_2", "LUA_QUAT_3", "LUA_QUAT_4",
                     # Position: LT
                     "LT_ACC_X", "LT_ACC_Y", "LT_ACC_Z", "LT_GYRO_X", "LT_GYRO_Y", "LT_GYRO_Z", 
                     "LT_MAG_X", "LT_MAG_Y", "LT_MAG_Z", "LT_QUAT_1", "LT_QUAT_2", "LT_QUAT_3", "LT_QUAT_4",
                     # Position: RT
                     "RT_ACC_X", "RT_ACC_Y", "RT_ACC_Z", "RT_GYRO_X", "RT_GYRO_Y", "RT_GYRO_Z", 
                     "RT_MAG_X", "RT_MAG_Y", "RT_MAG_Z", "RT_QUAT_1", "RT_QUAT_2", "RT_QUAT_3", "RT_QUAT_4",
                     # Position: LC
                     "LC_ACC_X", "LC_ACC_Y", "LC_ACC_Z", "LC_GYRO_X", "LC_GYRO_Y", "LC_GYRO_Z", 
                     "LC_MAG_X", "LC_MAG_Y", "LC_MAG_Z", "LC_QUAT_1", "LC_QUAT_2", "LC_QUAT_3", "LC_QUAT_4",
                     # Position: RC
                     "RC_ACC_X", "RC_ACC_Y", "RC_ACC_Z", "RC_GYRO_X", "RC_GYRO_Y", "RC_GYRO_Z", 
                     "RC_MAG_X", "RC_MAG_Y", "RC_MAG_Z", "RC_QUAT_1", "RC_QUAT_2", "RC_QUAT_3", "RC_QUAT_4",
                     # Position: BACK
                     "BACK_ACC_X", "BACK_ACC_Y", "BACK_ACC_Z", "BACK_GYRO_X", "BACK_GYRO_Y", "BACK_GYRO_Z", 
                     "BACK_MAG_X", "BACK_MAG_Y", "BACK_MAG_Z", "BACK_QUAT_1", "BACK_QUAT_2", "BACK_QUAT_3", "BACK_QUAT_4",
                     # Label
                     "activity_id"]
        
        self.used_cols = [i for i in range(120) if i not in [0, 1]] # 0:"Timestamp (second)"," 1: Timestamp (microsecond)"

        self.col_names    =  []
        for index in self.used_cols:
            self.col_names.append(all_columns[index])

        self.pos_filter         = None
        self.sensor_filter      = ["ACC","GYRO","MAG","QUAT"]

        # selected_cols will be updated according to user settings. User have to set -- args.pos_select, args.sensor_select---
        self.selected_cols      = None
        # Filtering channels according to the Position
        self.selected_cols      = self.Sensor_filter_acoording_to_pos_and_type(args.pos_select, self.pos_filter, self.col_names, "position")
        # Filtering channels according to the Sensor Type
        if self.selected_cols is None:
            self.selected_cols  = self.Sensor_filter_acoording_to_pos_and_type(args.sensor_select, self.sensor_filter, self.col_names, "Sensor Type")
        else:
            self.selected_cols  = self.Sensor_filter_acoording_to_pos_and_type(args.sensor_select, self.sensor_filter, self.selected_cols, "Sensor Type")


        # Label map for the 34 activities
        self.label_map = [
            (0, 'Other'),
            (1, 'Walking'), 
            (2, 'Jogging'), 
            (3, 'Running'), 
            (4, 'Jump up'),
            (5, 'Jump front & back'), 
            (6, 'Jump sideways'), 
            (7, 'Jump leg/arms open/closed'),
            (8, 'Jump rope'), 
            (9, 'Trunk twist (arms outstretched)'),
            (10, 'Trunk twist (elbows bended)'),
            (11, 'Waist bends forward'), 

            (12, 'Waist rotation'), 
            (13, 'Waist bends (reach foot with opposite hand)'),
            (14, 'Reach heels backwards'), 
            (15, 'Lateral bend'), 
            (16, 'Lateral bend arm up'),
            (17, 'Repetitive forward stretching'), 
            (18, 'Upper trunk and lower body opposite twist'), 
            (19, 'Arms lateral elevation'),
            (20, 'Arms frontal elevation'), 
            (21, 'Frontal hand claps'), 
            (22, 'Arms frontal crossing'),

            (23, 'Shoulders high amplitude rotation'), 
            (24, 'Shoulders low amplitude rotation'), 
            (25, 'Arms inner rotation'),
            (26, 'Knees (alternatively) to the breast'), 
            (27, 'Heels (alternatively) to the backside'), 
            (28, 'Knees bending (crouching)'),
            (29, 'Knees (alternatively) bend forward'), 
            (30, 'Rotation on the knees'), 
            (31, 'Rowing'),
            (32, 'Elliptic bike'), 
            (33, 'Cycling')
        ]
        self.drop_activities = [0]

        # Can initially be empty
        self.train_keys = []
        self.vali_keys = []
        self.test_keys = []

        self.exp_mode = args.exp_mode
        if self.exp_mode == "LOCV":
            self.split_tag = "sub"
        else:
            self.split_tag = "sub_id"

        # Define subject keys
        self.all_keys = [1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17, 18, 19, 20]
        self.LOCV_keys = [[1,2,3,4], 
                          [5,6,7,8], 
                          [9,10,11,12], 
                          [13,14,15,16,17], 
                          [18,19,20]
                          ]
        self.sub_ids_of_each_sub = {key: [] for key in self.all_keys}

        self.file_encoding = {
            'subject1_ideal.log':11, 'subject1_self.log':12,
            'subject2_ideal.log':21, 'subject2_self.log':22,
            'subject3_ideal.log':31, 'subject3_self.log':32,
            'subject4_ideal.log':41,  'subject4_self.log':42,
            'subject5_ideal.log':51,  'subject5_self.log':52, 
            'subject6_ideal.log':61,  'subject6_self.log':62,
            'subject7_ideal.log':71,  'subject7_self.log':72,
            'subject8_ideal.log':81,  'subject8_self.log':82,
            'subject9_ideal.log':91,  'subject9_self.log':92,
            'subject10_ideal.log':101,  'subject10_self.log':102,
            'subject11_ideal.log':111,  'subject11_self.log':112,
            'subject12_ideal.log':121,  'subject12_self.log':122,
            'subject13_ideal.log':131,  'subject13_self.log':132,
            'subject14_ideal.log':141,  'subject14_self.log':142,
            'subject15_ideal.log':151,  'subject15_self.log':152,
            'subject16_ideal.log':161,  'subject16_self.log':162,
            'subject17_ideal.log':171,  'subject17_self.log':172,
            'subject2_mutual4.log':184, 'subject2_mutual5.log':185, 'subject2_mutual6.log':186, 'subject2_mutual7.log':187, # subject 2 - mutual : as subject 18
            'subject5_mutual4.log':194, 'subject5_mutual5.log':195, 'subject5_mutual6.log':196, 'subject5_mutual7.log':197,  # subject 5 - mutual : as subject 19
            'subject15_mutual4.log':204, 'subject15_mutual5.log':205, 'subject15_mutual6.log':206, 'subject15_mutual7.log':207,  # subject 15 - mutual : as subject 20
        }

        self.labelToId = {int(x[0]): i for i, x in enumerate(self.label_map)}
        self.all_labels = list(range(len(self.label_map)))

        self.drop_activities = [self.labelToId[i] for i in self.drop_activities]
        self.no_drop_activites = [item for item in self.all_labels if item not in self.drop_activities]

        super(REALDISP_HAR_DATA, self).__init__(args)

    def load_all_the_data(self, data_path):
        print(" ----------------------- loading all the data -------------------")
        	 
        file_list = os.listdir(data_path)
        file_list = sorted([file for file in file_list if file[-3:]=="log"]) # in total , it should be 24

        assert len(file_list) == 46

        df_list = []
        # dtypes = {col: np.float32 for col in self.col_names[:-1]}
        # dtypes[self.col_names[-1]] = np.int32

        for file in file_list:
            sub_data = pd.read_table(os.path.join(data_path, file), header=None, usecols=self.used_cols,
                                     # dtype = dtypes
                                     )
            # sub_data = sub_data.iloc[:,self.used_cols]
            sub_data.columns = self.col_names

            # interpolation for missing values
            sub_data.interpolate(method='linear', limit_direction='both', inplace=True)
            sub_id = int(self.file_encoding[file])
            sub = sub_id // 10
            sub_data['sub_id'] = sub_id
            sub_data['sub'] = sub


            if sub not in self.sub_ids_of_each_sub.keys():
                self.sub_ids_of_each_sub[sub] = []
            self.sub_ids_of_each_sub[sub].append(sub_id)

            df_list.append(sub_data)

        # all data
        df_all = pd.concat(df_list, ignore_index=True, copy=False)
        del df_list
        # Downsampling 
        df_all.reset_index(drop=True,inplace=True)
        index_list = list(np.arange(0,df_all.shape[0],2))
        df_all = df_all.iloc[index_list]

        df_all.set_index('sub_id', inplace=True) # memory 

        # reorder the columns as sensor1, sensor2... sensorn, sub, activity_id
        if self.selected_cols:
            cols = self.selected_cols + ["sub", "activity_id"]
        else:
            cols = self.col_names[:-1] + ["sub", "activity_id"]

        df_all = df_all.loc[:, cols]
        # label transformation
        df_all["activity_id"] = df_all["activity_id"].replace(self.labelToId)

        data_y = df_all["activity_id"]
        data_x = df_all.drop(columns=["activity_id"])

        del df_all

        data_x.reset_index(inplace=True)

        return data_x, data_y