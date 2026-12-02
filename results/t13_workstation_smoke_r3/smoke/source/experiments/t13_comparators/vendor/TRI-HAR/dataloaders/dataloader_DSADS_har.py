import os

import numpy as np
import pandas as pd

from dataloaders.dataloader_base import BASE_DATA


class DSADS_HAR_DATA(BASE_DATA):
    """
    Daily and Sports Activities Dataset (DSADS).

    The extracted UCI archive is organized as:
      data/a01..a19/p1..p8/s01..s60.txt

    Each text file is already one 5 second segment sampled at 25 Hz with
    125 rows and 45 columns:
      5 body units x (acc xyz, gyro xyz, mag xyz).
    """

    def __init__(self, args):
        locations = [
            ("torso", "T"),
            ("right_arm", "RA"),
            ("left_arm", "LA"),
            ("right_leg", "RL"),
            ("left_leg", "LL"),
        ]
        sensors = ["acc", "gyro", "mag"]
        axes = ["x", "y", "z"]

        self.col_names = [
            f"{sensor}_{axis}_{location}"
            for location, _ in locations
            for sensor in sensors
            for axis in axes
        ]

        self.pos_filter = [location for location, _ in locations]
        self.sensor_filter = sensors

        self.selected_cols = self.Sensor_filter_acoording_to_pos_and_type(
            args.pos_select, self.pos_filter, self.col_names, "position"
        )
        if self.selected_cols is None:
            self.selected_cols = self.Sensor_filter_acoording_to_pos_and_type(
                args.sensor_select, self.sensor_filter, self.col_names, "Sensor Type"
            )
        else:
            self.selected_cols = self.Sensor_filter_acoording_to_pos_and_type(
                args.sensor_select, self.sensor_filter, self.selected_cols, "Sensor Type"
            )

        self.label_map = [
            (1, "sitting"),
            (2, "standing"),
            (3, "lying_on_back"),
            (4, "lying_on_right_side"),
            (5, "ascending_stairs"),
            (6, "descending_stairs"),
            (7, "standing_in_elevator_still"),
            (8, "moving_around_in_elevator"),
            (9, "walking_in_parking_lot"),
            (10, "walking_treadmill_flat_4kmh"),
            (11, "walking_treadmill_incline_4kmh"),
            (12, "running_treadmill_8kmh"),
            (13, "exercising_on_stepper"),
            (14, "exercising_on_cross_trainer"),
            (15, "cycling_horizontal"),
            (16, "cycling_vertical"),
            (17, "rowing"),
            (18, "jumping"),
            (19, "playing_basketball"),
        ]
        self.drop_activities = []

        self.train_keys = list(range(1, 9))
        self.vali_keys = []
        self.test_keys = []

        self.exp_mode = args.exp_mode
        self.split_tag = "sub"

        self.all_keys = list(range(1, 9))
        self.LOCV_keys = [[subject] for subject in self.all_keys]
        self.sub_ids_of_each_sub = {subject: [] for subject in self.all_keys}

        self.labelToId = {int(label): idx for idx, (label, _) in enumerate(self.label_map)}
        self.all_labels = list(range(len(self.label_map)))
        self.drop_activities = [self.labelToId[i] for i in self.drop_activities]
        self.no_drop_activites = [item for item in self.all_labels if item not in self.drop_activities]

        super(DSADS_HAR_DATA, self).__init__(args)

    def load_all_the_data(self, root_path):
        print(" ----------------------- load all the data -------------------")

        segment_arrays = []
        sub_id_arrays = []
        subject_arrays = []
        label_arrays = []

        for activity in range(1, 20):
            activity_dir = os.path.join(root_path, f"a{activity:02d}")
            if not os.path.isdir(activity_dir):
                raise FileNotFoundError(f"Missing DSADS activity directory: {activity_dir}")

            for subject in range(1, 9):
                subject_dir = os.path.join(activity_dir, f"p{subject}")
                if not os.path.isdir(subject_dir):
                    raise FileNotFoundError(f"Missing DSADS subject directory: {subject_dir}")

                for segment in range(1, 61):
                    file_path = os.path.join(subject_dir, f"s{segment:02d}.txt")
                    if not os.path.exists(file_path):
                        raise FileNotFoundError(f"Missing DSADS segment file: {file_path}")

                    segment_data = np.loadtxt(file_path, delimiter=",", dtype=np.float32)
                    if segment_data.shape[1] != len(self.col_names):
                        raise ValueError(
                            f"Expected {len(self.col_names)} DSADS channels in {file_path}, "
                            f"got {segment_data.shape[1]}."
                        )

                    sub_id = subject * 10000 + activity * 100 + segment
                    label = self.labelToId[activity]
                    rows = segment_data.shape[0]

                    segment_arrays.append(segment_data)
                    sub_id_arrays.append(np.full(rows, sub_id, dtype=np.int32))
                    subject_arrays.append(np.full(rows, subject, dtype=np.int16))
                    label_arrays.append(np.full(rows, label, dtype=np.int16))
                    self.sub_ids_of_each_sub[subject].append(sub_id)

        sensor_values = np.concatenate(segment_arrays, axis=0)
        sub_ids = np.concatenate(sub_id_arrays)
        subjects = np.concatenate(subject_arrays)
        labels = np.concatenate(label_arrays)

        df_all = pd.DataFrame(sensor_values, columns=self.col_names)
        df_all["sub_id"] = sub_ids
        df_all["sub"] = subjects
        df_all["activity_id"] = labels
        df_all.set_index("sub_id", inplace=True)

        if self.selected_cols:
            df_all = df_all[self.selected_cols + ["sub", "activity_id"]]
        else:
            df_all = df_all[self.col_names + ["sub", "activity_id"]]

        data_y = df_all["activity_id"]
        data_x = df_all.drop(columns=["activity_id"])
        data_x.reset_index(inplace=True)

        return data_x, data_y
