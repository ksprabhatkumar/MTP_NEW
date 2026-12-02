import torch
import torch.nn as nn
import math

class MC_CNN(nn.Module):
    def __init__(self, input_shape, nb_classes):
        super(MC_CNN, self).__init__()

        self.in_channels = input_shape[1]    # =1
        self.window_size = input_shape[2]    # T
        self.nb_channels = input_shape[3]    # C
        self.nb_classes = nb_classes

        pool_filter_size = 2  
        pad5 = (5 // 2, 0)
        pad3 = (3 // 2, 0)

        # ---------- Convolutional feature extractor ----------
        self.block1 = nn.Sequential(
            nn.Conv2d(self.in_channels, 50, (5,1), padding=pad5),
            nn.ReLU(inplace=True),
            nn.BatchNorm2d(50),
            nn.MaxPool2d(kernel_size=(pool_filter_size,1), stride=(pool_filter_size,1))
        )

        self.block2 = nn.Sequential(
            nn.Conv2d(50, 40, (5,1), padding=pad5),
            nn.ReLU(inplace=True),
            nn.BatchNorm2d(40),
            nn.MaxPool2d(kernel_size=(pool_filter_size,1), stride=(pool_filter_size,1))
        )

        self.block3 = nn.Sequential(
            nn.Conv2d(40, 20, (3,1), padding=pad3),  
            nn.ReLU(inplace=True),
            nn.BatchNorm2d(20)
        )

        # T_out = floor(T / (pool * pool))
        T_after = math.floor(self.window_size / (pool_filter_size * pool_filter_size))
        flatten_size = 20 * self.nb_channels * T_after

        self.sensor_unif = nn.Linear(flatten_size, 400)
        self.relu = nn.ReLU()
        self.feature_dim = 400
        self.out = nn.Linear(400, self.nb_classes)
        self.dropout = nn.Dropout(0.25)

    def forward_features(self, x):
        B = x.size(0)

        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)         # [B, 20, T2, C]

        # Flatten ----------------
        x = x.reshape(B, -1)       # [B, flatten_size]
        x = self.dropout(x)

        # Fully connected ---------
        x = self.relu(self.sensor_unif(x))   # [B, 400]
        return x

    def classify_features(self, x):
        return self.out(x)

    def forward(self, x):
        out = self.classify_features(self.forward_features(x))

        return out
