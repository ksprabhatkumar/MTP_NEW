import copy

import torch.nn as nn

from .TinyHAR import TinyHAR_Model
from .deepconvlstm import DeepConvLSTM
from .location_wise import LocationWiseFeatureModel, normalize_location_groups
from .mc_cnn import MC_CNN
from .mlp_har import MLP_HAR
from .sa_har import SA_HAR


def _location_groups_from_args(args):
    total_streams = args.num_pos * args.num_sensor
    return normalize_location_groups(
        getattr(args, "location_groups", None),
        args.num_pos,
        total_streams,
    )


def _branch_input_shape(input_shape, streams_per_location):
    branch_shape = list(input_shape)
    branch_shape[3] = streams_per_location * 3
    return branch_shape


def _linear_classifier(num_classes):
    return lambda fused_dim: nn.Linear(fused_dim, num_classes)


class MLP_HAR_LocWise(LocationWiseFeatureModel):
    def __init__(self, input_shape, args):
        location_groups = _location_groups_from_args(args)
        streams_per_location = len(location_groups[0])
        branch_shape = _branch_input_shape(input_shape, streams_per_location)
        branch_args = copy.copy(args)
        branch_args.num_pos = 1
        branch_args.num_sensor = streams_per_location

        branch_model = MLP_HAR(branch_shape, branch_args)
        super().__init__(
            args,
            branch_model,
            branch_model.feature_dim,
            _linear_classifier(args.num_classes),
            location_groups=location_groups,
        )


class SA_HAR_LocWise(LocationWiseFeatureModel):
    def __init__(self, input_shape, nb_classes, config, args):
        location_groups = _location_groups_from_args(args)
        streams_per_location = len(location_groups[0])
        branch_shape = _branch_input_shape(input_shape, streams_per_location)

        branch_model = SA_HAR(branch_shape, nb_classes, config)

        def classifier_factory(fused_dim):
            return nn.Sequential(
                nn.Linear(fused_dim, 4 * nb_classes),
                nn.ReLU(),
                nn.Dropout(p=0.2),
                nn.Linear(4 * nb_classes, nb_classes),
            )

        super().__init__(
            args,
            branch_model,
            branch_model.feature_dim,
            classifier_factory,
            location_groups=location_groups,
        )


class DeepConvLSTM_LocWise(LocationWiseFeatureModel):
    def __init__(self, input_shape, nb_classes, config, args):
        location_groups = _location_groups_from_args(args)
        streams_per_location = len(location_groups[0])
        branch_shape = _branch_input_shape(input_shape, streams_per_location)

        branch_model = DeepConvLSTM(branch_shape, nb_classes, config)
        super().__init__(
            args,
            branch_model,
            branch_model.feature_dim,
            _linear_classifier(nb_classes),
            location_groups=location_groups,
        )


class MC_CNN_LocWise(LocationWiseFeatureModel):
    def __init__(self, input_shape, nb_classes, args):
        location_groups = _location_groups_from_args(args)
        streams_per_location = len(location_groups[0])
        branch_shape = _branch_input_shape(input_shape, streams_per_location)

        branch_model = MC_CNN(branch_shape, nb_classes)
        super().__init__(
            args,
            branch_model,
            branch_model.feature_dim,
            _linear_classifier(nb_classes),
            location_groups=location_groups,
        )


class TinyHAR_LocWise(LocationWiseFeatureModel):
    def __init__(self, input_shape, nb_classes, args):
        location_groups = _location_groups_from_args(args)
        streams_per_location = len(location_groups[0])
        branch_shape = _branch_input_shape(input_shape, streams_per_location)

        branch_model = TinyHAR_Model(branch_shape, nb_classes)
        super().__init__(
            args,
            branch_model,
            branch_model.feature_dim,
            _linear_classifier(nb_classes),
            location_groups=location_groups,
        )
