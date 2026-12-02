import ast

import torch
import torch.nn as nn
import torch.nn.functional as F


def default_location_groups(num_locations, total_streams):
    if total_streams % num_locations != 0:
        raise ValueError(
            "Default location grouping expects the total number of triaxial streams to be divisible "
            "by the number of IMU locations."
        )

    streams_per_location = total_streams // num_locations
    return [
        list(range(location_idx * streams_per_location, (location_idx + 1) * streams_per_location))
        for location_idx in range(num_locations)
    ]


def normalize_location_groups(location_groups, num_locations, total_streams):
    if location_groups is None:
        return default_location_groups(num_locations, total_streams)

    if isinstance(location_groups, str):
        location_groups = ast.literal_eval(location_groups)

    groups = [[int(index) for index in group] for group in location_groups]
    if len(groups) != num_locations:
        raise ValueError(
            f"location_groups must contain exactly {num_locations} groups; got {len(groups)}."
        )

    flat_groups = [index for group in groups for index in group]
    if len(set(flat_groups)) != len(flat_groups):
        raise ValueError("location_groups must not contain duplicate assignments.")
    if any(index < 0 for index in flat_groups):
        raise ValueError("location_groups must use non-negative indices.")

    total_raw_channels = total_streams * 3
    if len(flat_groups) == total_streams:
        vector_groups = groups
        if any(index >= total_streams for index in flat_groups):
            raise ValueError(
                f"Vector-stream location_groups must index the range [0, {total_streams - 1}]."
            )
    elif len(flat_groups) == total_raw_channels:
        if any(index >= total_raw_channels for index in flat_groups):
            raise ValueError(
                f"Raw-channel location_groups must index the range [0, {total_raw_channels - 1}]."
            )

        vector_groups = []
        for group in groups:
            if len(group) % 3 != 0:
                raise ValueError("Raw-channel location_groups must contain full xyz triplets.")

            vector_group = []
            for start in range(0, len(group), 3):
                triplet = group[start:start + 3]
                expected_triplet = list(range(triplet[0], triplet[0] + 3))
                if triplet[0] % 3 != 0 or triplet != expected_triplet:
                    raise ValueError(
                        "Raw-channel location_groups must be specified as contiguous xyz triplets."
                    )
                vector_group.append(triplet[0] // 3)
            vector_groups.append(vector_group)
    else:
        raise ValueError(
            "location_groups must list either one index per triaxial stream or all raw xyz channel indices."
        )

    flattened_vector_groups = [index for group in vector_groups for index in group]
    if sorted(flattened_vector_groups) != list(range(total_streams)):
        raise ValueError(
            "location_groups must cover every triaxial stream exactly once before location-wise encoding."
        )

    streams_per_location = len(vector_groups[0])
    if streams_per_location == 0:
        raise ValueError("Each location group must contain at least one triaxial stream.")
    if any(len(group) != streams_per_location for group in vector_groups):
        raise ValueError(
            "Batched location-wise processing requires each location group to contain the same number "
            "of triaxial streams."
        )

    return vector_groups


class LocationConcatFusion(nn.Module):
    def __init__(self, num_locations, feature_dim):
        super().__init__()
        self.num_locations = num_locations
        self.feature_dim = feature_dim
        self.output_dim = num_locations * feature_dim

    def forward(self, x):
        if x.ndim != 3:
            raise ValueError(f"Expected per-location features [B, L, d], got {tuple(x.shape)}.")
        return x.reshape(x.size(0), -1).contiguous()


class LocationBottleneckConcatFusion(nn.Module):
    def __init__(self, num_locations, feature_dim, bottleneck_dim, negative_slope):
        super().__init__()
        if bottleneck_dim <= 0:
            raise ValueError(f"location_bottleneck_dim must be positive, got {bottleneck_dim}.")
        self.num_locations = num_locations
        self.feature_dim = feature_dim
        self.bottleneck_dim = bottleneck_dim
        self.negative_slope = negative_slope
        self.output_dim = num_locations * bottleneck_dim
        self.projection = nn.Linear(feature_dim, bottleneck_dim)

    def forward(self, x):
        if x.ndim != 3:
            raise ValueError(f"Expected per-location features [B, L, d], got {tuple(x.shape)}.")
        x = self.projection(x)
        x = F.leaky_relu(x, negative_slope=self.negative_slope)
        return x.reshape(x.size(0), -1).contiguous()


class LocationMeanMaxFusion(nn.Module):
    def __init__(self, num_locations, feature_dim):
        super().__init__()
        self.num_locations = num_locations
        self.feature_dim = feature_dim
        self.output_dim = 2 * feature_dim

    def forward(self, x):
        if x.ndim != 3:
            raise ValueError(f"Expected per-location features [B, L, d], got {tuple(x.shape)}.")
        x_mean = x.mean(dim=1)
        x_max = x.max(dim=1).values
        return torch.cat((x_mean, x_max), dim=1).contiguous()


def build_location_fusion(args, num_locations, feature_dim, negative_slope=0.2):
    fusion_name = getattr(args, "location_fusion", "concat")
    if fusion_name == "concat":
        return LocationConcatFusion(num_locations, feature_dim)
    if fusion_name == "bottleneck_concat":
        bottleneck_dim = int(getattr(args, "location_bottleneck_dim", 256))
        return LocationBottleneckConcatFusion(num_locations, feature_dim, bottleneck_dim, negative_slope)
    if fusion_name == "mean_max":
        return LocationMeanMaxFusion(num_locations, feature_dim)
    raise ValueError(f"Unsupported location fusion mode: {fusion_name}")


class LocationWiseFeatureModel(nn.Module):
    """
    Shared-weight location-wise wrapper for non-equivariant HAR baselines.

    Inputs are grouped by physical IMU location before any baseline channel-mixing layer runs.
    The same baseline branch encodes each location independently, and branch features are fused
    only after that per-location representation has been formed.
    """

    def __init__(self, args, branch_model, branch_feature_dim, classifier_factory, location_groups=None):
        super().__init__()
        self.args = args
        self.num_pos = args.num_pos
        self.num_sensor = args.num_sensor
        self.total_streams = self.num_pos * self.num_sensor
        self.location_groups = location_groups or normalize_location_groups(
            getattr(args, "location_groups", None),
            self.num_pos,
            self.total_streams,
        )
        self.num_locations = len(self.location_groups)
        self.streams_per_location = len(self.location_groups[0])
        self.branch_feature_dim = branch_feature_dim

        self.register_buffer(
            "location_group_index",
            torch.tensor(self.location_groups, dtype=torch.long),
        )

        self.branch_model = branch_model
        self.location_fusion = build_location_fusion(
            args,
            self.num_locations,
            self.branch_feature_dim,
            getattr(args, "negative_slope", 0.2),
        )
        self.classifier = classifier_factory(self.location_fusion.output_dim)

    def group_input_by_location(self, x):
        if x.ndim == 5:
            grouped_x = x.contiguous()
        elif x.ndim == 4:
            if x.shape[1] != 1:
                raise ValueError(
                    "Raw location-wise baseline inputs must follow [B, 1, T, D]. "
                    "For pre-grouped input, pass [B, L, T, S_loc, 3]."
                )

            expected_dim = self.total_streams * 3
            if x.shape[-1] != expected_dim:
                raise ValueError(
                    f"Expected the raw flattened channel dimension to be {expected_dim}, got {x.shape[-1]}."
                )

            x_triplets = x.reshape(x.size(0), x.size(2), self.total_streams, 3)
            grouped_x = x_triplets[:, :, self.location_group_index, :]
            grouped_x = grouped_x.permute(0, 2, 1, 3, 4).contiguous()
        else:
            raise ValueError(
                "Location-wise baselines expect either raw input [B, 1, T, D] or "
                "grouped input [B, L, T, S_loc, 3]."
            )

        if grouped_x.shape[1] != self.num_locations:
            raise ValueError(
                f"Expected {self.num_locations} grouped locations, got {grouped_x.shape[1]}."
            )
        if grouped_x.shape[3] != self.streams_per_location or grouped_x.shape[4] != 3:
            raise ValueError(
                "Grouped inputs must have shape [B, L, T, S_loc, 3] with the configured number "
                f"of triaxial streams per location ({self.streams_per_location})."
            )

        return grouped_x

    def flatten_location_batch(self, grouped_x):
        batch_size, num_locations, time_length, streams_per_location, xyz_dim = grouped_x.shape
        if xyz_dim != 3:
            raise ValueError(f"Expected grouped input xyz dimension to be 3, got {xyz_dim}.")

        return grouped_x.reshape(
            batch_size * num_locations,
            1,
            time_length,
            streams_per_location * xyz_dim,
        ).contiguous()

    def encode_location_features(self, flattened_x):
        if not hasattr(self.branch_model, "forward_features"):
            raise AttributeError(
                f"{self.branch_model.__class__.__name__} must expose forward_features for locwise wrapping."
            )
        return self.branch_model.forward_features(flattened_x)

    def reshape_location_features(self, flat_features, batch_size):
        return flat_features.reshape(batch_size, self.num_locations, -1).contiguous()

    def fuse_location_features(self, location_features):
        return self.location_fusion(location_features)

    def classify_features(self, fused_x):
        return self.classifier(fused_x)

    def _compute_features(self, x):
        grouped_x = self.group_input_by_location(x)
        flattened_x = self.flatten_location_batch(grouped_x)
        flat_location_features = self.encode_location_features(flattened_x)
        location_features = self.reshape_location_features(flat_location_features, grouped_x.size(0))
        fused_x = self.fuse_location_features(location_features)
        return grouped_x, flattened_x, flat_location_features, location_features, fused_x

    def forward_features(self, x):
        _, _, _, _, fused_x = self._compute_features(x)
        return fused_x

    def forward(self, x, return_intermediates=False):
        grouped_x, flattened_x, flat_location_features, location_features, fused_x = self._compute_features(x)
        logits = self.classify_features(fused_x)

        if return_intermediates:
            return logits, {
                "grouped_input": grouped_x,
                "flattened_input": flattened_x,
                "location_feature_flat": flat_location_features,
                "location_feature": location_features,
                "fused_feature": fused_x,
                "logits": logits,
            }

        return logits
