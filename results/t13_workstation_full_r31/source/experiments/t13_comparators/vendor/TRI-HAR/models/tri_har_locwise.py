import ast
import copy

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from models.tri_har import TRI_HAR
from models.ev_util import get_graph_feature, get_graph_feature_cross, make_features


def _default_location_groups(num_locations, total_streams):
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


def _normalize_location_groups(location_groups, num_locations, total_streams):
    if location_groups is None:
        return _default_location_groups(num_locations, total_streams)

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
            "location_groups must cover every triaxial stream exactly once before the equivariant encoder."
        )

    streams_per_location = len(vector_groups[0])
    if streams_per_location == 0:
        raise ValueError("Each location group must contain at least one triaxial stream.")
    if any(len(group) != streams_per_location for group in vector_groups):
        raise ValueError(
            "Batched location-wise processing requires each location group to contain the same number of triaxial streams."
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
            raise ValueError(f"Expected per-location invariant features [B, L, d], got {tuple(x.shape)}.")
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
            raise ValueError(f"Expected per-location invariant features [B, L, d], got {tuple(x.shape)}.")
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
            raise ValueError(f"Expected per-location invariant features [B, L, d], got {tuple(x.shape)}.")
        x_mean = x.mean(dim=1)
        x_max = x.max(dim=1).values
        return torch.cat((x_mean, x_max), dim=1).contiguous()


def build_location_fusion(args, num_locations, feature_dim, negative_slope):
    fusion_name = getattr(args, "location_fusion", "concat")
    if fusion_name == "concat":
        return LocationConcatFusion(num_locations, feature_dim)
    if fusion_name == "bottleneck_concat":
        bottleneck_dim = int(getattr(args, "location_bottleneck_dim", 256))
        return LocationBottleneckConcatFusion(num_locations, feature_dim, bottleneck_dim, negative_slope)
    if fusion_name == "mean_max":
        return LocationMeanMaxFusion(num_locations, feature_dim)
    raise ValueError(f"Unsupported location fusion mode: {fusion_name}")


class TRI_HAR_LocWise(nn.Module):
    """
    Batched location-wise TRI-HAR for independent per-location rotations.

    The original TRI-HAR builds a single joint equivariant graph over every triaxial stream
    in the sample, so it matches a shared global-rotation assumption. This variant groups streams
    by physical IMU location first, applies the same equivariant encoder and the same invariant
    projector to each location branch via `[B, L, ...] -> [B * L, ...]`, and only fuses features
    across locations after those invariant branch features have been formed.
    """

    def __init__(self, args, num_class):
        super(TRI_HAR_LocWise, self).__init__()
        self.args = args
        self.num_pos = args.num_pos
        self.num_sensor = args.num_sensor

        total_streams = self.num_pos * self.num_sensor
        self.location_groups = _normalize_location_groups(
            getattr(args, "location_groups", None),
            self.num_pos,
            total_streams,
        )
        self.num_locations = len(self.location_groups)
        self.streams_per_location = len(self.location_groups[0])
        self.total_streams = total_streams
        self.location_batch_chunk = int(getattr(args, "location_batch_chunk", 64))
        self.register_buffer(
            "location_group_index",
            torch.tensor(self.location_groups, dtype=torch.long),
        )

        branch_args = copy.deepcopy(args)
        branch_args.num_pos = 1
        branch_args.num_sensor = self.streams_per_location
        branch_args.shape = 1
        branch_model = TRI_HAR(branch_args, num_class)

        self.k = branch_model.k
        self.rot_configs = branch_model.rot_configs
        self.feat_dim = branch_args.feat_dim
        self.negative_slope = args.negative_slope

        if hasattr(branch_model, "scale_params"):
            self.scale_params = branch_model.scale_params
        else:
            self.make_feature = branch_model.make_feature

        self.conv1 = branch_model.conv1
        self.conv2 = branch_model.conv2
        self.conv3 = branch_model.conv3
        self.conv4 = branch_model.conv4
        self.conv5 = branch_model.conv5
        self.std_feature = branch_model.std_feature

        self.eq_out_channels = self.conv5.map_to_feat.out_features
        self.std_input_channels = self.eq_out_channels * 2
        self.invariant_dim = branch_model.linear1.in_features
        hidden_dim1 = branch_model.linear1.out_features
        hidden_dim2 = branch_model.linear2.out_features

        self.location_fusion = build_location_fusion(
            args,
            self.num_locations,
            self.invariant_dim,
            self.negative_slope,
        )
        self.linear1 = nn.Linear(self.location_fusion.output_dim, hidden_dim1)
        self.bn1 = nn.BatchNorm1d(hidden_dim1)
        self.dp1 = nn.Dropout(p=0.5)
        self.linear2 = nn.Linear(hidden_dim1, hidden_dim2)
        self.bn2 = nn.BatchNorm1d(hidden_dim2)
        self.dp2 = nn.Dropout(p=0.5)
        self.linear3 = nn.Linear(hidden_dim2, num_class)

    def _apply_make_feature(self, x):
        if hasattr(self, "scale_params"):
            return make_features(x, self.rot_configs, self.scale_params, 2)
        return self.make_feature(x)

    def group_input_by_location(self, x):
        if x.ndim == 5:
            grouped_x = x.contiguous()
        elif x.ndim == 4:
            if x.shape[1] != 1:
                raise ValueError(
                    "Raw TRI-HAR inputs must follow the repository convention [B, 1, T, D]. "
                    "For pre-grouped location input, pass [B, L, T, S_loc, 3] instead."
                )

            expected_dim = self.total_streams * 3
            if x.shape[-1] != expected_dim:
                raise ValueError(
                    f"Expected the raw flattened channel dimension to be {expected_dim}, got {x.shape[-1]}."
                )

            # Grouping has to happen before the equivariant encoder. Once the joint DGCNN graph
            # mixes different locations, slicing latent channels later cannot undo that mixing.
            x_triplets = x.reshape(x.size(0), x.size(2), self.total_streams, 3)
            grouped_x = x_triplets[:, :, self.location_group_index, :]
            grouped_x = grouped_x.permute(0, 2, 1, 3, 4).contiguous()
        else:
            raise ValueError(
                "TRI-HAR LocWise expects either raw input [B, 1, T, D] or grouped input [B, L, T, S_loc, 3]."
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

        # Folding location into the batch axis is mathematically identical to one explicit
        # shared-weight branch per location, but it lets us evaluate those branches in parallel.
        return grouped_x.permute(0, 1, 3, 4, 2).reshape(
            batch_size * num_locations,
            streams_per_location,
            xyz_dim,
            time_length,
        ).contiguous()

    def encode_equivariant(self, x):
        x = get_graph_feature_cross(x, k=self.k)
        x = self._apply_make_feature(x)
        x = self.conv1(x)
        x1 = torch.mean(x, -1)

        x = get_graph_feature(x1, k=self.k)
        x = self.conv2(x)
        x2 = torch.mean(x, -1)

        x = get_graph_feature(x2, k=self.k)
        x = self.conv3(x)
        x3 = torch.mean(x, -1)

        x = get_graph_feature(x3, k=self.k)
        x = self.conv4(x)
        x4 = torch.mean(x, -1)
        x = torch.cat((x1, x2, x3, x4), dim=1)

        return self.conv5(x)

    def encode_project_invariant_chunk(self, flattened_x):
        equivariant_x = self.encode_equivariant(flattened_x)
        invariant_x, invariant_tensor = self.project_invariant(equivariant_x)
        return invariant_x, equivariant_x, invariant_tensor

    def encode_project_invariant(
        self,
        flattened_x,
        collect_equivariant=False,
        collect_invariant_tensor=False,
    ):
        chunk_size = max(1, self.location_batch_chunk)

        if chunk_size >= flattened_x.size(0):
            invariant_x, equivariant_x, invariant_tensor = self.encode_project_invariant_chunk(flattened_x)

            outputs = [invariant_x]
            if collect_equivariant:
                outputs.append(equivariant_x)
            if collect_invariant_tensor:
                outputs.append(invariant_tensor)
            return tuple(outputs)

        invariant_chunks = []
        equivariant_chunks = [] if collect_equivariant else None
        invariant_tensor_chunks = [] if collect_invariant_tensor else None

        # Each location branch is independent until invariant features are fused.
        # Chunking the flattened [B * L, ...] branch batch keeps the external
        # training config unchanged while avoiding the large graph-feature peak
        # memory allocation that occurs when all locations are processed at once.
        for start in range(0, flattened_x.size(0), chunk_size):
            end = min(start + chunk_size, flattened_x.size(0))
            chunk_input = flattened_x[start:end]

            if self.training and not collect_equivariant and not collect_invariant_tensor:
                invariant_chunk, _, _ = checkpoint(
                    self.encode_project_invariant_chunk,
                    chunk_input,
                    use_reentrant=False,
                )
                equivariant_chunk = None
                invariant_tensor_chunk = None
            else:
                invariant_chunk, equivariant_chunk, invariant_tensor_chunk = self.encode_project_invariant_chunk(
                    chunk_input
                )
            invariant_chunks.append(invariant_chunk)

            if collect_equivariant:
                equivariant_chunks.append(equivariant_chunk)
            if collect_invariant_tensor:
                invariant_tensor_chunks.append(invariant_tensor_chunk)

        outputs = [torch.cat(invariant_chunks, dim=0)]
        if collect_equivariant:
            outputs.append(torch.cat(equivariant_chunks, dim=0))
        if collect_invariant_tensor:
            outputs.append(torch.cat(invariant_tensor_chunks, dim=0))
        return tuple(outputs)

    def project_invariant(self, eq_x):
        # The invariant stage runs on the flattened location batch, so any temporal mean/context
        # it uses is computed within each location branch only, never across body locations.
        batch_size = eq_x.size(0)
        num_points = eq_x.size(-1)

        x_mean = eq_x.mean(dim=-1, keepdim=True).expand(eq_x.size())
        x = torch.cat((eq_x, x_mean), 1)
        invariant_tensor, _ = self.std_feature(x)
        x = invariant_tensor.view(batch_size, -1, num_points)

        x_max = F.adaptive_max_pool1d(x, 1).view(batch_size, -1)
        x_avg = F.adaptive_avg_pool1d(x, 1).view(batch_size, -1)
        invariant_x = torch.cat((x_max, x_avg), 1)
        return invariant_x, invariant_tensor

    def reshape_location_invariant(self, invariant_x, batch_size):
        return invariant_x.reshape(batch_size, self.num_locations, -1).contiguous()

    def fuse_location_features(self, location_invariant_x):
        return self.location_fusion(location_invariant_x)

    def classify_features(self, fused_x):
        x = F.leaky_relu(self.bn1(self.linear1(fused_x)), negative_slope=self.negative_slope)
        x = self.dp1(x)
        x = F.leaky_relu(self.bn2(self.linear2(x)), negative_slope=self.negative_slope)
        x = self.dp2(x)
        return self.linear3(x)

    def forward_features(self, x):
        grouped_x = self.group_input_by_location(x)
        flattened_x = self.flatten_location_batch(grouped_x)
        invariant_x, equivariant_x, invariant_tensor = self.encode_project_invariant(
            flattened_x,
            collect_equivariant=True,
            collect_invariant_tensor=True,
        )
        location_invariant_x = self.reshape_location_invariant(invariant_x, grouped_x.size(0))
        fused_x = self.fuse_location_features(location_invariant_x)

        return {
            "grouped_input": grouped_x,
            "flattened_input": flattened_x,
            "equivariant_latent": equivariant_x,
            "invariant_tensor": invariant_tensor,
            "invariant_output": invariant_x,
            "location_invariant": location_invariant_x,
            "fused_feature": fused_x,
        }

    def forward(self, x, return_intermediates=False):
        grouped_x = self.group_input_by_location(x)
        flattened_x = self.flatten_location_batch(grouped_x)

        if return_intermediates:
            features = self.forward_features(grouped_x)
            logits = self.classify_features(features["fused_feature"])

            features["logits"] = logits
            return logits, features

        invariant_x, = self.encode_project_invariant(flattened_x)
        location_invariant_x = self.reshape_location_invariant(invariant_x, grouped_x.size(0))
        fused_x = self.fuse_location_features(location_invariant_x)
        logits = self.classify_features(fused_x)

        return logits
