import numpy as np
import math
import torch
from typing import Optional, Union

from utils import dim_reshape, dim_reshape_undo, vn_reshape

"""
This file contains code adapted from the PyTorch3D library:
https://github.com/facebookresearch/pytorch3d

Original PyTorch3D is Copyright (c) Meta Platforms, Inc. and affiliates.
Licensed under the BSD license (see LICENSE file in the repository root for details).

If you use this code or PyTorch3D in your research, please cite:
Ravi et al., "Accelerating 3D Deep Learning with PyTorch3D", arXiv:2007.08501
"""

Device = Union[str, torch.device]

def apply_rotation(batch_x1, trot, num_pos, num_sensor, reshape_axis=4, batch_labels: Optional[torch.Tensor] = None):
    """
    Apply rotation to input batch.

    Args:
        batch_x1: (B, 1, L, D)
        trot: Rotate instance (with mode 'train' or 'test')
        num_pos: Number of body positions
        num_sensor: Number of sensors
        reshape_axis: Axis for reshaping
        batch_labels: (Optional) Tensor of shape (B,) with class labels. Required if trot.mode == 'test'

    Returns:
        Rotated batch: (B, 1, L, D)
    """
    time_length = batch_x1.shape[2]
    batch_size = batch_x1.shape[0]

    if (
        (trot.mode == "train" and trot.train_rot_group == "location")
        or (trot.mode == "test" and trot.test_rot_group == "location")
    ):
        batch_x1_reshaped = vn_reshape(batch_x1, num_pos, num_sensor)
        if trot.mode == "train":
            rotation = trot.get_train_location_rotations(batch_size)
        else:
            rotation = trot.get_location_rotations(batch_size)
        batch_x1_rot = trot.transform_points_by_location(batch_x1_reshaped, rotation=rotation)
        batch_x1_rot_reshaped = batch_x1_rot.reshape(
            batch_size,
            batch_x1.shape[1],
            time_length,
            num_pos * num_sensor * 3,
        ).contiguous()
        return batch_x1_rot_reshaped

    batch_x1_reshaped = dim_reshape(batch_x1, num_pos, num_sensor, reshape_axis)

    # Apply rotation
    if trot.mode == "test":
        if trot.test_rot_group == "class":
            if batch_labels is None:
                raise ValueError("batch_labels must be provided in test mode for class-based rotation.")
            rotation = trot.get_batch_rotations(batch_labels)
        elif trot.test_rot_group == "sample":
            rotation = trot.get_sample_rotations(batch_size)
        else:
            raise ValueError(f"Unsupported test rotation group: {trot.test_rot_group}")
        batch_x1_rot = trot.transform_points(batch_x1_reshaped, rotation=rotation)
    else:
        batch_x1_rot = trot.transform_points(batch_x1_reshaped)
    # Output: (B, V, 3, L)

    # Reshape back to original input shape
    batch_x1_rot_reshaped = dim_reshape_undo(batch_x1_rot, num_pos, num_sensor, time_length, reshape_axis)                     # (B, 1, L, D)

    return batch_x1_rot_reshaped

class Rotate:
    def __init__(self, 
                 n: int, 
                 method: str, 
                 device: Optional[Device], 
                 dtype: Optional[torch.dtype] = None,
                 angle=None,
                 mode="train",
                 num_classes: Optional[int] = None,
                 test_rot_group: str = "class",
                 test_rot_fixed: bool = False,
                 num_pos: Optional[int] = None,
                 train_rot_group: str = "sample"):
        """
        Args:
            n: Number of rotations in a batch to return.
            method: method of rotation, one of ['so3', 'x', 'y', 'z']
            device: Desired device of returned tensor. 
                Default: uses the current device for the default tensor type.
            angle: Euler angle in degrees
                Default: None - creates a size n tensor of random angles in radians [0, 2*pi] 
            mode: 'train' or 'test'
            num_classes: Number of classes (required in test mode)
            train_rot_group: How train rotations are shared. One of ['sample', 'location'].
            test_rot_group: How test rotations are shared. One of ['class', 'sample', 'location'].
            test_rot_fixed: Reuse the same sampled test rotations for every batch.
            num_pos: Number of body locations. Required when test_rot_group == 'location'.
        """
        self.n = n
        self.method = method.lower()
        self.device = device
        self.dtype = dtype
        self.angle = angle
        self.mode = mode
        self.train_rot_group = train_rot_group.lower()
        self.test_rot_group = test_rot_group.lower()
        self.test_rot_fixed = test_rot_fixed
        self.num_pos = num_pos
        self.rotation = None
        self.location_rotations = None
        self.class_rotations = None
        self.fixed_rotation = None
        self.fixed_location_rotations = None

        # Creates random rotations for each separate input window in a batch 
        if self.mode == "train":
            if self.train_rot_group == "sample":
                self.rotation = self._generate_rotations(self.n)
            elif self.train_rot_group == "location":
                if self.num_pos is None:
                    raise ValueError("num_pos must be provided when train_rot_group='location'.")
                self.location_rotations = self._generate_rotations(self.n * self.num_pos).view(
                    self.n,
                    self.num_pos,
                    3,
                    3,
                )
            else:
                raise ValueError(
                    f"Expected train_rot_group to be one of ['sample', 'location']; got {self.train_rot_group}"
                )

        # Creates c number of rotations where c is the number of classes. 
        # Then creates B(=batch size) number of rotation matrices where the instances of the same label have the same rotation matrix.
        elif self.mode == "test":
            if self.test_rot_group == "class":
                if num_classes is None:
                    raise ValueError("In 'test' mode with class rotations, num_classes must be provided.")
                self.class_rotations = self._generate_rotations(num_classes)
            elif self.test_rot_group == "sample":
                if self.test_rot_fixed:
                    self.fixed_rotation = self._generate_rotations(1)
            elif self.test_rot_group == "location":
                if self.num_pos is None:
                    raise ValueError("num_pos must be provided when test_rot_group='location'.")
                if self.test_rot_fixed:
                    self.fixed_location_rotations = self._generate_rotations(self.num_pos).view(1, self.num_pos, 3, 3)
            else:
                raise ValueError(
                    f"Expected test_rot_group to be one of ['class', 'sample', 'location']; got {self.test_rot_group}"
                )

        else:
            raise ValueError("mode must be 'train' or 'test'")

    def _sample_angles(self, count: int) -> torch.Tensor:
        if self.angle is None:
            return torch.rand(count, device=self.device, dtype=self.dtype) * (2.0 * math.pi)
        return torch.full((count,), self.angle / 180.0 * math.pi, device=self.device, dtype=self.dtype)

    def _generate_rotations(self, count: int) -> torch.Tensor:
        if self.method == "so3":
            return self.quaternion_to_matrix(self._random_quaternions(count, dtype=self.dtype))
        if self.method in ["x", "y", "z"]:
            return self._axis_angle_rotation(self._sample_angles(count))
        raise ValueError(f"Expected method to be one of ['so3', 'x', 'y', 'z']; got {self.method}")

    def _random_quaternions(self, count: int, dtype: Optional[torch.dtype] = None) -> torch.Tensor:
        """
        Generate random quaternions representing rotations,
        i.e. versors with nonnegative real part.


        Returns:
            Quaternions as tensor of shape (N, 4).
        """
        if isinstance(self.device, str):
            self.device = torch.device(self.device)
        o = torch.randn((count, 4), dtype=dtype, device=self.device)
        s = (o * o).sum(1)
        o = o / self._copysign(torch.sqrt(s), o[:, 0])[:, None]
        return o
      
    def _axis_angle_rotation(self, angle: torch.Tensor) -> torch.Tensor:
        """
        Return the rotation matrices for one of the rotations about an axis
        of which Euler angles describe, for each value of the angle given.

        Args:
            angle: any shape tensor of Euler angles in radians

        Returns:
            Rotation matrices as tensor of shape (..., 3, 3).
        """
        cos = torch.cos(angle)
        sin = torch.sin(angle)
        one = torch.ones_like(angle)
        zero = torch.zeros_like(angle)

        if self.method == "x":
            R_flat = (one, zero, zero, zero, cos, -sin, zero, sin, cos)
        elif self.method == "y":
            R_flat = (cos, zero, sin, zero, one, zero, -sin, zero, cos)
        elif self.method == "z":
            R_flat = (cos, -sin, zero, sin, cos, zero, zero, zero, one)
        else:
            raise ValueError("letter must be either x, y or z.")

        return torch.stack(R_flat, -1).reshape(angle.shape + (3, 3))
    
    def transform_points(self, points: torch.Tensor, rotation: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Apply rotation to input points.

        Args:
            points: Tensor of shape (B, ..., 3) — 3D points to rotate.
            rotation: Rotation matrices of shape (B, 3, 3). If None, uses self.rotation (train mode).

        Returns:
            Rotated points with same batch structure.
        """
        if rotation is None:
            if not hasattr(self, 'rotation') or self.rotation is None:
                raise ValueError("No rotation provided, and self.rotation is not set.")
            rotation = self.rotation  # for train mode

        if points.ndim == 4:
            assert points.shape[2] == 3, "Expected shape[2] to be 3 (xyz), but got {}".format(points.shape[2])

            rotated_points = torch.einsum('bij, bcjl -> bcil', rotation, points)

        elif points.ndim == 3:
            assert points.shape[2] == 3, "Expected shape[2] to be 3 (xyz), but got {}".format(points.shape[2])

            rotated_points = torch.einsum('bij, bdj -> bdi', rotation, points)

        elif points.ndim == 5:  # (B, 1, V, 3, L)
            assert points.shape[3] == 3, "Expected shape[3] to be 3 (xyz), but got {}".format(points.shape[3])

            rotated_points = torch.einsum('bij, bsvjl -> bsvil', rotation, points)
        
        else:
            raise Exception(f"Expected input to have 3, 4, or 5 dimensions, but got {points.ndim}")

        return rotated_points.contiguous()

    def transform_points_by_location(self, points: torch.Tensor, rotation: torch.Tensor) -> torch.Tensor:
        """
        Apply one rotation per body location, shared across all sensors at that location.

        Args:
            points: Tensor of shape (B, C, L, P, S, 3).
            rotation: Rotation matrices of shape (B, P, 3, 3).

        Returns:
            Rotated points with same shape as input.
        """
        if points.ndim != 6:
            raise ValueError(f"Expected input to have 6 dimensions, but got {points.ndim}")
        if points.shape[-1] != 3:
            raise ValueError(f"Expected last dimension to be 3 (xyz), but got {points.shape[-1]}")
        if rotation.ndim != 4:
            raise ValueError(f"Expected rotation to have 4 dimensions, but got {rotation.ndim}")
        if rotation.shape[0] != points.shape[0]:
            raise ValueError("Batch dimension mismatch between points and rotation.")
        if rotation.shape[1] != points.shape[3]:
            raise ValueError("Location dimension mismatch between points and rotation.")

        rotated_points = torch.einsum('bpij,bclpsj->bclpsi', rotation, points)
        return rotated_points.contiguous()

    def _copysign(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        """
        Return a tensor where each element has the absolute value taken from the,
        corresponding element of a, with sign taken from the corresponding
        element of b. This is like the standard copysign floating-point operation,
        but is not careful about negative 0 and NaN.

        Args:
            a: source tensor.
            b: tensor whose signs will be used, of the same shape as a.

        Returns:
            Tensor of the same shape as a with the signs of b.
        """
        signs_differ = (a < 0) != (b < 0)
        return torch.where(signs_differ, -a, a)

    def quaternion_to_matrix(self, quaternions: torch.Tensor) -> torch.Tensor:
        """
        Convert rotations given as quaternions to rotation matrices.

        Args:
            quaternions: quaternions with real part first,
                as tensor of shape (..., 4).

        Returns:
            Rotation matrices as tensor of shape (..., 3, 3).
        """
        r, i, j, k = torch.unbind(quaternions, -1)
        # pyre-fixme[58]: `/` is not supported for operand types `float` and `Tensor`.
        two_s = 2.0 / (quaternions * quaternions).sum(-1)

        o = torch.stack(
            (
                1 - two_s * (j * j + k * k),
                two_s * (i * j - k * r),
                two_s * (i * k + j * r),
                two_s * (i * j + k * r),
                1 - two_s * (i * i + k * k),
                two_s * (j * k - i * r),
                two_s * (i * k - j * r),
                two_s * (j * k + i * r),
                1 - two_s * (i * i + j * j),
            ),
            -1,
        )
        return o.reshape(quaternions.shape[:-1] + (3, 3))
    
    def get_batch_rotations(self, batch_labels: torch.Tensor) -> torch.Tensor:
        """
        For test mode with class rotations: Return (B, 3, 3) rotation matrices based on batch labels.
        """
        if self.mode != "test":
            raise RuntimeError("get_batch_rotations should only be called in test mode.")
        if self.test_rot_group != "class":
            raise RuntimeError("get_batch_rotations should only be called when test_rot_group='class'.")

        if self.class_rotations is None:
            raise RuntimeError("class_rotations not initialized. Check init setup.")

        return self.class_rotations[batch_labels]

    def get_sample_rotations(self, batch_size: int) -> torch.Tensor:
        """
        For test mode with sample rotations: Return (B, 3, 3) rotation matrices.
        """
        if self.mode != "test":
            raise RuntimeError("get_sample_rotations should only be called in test mode.")
        if self.test_rot_group != "sample":
            raise RuntimeError("get_sample_rotations should only be called when test_rot_group='sample'.")

        if self.test_rot_fixed:
            if self.fixed_rotation is None:
                raise RuntimeError("fixed_rotation not initialized. Check init setup.")
            return self.fixed_rotation.expand(batch_size, -1, -1).contiguous()

        return self._generate_rotations(batch_size)

    def get_train_location_rotations(self, batch_size: int) -> torch.Tensor:
        """
        For train mode with location rotations: Return (B, P, 3, 3) rotation matrices.
        """
        if self.mode != "train":
            raise RuntimeError("get_train_location_rotations should only be called in train mode.")
        if self.train_rot_group != "location":
            raise RuntimeError("get_train_location_rotations should only be called when train_rot_group='location'.")
        if self.num_pos is None:
            raise RuntimeError("num_pos must be set to use location rotations.")
        if self.location_rotations is None:
            raise RuntimeError("location_rotations not initialized. Check init setup.")
        if self.location_rotations.shape[0] != batch_size:
            raise RuntimeError(
                f"Expected {self.location_rotations.shape[0]} training rotations, got batch size {batch_size}."
            )
        return self.location_rotations

    def get_location_rotations(self, batch_size: int) -> torch.Tensor:
        """
        For test mode with location rotations: Return (B, P, 3, 3) rotation matrices.
        """
        if self.mode != "test":
            raise RuntimeError("get_location_rotations should only be called in test mode.")
        if self.test_rot_group != "location":
            raise RuntimeError("get_location_rotations should only be called when test_rot_group='location'.")
        if self.num_pos is None:
            raise RuntimeError("num_pos must be set to use location rotations.")

        if self.test_rot_fixed:
            if self.fixed_location_rotations is None:
                raise RuntimeError("fixed_location_rotations not initialized. Check init setup.")
            return self.fixed_location_rotations.expand(batch_size, -1, -1, -1).contiguous()

        return self._generate_rotations(batch_size * self.num_pos).view(batch_size, self.num_pos, 3, 3)

    # def _broadcast_bmm(self, a, b) -> torch.Tensor:
    #     """
    #     Batch multiply two matrices and broadcast if necessary.

    #     Args:
    #         a: torch tensor of shape (P, K) or (M, P, K)
    #         b: torch tensor of shape (N, K, K)

    #     Returns:
    #         a and b broadcast multiplied. The output batch dimension is max(N, M).

    #     To broadcast transforms across a batch dimension if M != N then
    #     expect that either M = 1 or N = 1. The tensor with batch dimension 1 is
    #     expanded to have shape N or M.
    #     """
    #     if a.dim() == 2:
    #         a = a[None]
    #     if len(a) != len(b):
    #         if not ((len(a) == 1) or (len(b) == 1)):
    #             msg = "Expected batch dim for bmm to be equal or 1; got %r, %r"
    #             raise ValueError(msg % (a.shape, b.shape))
    #         if len(a) == 1:
    #             a = a.expand(len(b), -1, -1)
    #         if len(b) == 1:
    #             b = b.expand(len(a), -1, -1)
    #     return a.bmm(b)
