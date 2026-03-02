"""
Image-domain RECON models (IE-AE backbone + Θ and Γ predictors).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from escnn import gspaces, nn


def get_non_linearity(scalar_fields, vector_fields):
    out_type = scalar_fields + vector_fields
    relu = nn.ReLU(scalar_fields)
    norm_relu = nn.NormNonLinearity(vector_fields)
    nonlinearity = nn.MultipleModule(
        out_type,
        ["relu"] * len(scalar_fields) + ["norm"] * len(vector_fields),
        [(relu, "relu"), (norm_relu, "norm")],
    )
    return nonlinearity


def get_batch_norm(scalar_fields, vector_fields):
    out_type = scalar_fields + vector_fields
    batch_norm = nn.InnerBatchNorm(scalar_fields)
    norm_batch_norm = nn.NormBatchNorm(vector_fields)
    batch_norm = nn.MultipleModule(
        out_type,
        ["bn"] * len(scalar_fields) + ["nbn"] * len(vector_fields),
        [(batch_norm, "bn"), (norm_batch_norm, "nbn")],
    )
    return batch_norm


class CustomDataParallel(torch.nn.DataParallel):
    """DataParallel wrapper that allows direct attribute access to the model."""

    def __getattr__(self, name):
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self.module, name)


class Model(torch.nn.Module):
    """Base torch model class with device handling."""

    def to_device(self):
        if torch.cuda.is_available():
            if torch.cuda.device_count() > 1:
                self.cuda()
                return CustomDataParallel(self)
            return self.cuda()
        return self

    @property
    def device(self):
        return next(self.parameters()).device


class DecoderModule(torch.nn.Module):
    """MNIST decoder (28x28 output)."""

    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.block1 = torch.nn.Sequential(
            torch.nn.Conv2d(input_size, hidden_size, kernel_size=1, padding=0),
            torch.nn.BatchNorm2d(hidden_size),
            torch.nn.Dropout2d(0.2),
            torch.nn.ReLU(),
        )
        self.block2 = torch.nn.Sequential(
            torch.nn.Conv2d(hidden_size, hidden_size, kernel_size=3, padding=1),
            torch.nn.BatchNorm2d(hidden_size),
            torch.nn.Dropout2d(0.2),
            torch.nn.ReLU(),
        )
        self.block3 = torch.nn.Sequential(
            torch.nn.Conv2d(hidden_size, hidden_size, kernel_size=3, padding=1),
            torch.nn.BatchNorm2d(hidden_size),
            torch.nn.Dropout2d(0.2),
            torch.nn.ReLU(),
        )
        self.block4 = torch.nn.Sequential(
            torch.nn.Conv2d(hidden_size, hidden_size, kernel_size=5, padding=2),
            torch.nn.BatchNorm2d(hidden_size),
            torch.nn.Dropout2d(0.2),
            torch.nn.ReLU(),
        )
        self.block5 = torch.nn.Sequential(
            torch.nn.Conv2d(hidden_size, hidden_size, kernel_size=5, padding=2),
            torch.nn.BatchNorm2d(hidden_size),
            torch.nn.Dropout2d(0.2),
            torch.nn.ReLU(),
        )
        self.block6 = torch.nn.Sequential(
            torch.nn.Conv2d(hidden_size, 1, kernel_size=1, padding=0),
        )

    def forward(self, x: torch.Tensor):
        x = x.unsqueeze(-1).unsqueeze(-1)
        x = x.expand(-1, -1, 2, 2)
        x = self.block1(x)
        x = torch.nn.functional.interpolate(x, mode="bilinear", align_corners=True, scale_factor=2, recompute_scale_factor=True)
        x = self.block2(x)
        x = torch.nn.functional.interpolate(x, mode="bilinear", align_corners=True, scale_factor=2, recompute_scale_factor=True)
        x = self.block3(x)
        x = torch.nn.functional.interpolate(x, mode="bilinear", align_corners=True, scale_factor=2, recompute_scale_factor=True)
        x = self.block4(x)
        x = torch.nn.functional.interpolate(x, mode="bilinear", align_corners=True, scale_factor=1.75, recompute_scale_factor=True)
        x = self.block5(x)
        x = self.block6(x)
        x = torch.sigmoid(x)
        return x


class EncoderModule(torch.nn.Module):
    def __init__(self, out_dim, hidden_dim=32, pooling="avg", in_channels=3):
        super().__init__()
        self.out_dim = out_dim
        self.pooling = pooling
        self.in_channels = in_channels
        self.r2_act = gspaces.rot2dOnR2(N=-1, maximum_frequency=8)
        in_type = nn.FieldType(self.r2_act, self.in_channels * [self.r2_act.trivial_repr])
        self.input_type = in_type

        out_scalar_fields = nn.FieldType(self.r2_act, 2 * hidden_dim * [self.r2_act.trivial_repr])
        out_vector_field = nn.FieldType(self.r2_act, hidden_dim * [self.r2_act.irrep(1)])
        out_type = out_scalar_fields + out_vector_field
        batch_norm = get_batch_norm(out_scalar_fields, out_vector_field)
        nonlinearity = get_non_linearity(out_scalar_fields, out_vector_field)

        self.block1 = nn.SequentialModule(
            nn.R2Conv(in_type, out_type, kernel_size=7, padding=1, bias=False),
            batch_norm,
            nonlinearity,
        )

        in_type = out_type
        out_scalar_fields = nn.FieldType(self.r2_act, 2 * hidden_dim * [self.r2_act.trivial_repr])
        out_vector_field = nn.FieldType(self.r2_act, hidden_dim * [self.r2_act.irrep(1)])
        out_type = out_scalar_fields + out_vector_field
        batch_norm = get_batch_norm(out_scalar_fields, out_vector_field)
        nonlinearity = get_non_linearity(out_scalar_fields, out_vector_field)
        self.block2 = nn.SequentialModule(
            nn.R2Conv(in_type, out_type, kernel_size=5, padding=2, bias=False),
            batch_norm,
            nonlinearity,
        )

        in_type = out_type
        out_scalar_fields = nn.FieldType(self.r2_act, 2 * hidden_dim * [self.r2_act.trivial_repr])
        out_vector_field = nn.FieldType(self.r2_act, hidden_dim * [self.r2_act.irrep(1)])
        out_type = out_scalar_fields + out_vector_field
        batch_norm = get_batch_norm(out_scalar_fields, out_vector_field)
        self.block3 = nn.SequentialModule(
            nn.R2Conv(in_type, out_type, kernel_size=5, padding=2, bias=False),
            batch_norm,
            nonlinearity,
        )

        in_type = out_type
        out_scalar_fields = nn.FieldType(self.r2_act, 2 * hidden_dim * [self.r2_act.trivial_repr])
        out_vector_field = nn.FieldType(self.r2_act, hidden_dim * [self.r2_act.irrep(1)])
        out_type = out_scalar_fields + out_vector_field
        batch_norm = get_batch_norm(out_scalar_fields, out_vector_field)
        nonlinearity = get_non_linearity(out_scalar_fields, out_vector_field)
        self.block4 = nn.SequentialModule(
            nn.R2Conv(in_type, out_type, kernel_size=5, padding=2, bias=False),
            batch_norm,
            nonlinearity,
        )

        in_type = out_type
        out_scalar_fields = nn.FieldType(self.r2_act, 2 * hidden_dim * [self.r2_act.trivial_repr])
        out_vector_field = nn.FieldType(self.r2_act, hidden_dim * [self.r2_act.irrep(1)])
        out_type = out_scalar_fields + out_vector_field
        batch_norm = get_batch_norm(out_scalar_fields, out_vector_field)
        nonlinearity = get_non_linearity(out_scalar_fields, out_vector_field)
        self.block5 = nn.SequentialModule(
            nn.R2Conv(in_type, out_type, kernel_size=5, padding=2, bias=False),
            batch_norm,
            nonlinearity,
        )

        in_type = out_type
        out_scalar_fields = nn.FieldType(self.r2_act, 2 * hidden_dim * [self.r2_act.trivial_repr])
        out_vector_field = nn.FieldType(self.r2_act, hidden_dim * [self.r2_act.irrep(1)])
        out_type = out_scalar_fields + out_vector_field
        batch_norm = get_batch_norm(out_scalar_fields, out_vector_field)
        nonlinearity = get_non_linearity(out_scalar_fields, out_vector_field)
        self.block6 = nn.SequentialModule(
            nn.R2Conv(in_type, out_type, kernel_size=3, padding=2, bias=False),
            batch_norm,
            nonlinearity,
        )

        in_type = out_type
        out_scalar_fields = nn.FieldType(self.r2_act, out_dim * [self.r2_act.trivial_repr])
        out_vector_field = nn.FieldType(self.r2_act, 1 * [self.r2_act.irrep(1)])
        out_type = out_scalar_fields + out_vector_field
        self.block_final = nn.SequentialModule(
            nn.R2Conv(in_type, out_type, kernel_size=1, padding=0, bias=False),
        )

    def forward(self, x: torch.Tensor):
        x = nn.GeometricTensor(x, self.input_type)
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)
        x = self.block5(x)
        x = self.block6(x)
        x = self.block_final(x)

        if self.pooling == "max":
            x, _ = x.tensor.max(dim=3)
            x, _ = x.max(dim=2)
            x = x.view(x.size(0), -1)
        if self.pooling == "avg":
            x = x.tensor.mean(dim=(2, 3))
        x_0, x_1 = x[:, : self.out_dim], x[:, self.out_dim :]
        return x_0, x_1


class ThetaFunction(torch.nn.Module):
    def __init__(self, hparams):
        super().__init__()
        self.input_size = hparams.emb_dim_theta
        self.output_dim = getattr(hparams, "theta_out_dim", 1)
        layers = [
            torch.nn.Linear(self.input_size, self.input_size // 2),
            torch.nn.ReLU(),
            torch.nn.Linear(self.input_size // 2, self.input_size // 2),
            torch.nn.ReLU(),
            torch.nn.Linear(self.input_size // 2, self.output_dim),
        ]
        if self.output_dim == 1:
            layers.append(torch.nn.ReLU())
        self.fully_connected = torch.nn.Sequential(*layers)
        self.encoder_block = EncoderModule(out_dim=hparams.emb_dim_theta, hidden_dim=hparams.hidden_dim_theta, in_channels=hparams.in_channels)
        self._initialize_weights()

    def _initialize_weights(self, mode="fan_in"):
        for m in self.modules():
            if isinstance(m, torch.nn.Conv2d):
                torch.nn.init.kaiming_normal_(m.weight, mode=mode, nonlinearity="relu")
                if m.bias is not None:
                    m.bias.data.zero_()
            elif isinstance(m, (torch.nn.BatchNorm2d, torch.nn.BatchNorm1d)):
                m.weight.data.fill_(1)
                m.bias.data.zero_()
            elif isinstance(m, torch.nn.Linear):
                m.weight.data.normal_(0, 0.15)
                m.bias.data.zero_()

    def forward(self, x: torch.Tensor):
        x = x.float()
        emb, _ = self.encoder_block(x)
        out = self.fully_connected(emb.squeeze())
        return out


class GammaPredictor(torch.nn.Module):
    """Predicts the centering angle Gamma (pseudolabeled by circular mean)."""

    def __init__(self, hparams):
        super().__init__()
        self.input_size = hparams.emb_dim_theta
        self.encoder_block = EncoderModule(out_dim=hparams.emb_dim_theta, hidden_dim=hparams.hidden_dim_theta, in_channels=hparams.in_channels)
        self.fully_connected = torch.nn.Sequential(
            torch.nn.Linear(self.input_size, self.input_size // 2),
            torch.nn.ReLU(),
            torch.nn.Linear(self.input_size // 2, self.input_size // 2),
            torch.nn.ReLU(),
            torch.nn.Linear(self.input_size // 2, 1),
        )
        self._initialize_weights()

    def _initialize_weights(self, mode="fan_in"):
        for m in self.modules():
            if isinstance(m, torch.nn.Conv2d):
                torch.nn.init.kaiming_normal_(m.weight, mode=mode, nonlinearity="relu")
                if m.bias is not None:
                    m.bias.data.zero_()
            elif isinstance(m, (torch.nn.BatchNorm2d, torch.nn.BatchNorm1d)):
                m.weight.data.fill_(1)
                m.bias.data.zero_()
            elif isinstance(m, torch.nn.Linear):
                m.weight.data.normal_(0, 0.15)
                if m.bias is not None:
                    m.bias.data.zero_()

    def forward(self, x: torch.Tensor):
        x = x.float()
        emb, _ = self.encoder_block(x)
        out = self.fully_connected(emb.squeeze())
        return out


class SSLSym(Model):
    def __init__(self, hparams):
        super().__init__()
        self.encoder = EncoderModule(out_dim=hparams.emb_dim, hidden_dim=hparams.hidden_dim, in_channels=hparams.in_channels)
        self.decoder = DecoderModule(input_size=hparams.emb_dim, hidden_size=hparams.hidden_dim)
        self.theta_function = ThetaFunction(hparams=hparams)
        self.gamma_predictor = GammaPredictor(hparams=hparams)

    def forward(self, x, do_rot=True):
        emb, v = self.encoder(x)
        rot = self.get_rotation_matrix(v)
        recon = self.decoder(emb)
        if do_rot:
            recon = self.rot_img(recon, rot)
        return recon, rot, emb

    def get_degrees(self, rotations):
        def _index_from_letter(letter: str) -> int:
            if letter == "X":
                return 0
            if letter == "Y":
                return 1
            if letter == "Z":
                return 2
            raise ValueError("letter must be either X, Y or Z.")

        def _angle_from_tan(axis: str, other_axis: str, data, horizontal: bool, tait_bryan: bool) -> torch.Tensor:
            i1, i2 = {"X": (2, 1), "Y": (0, 2), "Z": (1, 0)}[axis]
            if horizontal:
                i2, i1 = i1, i2
            even = (axis + other_axis) in ["XY", "YZ", "ZX"]
            if horizontal == even:
                return torch.atan2(data[..., i1], data[..., i2])
            if tait_bryan:
                return torch.atan2(-data[..., i2], data[..., i1])
            return torch.atan2(data[..., i2], -data[..., i1])

        def matrix_to_euler_angles(matrix: torch.Tensor, convention: str) -> torch.Tensor:
            if len(convention) != 3:
                raise ValueError("Convention must have 3 letters.")
            if convention[1] in (convention[0], convention[2]):
                raise ValueError(f"Invalid convention {convention}.")
            for letter in convention:
                if letter not in ("X", "Y", "Z"):
                    raise ValueError(f"Invalid letter {letter} in convention string.")
            if matrix.size(-1) != 3 or matrix.size(-2) != 3:
                raise ValueError(f"Invalid rotation matrix shape {matrix.shape}.")
            i0 = _index_from_letter(convention[0])
            i2 = _index_from_letter(convention[2])
            tait_bryan = i0 != i2
            if tait_bryan:
                central_angle = torch.asin(matrix[..., i0, i2] * (-1.0 if i0 - i2 in [-1, 2] else 1.0))
            else:
                central_angle = torch.acos(matrix[..., i0, i0])

            o = (
                _angle_from_tan(convention[0], convention[1], matrix[..., i2], False, tait_bryan),
                central_angle,
                _angle_from_tan(convention[2], convention[1], matrix[..., i0, :], True, tait_bryan),
            )
            return torch.stack(o, -1)

        ones = torch.tensor([0, 0, 1]).repeat((rotations.size()[0], 1)).to(self.device)
        ones = torch.reshape(ones, (rotations.shape[0], 1, 3))
        new_rot = torch.cat((rotations, ones), dim=1)
        angles = torch.rad2deg(matrix_to_euler_angles(new_rot, convention="XYZ"))[:, 2]
        return angles

    def get_rotation_matrix(self, v: torch.Tensor, eps: float = 1e-7):
        v_norm = torch.norm(v, dim=-1, keepdim=True)
        v = torch.where(v_norm > eps, v / (v_norm + eps), torch.tensor([1.0, 0.0], device=v.device).expand_as(v))
        rot = torch.stack(
            [
                torch.stack([v[:, 0], v[:, 1]], dim=-1),
                torch.stack([-v[:, 1], v[:, 0]], dim=-1),
                torch.zeros(v.size(0), 2).type_as(v),
            ],
            dim=-1,
        )
        return rot

    def rot_img(self, x, rot, rot_inverse=False):
        rot = rot.clone()
        if rot_inverse:
            rot[:, 0, 1] = -rot[:, 0, 1]
            rot[:, 1, 0] = -rot[:, 1, 0]
        grid = F.affine_grid(rot, x.size(), align_corners=False).type_as(x)
        x = F.grid_sample(x, grid, align_corners=False)
        return x

