"""Official Geo-FNO point-cloud architecture used by Section 4.5.

Source:
    https://github.com/neuraloperator/Geo-FNO
    elasticity/elas_geofno.py
Pinned commit:
    d499bde15104f4ac34db6eaf57d3528a101e4ef6

Copyright (c) 2022 Zongyi Li. MIT license.

The layer topology and non-uniform Fourier transforms below follow the
authors' implementation. The only compatibility changes are device-neutral
buffers, explicit ``is None`` checks, cached wave-number buffers, and a
configurable input channel count for the Poisson source field plus coordinates.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


GEOFNO_OFFICIAL_REPOSITORY = "https://github.com/neuraloperator/Geo-FNO"
GEOFNO_OFFICIAL_COMMIT = "d499bde15104f4ac34db6eaf57d3528a101e4ef6"


class SpectralConv2d(nn.Module):
    """Geo-FNO non-uniform Fourier layer from the official implementation."""

    def __init__(self, in_channels, out_channels, modes1, modes2, s1=32, s2=32):
        super().__init__()
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.modes1 = int(modes1)
        self.modes2 = int(modes2)
        self.s1 = int(s1)
        self.s2 = int(s2)
        scale = 1.0 / (self.in_channels * self.out_channels)
        self.weights1 = nn.Parameter(
            scale
            * torch.rand(
                self.in_channels,
                self.out_channels,
                self.modes1,
                self.modes2,
                dtype=torch.cfloat,
            )
        )
        self.weights2 = nn.Parameter(
            scale
            * torch.rand(
                self.in_channels,
                self.out_channels,
                self.modes1,
                self.modes2,
                dtype=torch.cfloat,
            )
        )
        k1 = torch.cat(
            [torch.arange(0, self.modes1), torch.arange(-self.modes1, 0)]
        )
        k2 = torch.cat(
            [torch.arange(0, self.modes2), torch.arange(-(self.modes2 - 1), 0)]
        )
        self.register_buffer("k_x1", k1[:, None].repeat(1, k2.numel()).float())
        self.register_buffer("k_x2", k2[None, :].repeat(k1.numel(), 1).float())

    @staticmethod
    def compl_mul2d(inputs, weights):
        return torch.einsum("bixy,ioxy->boxy", inputs, weights)

    def forward(self, u, x_in=None, x_out=None, iphi=None, code=None):
        batch_size = u.shape[0]
        if x_in is None:
            u_ft = torch.fft.rfft2(u)
            s1, s2 = u.size(-2), u.size(-1)
        else:
            u_ft = self.fft2d(u, x_in, iphi, code)
            s1, s2 = self.s1, self.s2

        factor1 = self.compl_mul2d(
            u_ft[:, :, : self.modes1, : self.modes2], self.weights1
        )
        factor2 = self.compl_mul2d(
            u_ft[:, :, -self.modes1 :, : self.modes2], self.weights2
        )

        if x_out is None:
            out_ft = torch.zeros(
                batch_size,
                self.out_channels,
                s1,
                s2 // 2 + 1,
                dtype=torch.cfloat,
                device=u.device,
            )
            out_ft[:, :, : self.modes1, : self.modes2] = factor1
            out_ft[:, :, -self.modes1 :, : self.modes2] = factor2
            return torch.fft.irfft2(out_ft, s=(s1, s2))

        out_ft = torch.cat([factor1, factor2], dim=-2)
        return self.ifft2d(out_ft, x_out, iphi, code)

    def _mapped_coordinates(self, x, iphi, code):
        return x if iphi is None else iphi(x, code)

    def fft2d(self, u, x_in, iphi=None, code=None):
        batch_size, n_points = x_in.shape[:2]
        x = self._mapped_coordinates(x_in, iphi, code)
        k1 = self.k_x1.to(device=x.device, dtype=x.dtype)
        k2 = self.k_x2.to(device=x.device, dtype=x.dtype)
        phase = (
            x[..., 0, None, None] * k1[None, None]
            + x[..., 1, None, None] * k2[None, None]
        )
        basis = torch.exp(-2j * math.pi * phase)
        if basis.shape[:2] != (batch_size, n_points):
            raise RuntimeError("Geo-FNO forward basis has an invalid shape.")
        return torch.einsum("bcn,bnxy->bcxy", u.to(torch.cfloat), basis)

    def ifft2d(self, u_ft, x_out, iphi=None, code=None):
        batch_size, n_points = x_out.shape[:2]
        x = self._mapped_coordinates(x_out, iphi, code)
        k1 = self.k_x1.to(device=x.device, dtype=x.dtype)
        k2 = self.k_x2.to(device=x.device, dtype=x.dtype)
        phase = (
            x[..., 0, None, None] * k1[None, None]
            + x[..., 1, None, None] * k2[None, None]
        )
        basis = torch.exp(2j * math.pi * phase)
        if basis.shape[:2] != (batch_size, n_points):
            raise RuntimeError("Geo-FNO inverse basis has an invalid shape.")
        u_ft2 = u_ft[..., 1:].flip(-1, -2).conj()
        u_full = torch.cat([u_ft, u_ft2], dim=-1)
        return torch.einsum("bcxy,bnxy->bcn", u_full, basis).real


class FNO2d(nn.Module):
    """Official four-layer point-cloud Geo-FNO backbone."""

    def __init__(
        self,
        modes1,
        modes2,
        width,
        in_channels,
        out_channels,
        is_mesh=True,
        s1=40,
        s2=40,
    ):
        super().__init__()
        self.modes1 = int(modes1)
        self.modes2 = int(modes2)
        self.width = int(width)
        self.is_mesh = bool(is_mesh)
        self.s1 = int(s1)
        self.s2 = int(s2)

        self.fc0 = nn.Linear(in_channels, self.width)
        self.conv0 = SpectralConv2d(
            self.width, self.width, self.modes1, self.modes2, self.s1, self.s2
        )
        self.conv1 = SpectralConv2d(
            self.width, self.width, self.modes1, self.modes2
        )
        self.conv2 = SpectralConv2d(
            self.width, self.width, self.modes1, self.modes2
        )
        self.conv3 = SpectralConv2d(
            self.width, self.width, self.modes1, self.modes2
        )
        self.conv4 = SpectralConv2d(
            self.width, self.width, self.modes1, self.modes2, self.s1, self.s2
        )
        self.w1 = nn.Conv2d(self.width, self.width, 1)
        self.w2 = nn.Conv2d(self.width, self.width, 1)
        self.w3 = nn.Conv2d(self.width, self.width, 1)
        self.b0 = nn.Conv2d(2, self.width, 1)
        self.b1 = nn.Conv2d(2, self.width, 1)
        self.b2 = nn.Conv2d(2, self.width, 1)
        self.b3 = nn.Conv2d(2, self.width, 1)
        self.b4 = nn.Conv1d(2, self.width, 1)
        self.fc1 = nn.Linear(self.width, 128)
        self.fc2 = nn.Linear(128, out_channels)

    def forward(self, u, code=None, x_in=None, x_out=None, iphi=None):
        if self.is_mesh and x_in is None:
            x_in = u
        if self.is_mesh and x_out is None:
            x_out = u
        if x_in is None or x_out is None:
            raise ValueError("Point-cloud Geo-FNO requires x_in and x_out.")

        grid = self.get_grid(u.shape[0], u.device, u.dtype).permute(0, 3, 1, 2)
        u = self.fc0(u).permute(0, 2, 1)
        uc = F.gelu(self.conv0(u, x_in=x_in, iphi=iphi, code=code) + self.b0(grid))
        uc = F.gelu(self.conv1(uc) + self.w1(uc) + self.b1(grid))
        uc = F.gelu(self.conv2(uc) + self.w2(uc) + self.b2(grid))
        uc = F.gelu(self.conv3(uc) + self.w3(uc) + self.b3(grid))
        u = self.conv4(uc, x_out=x_out, iphi=iphi, code=code)
        u = u + self.b4(x_out.permute(0, 2, 1))
        u = u.permute(0, 2, 1)
        return self.fc2(F.gelu(self.fc1(u)))

    def get_grid(self, batch_size, device, dtype):
        gridx = torch.linspace(0, 1, self.s1, device=device, dtype=dtype)
        gridy = torch.linspace(0, 1, self.s2, device=device, dtype=dtype)
        gx, gy = torch.meshgrid(gridx, gridy, indexing="ij")
        grid = torch.stack([gx, gy], dim=-1)
        return grid.unsqueeze(0).expand(batch_size, -1, -1, -1)


class IPHI(nn.Module):
    """Official learned inverse deformation with device-neutral buffers."""

    def __init__(self, width=32, center=(0.0001, 0.0001)):
        super().__init__()
        self.width = int(width)
        self.fc0 = nn.Linear(4, self.width)
        self.fc_code = nn.Linear(42, self.width)
        self.fc_no_code = nn.Linear(3 * self.width, 4 * self.width)
        self.fc1 = nn.Linear(4 * self.width, 4 * self.width)
        self.fc2 = nn.Linear(4 * self.width, 4 * self.width)
        self.fc3 = nn.Linear(4 * self.width, 4 * self.width)
        self.fc4 = nn.Linear(4 * self.width, 2)
        self.register_buffer(
            "center", torch.tensor(center, dtype=torch.float32).reshape(1, 1, 2)
        )
        frequencies = math.pi * torch.pow(
            2.0, torch.arange(0, self.width // 4, dtype=torch.float32)
        )
        self.register_buffer("B", frequencies.reshape(1, 1, 1, self.width // 4))

    def forward(self, x, code=None):
        center = self.center.to(device=x.device, dtype=x.dtype)
        frequencies = self.B.to(device=x.device, dtype=x.dtype)
        angle = torch.atan2(x[:, :, 1] - center[:, :, 1], x[:, :, 0] - center[:, :, 0])
        radius = torch.linalg.vector_norm(x - center, dim=-1)
        xd = torch.stack([x[:, :, 0], x[:, :, 1], angle, radius], dim=-1)
        b, n, d = xd.shape
        x_sin = torch.sin(frequencies * xd.view(b, n, d, 1)).view(
            b, n, d * self.width // 4
        )
        x_cos = torch.cos(frequencies * xd.view(b, n, d, 1)).view(
            b, n, d * self.width // 4
        )
        lifted = self.fc0(xd)
        lifted = torch.cat([lifted, x_sin, x_cos], dim=-1).reshape(
            b, n, 3 * self.width
        )
        if code is None:
            lifted = self.fc_no_code(lifted)
        else:
            code_features = self.fc_code(code).unsqueeze(1).expand(-1, n, -1)
            lifted = torch.cat([code_features, lifted], dim=-1)
        lifted = torch.tanh(self.fc1(lifted))
        lifted = torch.tanh(self.fc2(lifted))
        lifted = torch.tanh(self.fc3(lifted))
        deformation = self.fc4(lifted)
        return x + x * deformation


def count_params(*models):
    return sum(sum(p.numel() for p in model.parameters()) for model in models)

