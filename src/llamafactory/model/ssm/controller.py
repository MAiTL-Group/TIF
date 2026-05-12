# Copyright 2025 the LlamaFactory team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
SSM (State Space Model) Dynamic Head for CoT.

Core equations:
    z_{t+1} = A z_t + B h_t
    h_tilde_t = h_t + lambda_t G z_t
    logits_t = U h_tilde_t

Where:
    - A: [m, m] with spectral radius < 1 (stability)
    - B: [m, d] low-rank input projection
    - G: [d, m] low-rank output projection
    - lambda_t: gating scalar in (0, 1)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple


def spectral_radius_power_iteration(A: torch.Tensor, num_iters: int = 10) -> torch.Tensor:
    """
    Estimate spectral radius of A using power iteration.

    Args:
        A: [m, m] matrix
        num_iters: number of power iteration steps

    Returns:
        rho: estimated spectral radius (largest eigenvalue magnitude)
    """
    m = A.size(0)
    # Random initialization
    v = torch.randn(m, 1, device=A.device, dtype=A.dtype)
    v = v / (v.norm() + 1e-10)

    for _ in range(num_iters):
        v = A @ v
        v = v / (v.norm() + 1e-10)

    # Rayleigh quotient
    rho = (v.t() @ A @ v) / (v.t() @ v + 1e-10)
    return rho.abs()


class SSMController(nn.Module):
    """
    SSM (State Space Model) Dynamic Head.

    Architecture:
        z_{t+1} = A z_t + B h_t
        h_tilde_t = h_t + lambda_t G z_t
        logits_t = U h_tilde_t
    """

    def __init__(
        self,
        d_model: int,           # dimension of h_t (base model hidden state)
        m: int = 128,          # dimension of z_t (SSM state)
        low_rank: int = 16,    # rank for B, G (DPLR)
        use_gate: bool = True,
        init_radius: float = 0.99,
        parametrization: str = "tanh",  # "tanh" | "spectral_norm" | "raw"
        max_norm: float = 10.0,  # maximum norm for state clipping
    ):
        super().__init__()
        self.d_model = d_model
        self.m = m
        self.low_rank = low_rank
        self.use_gate = use_gate
        self.parametrization = parametrization
        self.max_norm = max_norm

        # ===== A matrix: [m, m] with stability constraint =====
        if parametrization == "tanh":
            # A = tanh(A_raw) ensures ||A|| <= 1
            self.A_raw = nn.Parameter(torch.randn(m, m) * 0.1)
        elif parametrization == "spectral_norm":
            # Use spectral normalization (will be wrapped in forward)
            self.A_raw = nn.Parameter(torch.randn(m, m) * 0.1)
        else:  # "raw"
            # Direct parametrization (need explicit radius constraint in loss)
            self.A_raw = nn.Parameter(torch.randn(m, m) * 0.1)

        # Initialize A close to identity with desired radius
        with torch.no_grad():
            identity = torch.eye(m)
            self.A_raw.data = identity * init_radius + torch.randn(m, m) * 0.01
            if parametrization == "tanh":
                # Inverse tanh to get desired radius after tanh
                self.A_raw.data = torch.atanh(self.A_raw.data.clamp(-0.99, 0.99))

        # ===== B matrix: [m, d] low-rank projection =====
        # B = B_low_rank = U_B @ V_B.T, where U_B: [m, r], V_B: [d, r]
        b_scale = (1.0 / d_model) ** 0.5
        self.B_U = nn.Parameter(torch.randn(m, low_rank) * b_scale)
        self.B_V = nn.Parameter(torch.randn(d_model, low_rank) * b_scale)

        # ===== G matrix: [d, m] low-rank projection =====
        # G = G_low_rank = U_G @ V_G.T, where U_G: [d, r], V_G: [m, r]
        g_scale = (1.0 / m) ** 0.5
        
        # 1. G_V 保持随机初始化 (打破对称性，保证梯度能回传)
        self.G_V = nn.Parameter(torch.randn(m, low_rank) * g_scale)
        
        # 2. G_U 初始化为全 0 (关键修改！)
        # 这样 G = G_U @ G_V.T 初始时刻严格等于 0
        self.G_U = nn.Parameter(torch.zeros(d_model, low_rank))

        # ===== Gate parameters: lambda_t = sigmoid(w^T h_t + u^T z_t + c) =====
        if use_gate:
            self.gate_w = nn.Parameter(torch.randn(d_model) * 0.01)
            self.gate_u = nn.Parameter(torch.randn(m) * 0.01)
            self.gate_c = nn.Parameter(torch.zeros(1))

        # ===== Learnable initial state =====
        self.z0 = nn.Parameter(torch.zeros(1, 1, m))

    def get_A(self) -> torch.Tensor:
        """Get the A matrix with stability constraint applied."""
        if self.parametrization == "tanh":
            return torch.tanh(self.A_raw)
        elif self.parametrization == "spectral_norm":
            # Spectral normalization
            u, s, v = torch.svd(self.A_raw)
            s_normalized = s / (s[0] + 1e-8) * 0.99
            return u @ torch.diag(s_normalized) @ v.t()
        else:  # "raw"
            return self.A_raw

    def get_B(self) -> torch.Tensor:
        """Get the B matrix via low-rank factorization."""
        return self.B_U @ self.B_V.t()  # [m, d]

    def get_G(self) -> torch.Tensor:
        """Get the G matrix via low-rank factorization."""
        return self.G_U @ self.G_V.t()  # [d, m]

    def compute_gate(self, h_t: torch.Tensor, z_t: torch.Tensor) -> torch.Tensor:
        """
        Compute gate lambda_t = sigmoid(w^T h_t + u^T z_t + c).

        Args:
            h_t: [*, d] base model hidden state
            z_t: [*, m] SSM state

        Returns:
            lambda_t: [*, 1] gate value in (0, 1)
        """
        if not self.use_gate:
            return torch.ones(*h_t.shape[:-1], 1, device=h_t.device, dtype=h_t.dtype)

        # w^T h_t: [*]
        score_h = (h_t * self.gate_w).sum(dim=-1)
        # u^T z_t: [*]
        score_z = (z_t * self.gate_u).sum(dim=-1)
        # lambda_t = sigmoid(score_h + score_z + c)
        gate = torch.sigmoid(score_h + score_z + self.gate_c)
        return gate.unsqueeze(-1)  # [*, 1]

    def init_state(self, batch_size: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        """Initialize SSM state for a batch."""
        z0 = self.z0.expand(batch_size, 1, self.m).to(device=device, dtype=dtype)
        return z0  # [B, 1, m]

    def forward(
        self,
        h_seq: torch.Tensor,
        readout_weight: torch.Tensor = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass: compute SSM states for entire sequence.

        Args:
            h_seq: [B, T, d] - base model hidden states
            readout_weight: [vocab, d] - frozen readout weight (optional)

        Returns:
            h_tilde_seq: [B, T, d] - enhanced hidden states
            z_seq: [B, T, m] - SSM states
        """
        batch_size = h_seq.size(0)
        T = h_seq.size(1)
        device = h_seq.device
        dtype = h_seq.dtype

        # Get matrices
        A = self.get_A()  # [m, m]
        B_mat = self.get_B()  # [m, d]
        G = self.get_G()  # [d, m]

        # Initialize state: z0 is [1, 1, m], we need [batch_size, m]
        z_t = self.z0.expand(batch_size, 1, self.m).squeeze(1).to(device=device, dtype=dtype)

        z_list = []
        h_tilde_list = []

        for t in range(T):
            h_t = h_seq[:, t, :]  # [batch_size, d]

            # Compute gate: lambda_t = sigmoid(w^T h_t + u^T z_t + c)
            lambda_t = self.compute_gate(h_t, z_t)  # [batch_size, 1]

            # Enhanced hidden state: h_tilde_t = h_t + lambda_t G z_t
            h_tilde_t = h_t + lambda_t * (z_t @ G.t())  # [batch_size, d]
            h_tilde_list.append(h_tilde_t)
            z_list.append(z_t)

            # Update state: z_{t+1} = A z_t + B_mat h_t
            z_t_new = (z_t @ A.t()) + (h_t @ B_mat.t())  # [batch_size, m]

            # Clip state norm to prevent explosion
            z_norm = z_t_new.norm(dim=-1, keepdim=True)
            z_t = torch.where(z_norm > self.max_norm, z_t_new * (self.max_norm / (z_norm + 1e-8)), z_t_new)

        h_tilde_seq = torch.stack(h_tilde_list, dim=1)  # [B, T, d]
        z_seq = torch.stack(z_list, dim=1)  # [B, T, m]

        return h_tilde_seq, z_seq

    def forward_with_state(
        self,
        h_t: torch.Tensor,
        z_t: torch.Tensor,
        readout_weight: torch.Tensor = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Single-step forward (for inference).

        Args:
            h_t: [B, d] current base hidden state
            z_t: [B, m] current SSM state
            readout_weight: [vocab, d] (optional)

        Returns:
            h_tilde_t: [B, d] enhanced hidden state
            z_next: [B, m] next SSM state
        """
        A = self.get_A()
        B = self.get_B()
        G = self.get_G()

        # Compute gate
        lambda_t = self.compute_gate(h_t, z_t)  # [B, 1]

        # Enhanced hidden state
        h_tilde_t = h_t + lambda_t * (z_t @ G.t())  # [B, d]

        # Update state
        z_next = (z_t @ A.t()) + (h_t @ B.t())  # [B, m]

        return h_tilde_t, z_next
