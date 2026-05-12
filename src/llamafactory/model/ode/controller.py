import os
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist
from typing import Optional, Tuple, Dict

try:
    from torchdiffeq import odeint_adjoint as odeint
except ImportError:
    odeint = None


def rk4_step(func: nn.Module, y: torch.Tensor, phi: torch.Tensor, h: float, gamma: float) -> torch.Tensor:
    """
    Fixed-step 4th order Runge-Kutta method for Neural ODE.

    Solves: ds/dt = -gamma*s + g_theta(s, phi)

    Args:
        func: Neural network computing g_theta(s, phi)
        y: Current state [B, state_dim]
        phi: Context vector (constant) [B, state_dim]
        h: Step size
        gamma: Dissipation coefficient

    Returns:
        y_next: Next state [B, state_dim]
    """
    # k1 = f(t_n, y_n)
    g_in_1 = torch.cat([y, phi], dim=-1)
    g_1 = func(g_in_1)
    k1 = -gamma * y + g_1

    # k2 = f(t_n + h/2, y_n + h*k1/2)
    y2 = y + 0.5 * h * k1
    g_in_2 = torch.cat([y2, phi], dim=-1)
    g_2 = func(g_in_2)
    k2 = -gamma * y2 + g_2

    # k3 = f(t_n + h/2, y_n + h*k2/2)
    y3 = y + 0.5 * h * k2
    g_in_3 = torch.cat([y3, phi], dim=-1)
    g_3 = func(g_in_3)
    k3 = -gamma * y3 + g_3

    # k4 = f(t_n + h, y_n + h*k3)
    y4 = y + h * k3
    g_in_4 = torch.cat([y4, phi], dim=-1)
    g_4 = func(g_in_4)
    k4 = -gamma * y4 + g_4

    # Combine: y_{n+1} = y_n + (h/6)(k1 + 2*k2 + 2*k3 + k4)
    y_next = y + (h / 6.0) * (k1 + 2*k2 + 2*k3 + k4)

    return y_next


class ODEController(nn.Module):
    r"""Meta-Adaptive ODE controller with selectable fixed-step integrators."""

    def __init__(
        self,
        d_model: int,
        state_dim: int = 128,
        hidden_dim: int = 512,
        mlp_depth: int = 2,
        gamma: float = 1.0,
        proj_zero_init: bool = True,
        solver: str = "rk4",  # "euler" | "heun" | "rk4"
        alpha_0: float = 10.0,  # fixed scaling for gating
        num_steps: int = 10,  # Number of steps from t=0 to t=1
        rtol: float = 1e-3,
        atol: float = 1e-4,
        **kwargs,
    ):
        super().__init__()
        # Backward compatibility: ignore deprecated kwargs such as step_size
        if "step_size" in kwargs:
            kwargs.pop("step_size", None)
        self.d_model = d_model
        self.state_dim = state_dim
        self.hidden_dim = hidden_dim
        self.mlp_depth = max(1, mlp_depth)
        self.gamma = gamma
        self.solver = solver.lower()
        self.proj_zero_init = proj_zero_init
        self.num_steps = num_steps
        # All solvers integrate over [0,1] with step size h = 1/num_steps
        self.step_size = 1.0 / num_steps
        self.rtol = rtol
        self.atol = atol
        # Debug flags for adjoint (enable with env ODE_ADJOINT_DEBUG=1)
        self._debug_adjoint = bool(int(os.getenv("ODE_ADJOINT_DEBUG", "0")))
        self._debug_rank = dist.get_rank() if dist.is_initialized() else 0
        self._debug_step = 0

        # Meta projection: U_h h_t
        self.U_h = nn.Linear(d_model, state_dim)

        # Gating parameters
        self.alpha_0 = alpha_0  # Fixed global scaling factor
        # Learnable capacity scaling: C_t = tanh(λ * ||s_t||_2)
        self.lambda_capacity = nn.Parameter(torch.tensor(1.0, dtype=torch.float32))

        # NEW: Gated Projection for injection
        # h_tilde = h + Tanh(W_g [φ; s]) ⊙ W_p s
        # W_p: Memory projection (state_dim -> d_model)
        self.W_p = nn.Linear(state_dim, d_model)
        if proj_zero_init:
            # Zero-init projection to start with no injection
            nn.init.zeros_(self.W_p.weight)
            if self.W_p.bias is not None:
                nn.init.zeros_(self.W_p.bias)

        # W_g: Gating network ([φ; s] -> d_model)
        # Input: φ (state_dim) + s (state_dim) = state_dim * 2
        # Output: d_model (element-wise gate for each dimension)
        self.W_g = nn.Linear(state_dim * 2, d_model)
        if proj_zero_init:
            # Initialize to output zeros (Tanh(0) = 0, so no injection initially)
            nn.init.zeros_(self.W_g.weight)
            if self.W_g.bias is not None:
                nn.init.zeros_(self.W_g.bias)

        # Keep old proj for backward compatibility (will be removed later)
        self.proj = self.W_p  # Alias for compatibility with old checkpoints

        # g_theta MLP with spectral normalization
        # input_dim = state_dim * 3  # [s_{t-1}, U_h h_t, U_m meta] - OLD
        input_dim = state_dim * 2  # [s_{t-1}, U_h h_t] - removed U_m meta
        layers = []
        in_dim = input_dim
        for _ in range(self.mlp_depth - 1):
            lin = nn.Linear(in_dim, hidden_dim)
            # Xavier/Glorot uniform initialization for Tanh activation
            nn.init.xavier_uniform_(lin.weight)
            nn.init.zeros_(lin.bias)
            # Apply spectral normalization
            lin = nn.utils.spectral_norm(lin)
            layers.append(lin)
            layers.append(nn.Tanh())
            in_dim = hidden_dim
        lin_out = nn.Linear(in_dim, state_dim)
        # Xavier/Glorot uniform initialization for output layer
        nn.init.xavier_uniform_(lin_out.weight)
        nn.init.zeros_(lin_out.bias)
        # Apply spectral normalization to output layer
        lin_out = nn.utils.spectral_norm(lin_out)
        layers.append(lin_out)
        layers.append(nn.Tanh())
        self.g_theta = nn.Sequential(*layers)

    def _compute_capacity(self, s_new: torch.Tensor) -> torch.Tensor:
        """
        Deprecated capacity (kept for compatibility with saved checkpoints).
        Always returns ones; no demand/supply gating is used.
        """
        capacity = torch.ones(s_new.size(0), 1, device=s_new.device, dtype=s_new.dtype)
        self._last_capacity = capacity.detach().squeeze(-1)
        self._last_s_norm = s_new.norm(p=2, dim=-1).detach()
        return capacity

    def _rhs(self, t: torch.Tensor, s: torch.Tensor, phi: torch.Tensor) -> torch.Tensor:
        """ODE RHS for adaptive solvers: ds/dt = -gamma*s + g_theta([s, phi])."""
        g_in = torch.cat([s, phi], dim=-1)
        delta = self.g_theta(g_in)
        if getattr(self, "_debug_adjoint", False):
            self._debug_step = getattr(self, "_debug_step", 0) + 1
            rank = self._debug_rank if hasattr(self, "_debug_rank") else (dist.get_rank() if dist.is_initialized() else 0)
            print(f"[rk45_adjoint][rank={rank}] step={self._debug_step} t={t.item():.4f} s_norm={s.norm().item():.4f}")
        return -self.gamma * s + delta

    def _ensure_device_dtype(self, ref: torch.Tensor):
        """Move controller params/buffers to ref device/dtype if needed (handles spectral_norm buffers)."""
        if next(self.parameters()).device != ref.device or next(self.parameters()).dtype != ref.dtype:
            self.to(device=ref.device, dtype=ref.dtype)
        # spectral_norm buffers (weight_u/weight_v) might stick to CPU under ZeRO-3; force move
        for module in self.g_theta.modules():
            if hasattr(module, "weight_u"):
                module.weight_u = module.weight_u.to(device=ref.device, dtype=ref.dtype)
            if hasattr(module, "weight_v"):
                module.weight_v = module.weight_v.to(device=ref.device, dtype=ref.dtype)

    def _step_euler(self, s_prev: torch.Tensor, phi: torch.Tensor) -> torch.Tensor:
        # Integrate over [0,1] with num_steps steps (step size h = 1/num_steps)
        s_new = s_prev
        for _ in range(self.num_steps):
            g_in = torch.cat([s_new, phi], dim=-1)
            if self.training:
                for module in self.g_theta.modules():
                    if hasattr(module, "weight_u"):
                        module.weight_u = module.weight_u.to(device=g_in.device, dtype=g_in.dtype)
                    if hasattr(module, "weight_v"):
                        module.weight_v = module.weight_v.to(device=g_in.device, dtype=g_in.dtype)
            delta = self.g_theta(g_in)
            s_new = (1 - self.step_size * self.gamma) * s_new + self.step_size * delta
        return s_new

    def _step_heun(self, s_prev: torch.Tensor, phi: torch.Tensor) -> torch.Tensor:
        # Integrate over [0,1] with num_steps steps (step size h = 1/num_steps)
        s_new = s_prev
        for _ in range(self.num_steps):
            g_in = torch.cat([s_new, phi], dim=-1)
            k1 = self.g_theta(g_in)
            s_mid = (1 - self.step_size * self.gamma) * s_new + self.step_size * k1
            g_in_mid = torch.cat([s_mid, phi], dim=-1)
            k2 = self.g_theta(g_in_mid)
            s_new = (1 - self.step_size * self.gamma) * s_new + (self.step_size / 2.0) * (k1 + k2)
        return s_new

    def forward(
        self,
        h_seq: torch.Tensor,         # [B, T, d_model]
        logits_seq: Optional[torch.Tensor] = None,  # [B, T, vocab_size] - logits for computing H_t
        inject_mask: Optional[torch.Tensor] = None,  # [B, T] - where to inject perturbation
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Process entire sequence with multiplicative demand-supply gating.

        Args:
            h_seq: [B, T, d_model] - hidden states sequence
            logits_seq: [B, T, vocab_size] - logits for computing entropy (H_t).
                        If None, H_t defaults to 1.0 (maximum uncertainty).
            inject_mask: [B, T] - boolean mask indicating where to inject perturbation.
                        If None, inject everywhere. If provided, True=inject, False=keep h_t unchanged.
                        ODE state s_t is always updated regardless of mask.

        Returns:
            h_tilde_seq: [B, T, d_model] - enhanced hidden states
            s_seq: [B, T, state_dim] - state trajectory
            alpha_seq: [B, T] - gating coefficients (α_t = α_0 * H_t * C_t)
            metrics: Dict containing monitoring metrics:
                - H_t_seq: [B, T] - full-vocab entropy (demand)
                - C_t_seq: [B, T] - tanh(λ * ||s_t||) (supply/capacity)
                - lambda_capacity: scalar - learnable capacity scaling
                - injection_norm_seq: [B, T] - ||α_t * W_proj(s_t)||_2
        """
        batch_size, seq_len, _ = h_seq.shape
        device = h_seq.device
        dtype = h_seq.dtype
        eps = 1e-8

        # Initialize state
        s_prev = torch.zeros(batch_size, self.state_dim, device=device, dtype=dtype)

        # Ensure spectral_norm buffers on correct device/dtype before integration (ZeRO-3 safety)
        self._ensure_device_dtype(h_seq)

        # Storage for outputs and metrics
        h_tilde_list = []
        s_list = []
        alpha_list = []
        H_t_list = []
        C_t_list = []
        injection_norm_list = []

        # Process sequence - loop is inside controller, parameters gathered once
        for t in range(seq_len):
            h_t = h_seq[:, t, :]  # [B, d_model]

            # ========== Compute Demand (H_t): Full-Vocab Entropy ==========
            if logits_seq is not None:
                # Compute H_t from full vocabulary distribution
                with torch.no_grad():
                    logits_t = logits_seq[:, t, :]  # [B, vocab_size]
                    # Compute probabilities over full vocab
                    probs = F.softmax(logits_t, dim=-1)  # [B, vocab_size]
                    # Compute entropy: H = -Σ p*log(p)
                    H_t = -(probs * torch.log(probs + eps)).sum(dim=-1)  # [B]
                    # Note: H_t is NOT normalized here (raw entropy in nats)
            else:
                # Default: use a high entropy value (model is uncertain)
                # Typical max entropy for vocab ~50k is log(50000) ≈ 10.8
                H_t = torch.full((batch_size,), 10.0, device=device, dtype=dtype)  # [B]

            # Compute meta features for ODE update
            phi_h = self.U_h(h_t)  # [B, state_dim]
            # meta features removed - only use hidden state
            phi = phi_h  # [B, state_dim]

            # Update state
            if self.solver == "rk4":
                s_new = s_prev
                for _ in range(self.num_steps):
                    s_new = rk4_step(self.g_theta, s_new, phi, self.step_size, self.gamma)
            elif self.solver == "heun":
                s_new = self._step_heun(s_prev, phi)
            elif self.solver == "rk45_adjoint":
                if odeint is None:
                    raise ImportError("torchdiffeq is required for rk45_adjoint solver. Please install torchdiffeq.")
                t_span = torch.tensor([0.0, 1.0], device=s_prev.device, dtype=s_prev.dtype)

                class _RHS(nn.Module):
                    def __init__(self, controller: "ODEController", phi_const: torch.Tensor):
                        super().__init__()
                        self.controller = controller
                        self.phi_const = phi_const

                    def forward(self, t: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
                        return self.controller._rhs(t, s, self.phi_const)

                func = _RHS(self, phi)
                if self._debug_adjoint:
                    self._debug_step = 0
                    print(f"[rk45_adjoint][rank={self._debug_rank}] start integration seq_step={t}")
                sol = odeint(
                    func,
                    s_prev,
                    t_span,
                    rtol=self.rtol,
                    atol=self.atol,
                    method="dopri5",
                    adjoint_params=tuple(self.parameters()),
                )
                s_new = sol[-1]
                if self._debug_adjoint:
                    print(f"[rk45_adjoint][rank={self._debug_rank}] end integration seq_step={t}")
            elif self.solver == "rk4_adjoint":
                if odeint is None:
                    raise ImportError("torchdiffeq is required for rk4_adjoint solver. Please install torchdiffeq.")
                # Fixed-step RK4 over [0,1] with num_steps subdivisions
                t_span = torch.linspace(0.0, 1.0, self.num_steps + 1, device=s_prev.device, dtype=s_prev.dtype)

                class _RHS(nn.Module):
                    def __init__(self, controller: "ODEController", phi_const: torch.Tensor):
                        super().__init__()
                        self.controller = controller
                        self.phi_const = phi_const

                    def forward(self, t: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
                        return self.controller._rhs(t, s, self.phi_const)

                func = _RHS(self, phi)
                if self._debug_adjoint:
                    self._debug_step = 0
                    print(f"[rk4_adjoint][rank={self._debug_rank}] start integration seq_step={t}")
                sol = odeint(
                    func,
                    s_prev,
                    t_span,
                    method="rk4",
                    adjoint_params=tuple(self.parameters()),
                )
                s_new = sol[-1]
                if self._debug_adjoint:
                    print(f"[rk4_adjoint][rank={self._debug_rank}] end integration seq_step={t}")
            else:
                s_new = self._step_euler(s_prev, phi)

            # ========== Compute Supply (C_t): Capacity ==========
            # C_t = tanh(λ * ||s_t||_2)
            s_norm = s_new.norm(p=2, dim=-1)  # [B]
            C_t = torch.tanh(self.lambda_capacity * s_norm)  # [B]

            # ========== Gating: α_t = α_0 * H_t * C_t ==========
            alpha = self.alpha_0 * H_t * C_t  # [B]

            # ========== NEW Injection: h̃_t = h_t + Tanh(W_g [φ; s]) ⊙ W_p s ==========
            # Memory projection: W_p s
            memory_proj = self.W_p(s_new)  # [B, d_model]

            # Gating direction: Tanh(W_g [φ; s])
            gate_input = torch.cat([phi, s_new], dim=-1)  # [B, state_dim * 2]
            gate = torch.tanh(self.W_g(gate_input))  # [B, d_model]

            # Gated injection: element-wise product
            # NOTE: We still apply alpha scaling for backward compatibility
            # Final formula: h̃_t = h_t + α_t * (Tanh(W_g [φ; s]) ⊙ W_p s)
            injection_base = gate * memory_proj  # [B, d_model]
            injection = alpha.unsqueeze(-1) * injection_base  # [B, d_model]

            # Enhanced hidden state - conditionally inject based on mask
            if inject_mask is not None:
                # Only inject perturbation where mask is True
                mask_t = inject_mask[:, t].unsqueeze(-1)  # [B, 1]
                h_tilde = h_t + mask_t * injection
                # Compute injection norm considering mask
                injection = mask_t * injection  # [B, d_model]
            else:
                # No mask: inject everywhere (default behavior)
                h_tilde = h_t + injection

            # Compute injection norm (||effective injection||_2)
            injection_norm = injection.norm(p=2, dim=-1)  # [B]

            # Store results
            h_tilde_list.append(h_tilde)
            s_list.append(s_new)
            alpha_list.append(alpha)
            H_t_list.append(H_t)
            C_t_list.append(C_t)
            injection_norm_list.append(injection_norm)

            s_prev = s_new

        # Stack all sequences
        h_tilde_seq = torch.stack(h_tilde_list, dim=1)  # [B, T, d_model]
        s_seq = torch.stack(s_list, dim=1)  # [B, T, state_dim]
        alpha_seq = torch.stack(alpha_list, dim=1)  # [B, T]

        # Collect metrics for monitoring
        metrics = {
            "H_t_seq": torch.stack(H_t_list, dim=1),  # [B, T] - full-vocab entropy
            "C_t_seq": torch.stack(C_t_list, dim=1),  # [B, T] - capacity
            "injection_norm_seq": torch.stack(injection_norm_list, dim=1),  # [B, T]
        }

        return h_tilde_seq, s_seq, alpha_seq, metrics

    def set_solver(self, solver: str):
        solver = solver.lower()
        if solver not in ["euler", "heun"]:
            raise ValueError(f"Unsupported solver: {solver}")
        self.solver = solver
