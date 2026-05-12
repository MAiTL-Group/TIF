import os
from typing import Dict, Optional, Tuple

import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import math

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


try:
    from torchdiffeq import odeint_adjoint as odeint
except ImportError:
    odeint = None


class ODEController(nn.Module):
    def __init__(
        self,
        d_model: int,
        state_dim: int = 128,
        hidden_dim: int = 512,
        mlp_depth: int = 2,
        gamma: float = 1.0,
        gate_bias: float = -5.0,  # deprecated, kept for compatibility
        solver: str = "rk4",
        num_steps: int = 10,  # Number of steps from t=0 to t=1
        alpha_0: float = 1000.0,
        alpha_mode: str = "normal",
        device: str = "cuda",
        dtype: torch.dtype = torch.float32,
        **kwargs,
    ):
        super().__init__()
        if "step_size" in kwargs:
            kwargs.pop("step_size", None)
        self.d_model = d_model
        self.state_dim = state_dim
        self.hidden_dim = hidden_dim
        self.mlp_depth = max(1, mlp_depth)
        self.gamma = gamma
        self.solver = solver.lower()
        self.num_steps = num_steps
        self.step_size = 1.0 / num_steps  # h for integration over [0,1]

        # Gating parameters
        self.alpha_0 = alpha_0  # Fixed global scaling factor
        self.alpha_mode = alpha_mode.lower()
        if self.alpha_mode not in {"normal", "zero", "no_entropy"}:
            raise ValueError(f"Unsupported alpha_mode: {alpha_mode}")
        # Learnable capacity scaling: C_t = tanh(λ * ||s_t||_2)
        self.lambda_capacity = nn.Parameter(torch.tensor(1.0, dtype=dtype, device=device))

        # NEW: Gated Projection for injection
        # h_tilde = h + α_t * (Tanh(W_g [φ; s]) ⊙ W_p s)
        # W_p: Memory projection (state_dim -> d_model)
        self.W_p = nn.Linear(state_dim, d_model, device=device, dtype=dtype)

        # W_g: Gating network ([φ; s] -> d_model)
        # Input: φ (state_dim) + s (state_dim) = state_dim * 2
        # Output: d_model (element-wise gate for each dimension)
        self.W_g = nn.Linear(state_dim * 2, d_model, device=device, dtype=dtype)

        # Keep old proj for backward compatibility
        self.proj = self.W_p  # Alias for compatibility with old checkpoints

        self.U_h = nn.Linear(d_model, state_dim, device=device, dtype=dtype)
        # Note: U_m removed - no longer using meta features

        # input_dim = state_dim * 3  # [s_{t-1}, U_h h_t, U_m meta] - OLD
        input_dim = state_dim * 2  # [s_{t-1}, U_h h_t] - removed U_m meta
        layers = []
        in_dim = input_dim
        for _ in range(self.mlp_depth - 1):
            lin = nn.Linear(in_dim, hidden_dim, device=device, dtype=dtype)
            # Xavier/Glorot uniform initialization for Tanh activation
            nn.init.xavier_uniform_(lin.weight)
            nn.init.zeros_(lin.bias)
            layers.append(nn.utils.spectral_norm(lin))
            layers.append(nn.Tanh())
            in_dim = hidden_dim
        lin_out = nn.Linear(in_dim, state_dim, device=device, dtype=dtype)
        # Xavier/Glorot uniform initialization for output layer
        nn.init.xavier_uniform_(lin_out.weight)
        nn.init.zeros_(lin_out.bias)
        layers.append(nn.utils.spectral_norm(lin_out))
        layers.append(nn.Tanh())
        self.g_theta = nn.Sequential(*layers)

        # Debug flag for adjoint solver
        self._debug_adjoint = bool(int(os.getenv("ODE_ADJOINT_DEBUG", "0")))
        self._debug_step = 0

    def load_checkpoint(self, path: str):
        state_dict = torch.load(path, map_location="cpu", weights_only=True)

        # Backward compatibility: handle old checkpoints that only have 'proj'
        # Copy 'proj' to 'W_p' if W_p is missing
        if "proj.weight" in state_dict and "W_p.weight" not in state_dict:
            print("[ODE] Loading old checkpoint format: copying proj -> W_p")
            state_dict["W_p.weight"] = state_dict["proj.weight"]
            if "proj.bias" in state_dict:
                state_dict["W_p.bias"] = state_dict["proj.bias"]
            # W_g will be randomly initialized (zero-init was already done in __init__)

        self.load_state_dict(state_dict, strict=False)

    def _rhs(self, t: torch.Tensor, s: torch.Tensor, phi: torch.Tensor) -> torch.Tensor:
        """ODE RHS for adaptive solvers: ds/dt = -gamma*s + g_theta([s, phi])."""
        g_in = torch.cat([s, phi], dim=-1)
        delta = self.g_theta(g_in)
        if self._debug_adjoint:
            self._debug_step += 1
            print(f"[vllm rk_adjoint] step={self._debug_step} t={t.item():.4f} s_norm={s.norm().item():.4f}")
        return -self.gamma * s + delta

    def _integrate_ode(self, s_init: torch.Tensor, phi: torch.Tensor) -> torch.Tensor:
        """
        Integrate ODE from t=0 to t=1 using fixed-step RK4.

        Args:
            s_init: Initial state [B, state_dim]
            phi: Context vector (constant during integration) [B, state_dim]

        Returns:
            s_final: Final state after integration [B, state_dim]
        """
        s_current = s_init
        for _ in range(self.num_steps):
            s_current = rk4_step(self.g_theta, s_current, phi, self.step_size, self.gamma)
        return s_current

    def _step_euler(self, s_prev: torch.Tensor, phi: torch.Tensor) -> torch.Tensor:
        s_new = s_prev
        for _ in range(self.num_steps):
            g_in = torch.cat([s_new, phi], dim=-1)
            delta = self.g_theta(g_in)
            s_new = (1 - self.step_size * self.gamma) * s_new + self.step_size * delta
        return s_new

    def _step_heun(self, s_prev: torch.Tensor, phi: torch.Tensor) -> torch.Tensor:
        s_new = s_prev
        for _ in range(self.num_steps):
            g_in = torch.cat([s_new, phi], dim=-1)
            k1 = self.g_theta(g_in)
            s_mid = (1 - self.step_size * self.gamma) * s_new + self.step_size * k1
            g_in_mid = torch.cat([s_mid, phi], dim=-1)
            k2 = self.g_theta(g_in_mid)
            s_new = (1 - self.step_size * self.gamma) * s_new + (self.step_size / 2.0) * (k1 + k2)
        return s_new

    def forward(self, h_t: torch.Tensor, s_prev: torch.Tensor, logits_t: Optional[torch.Tensor] = None, return_debug: bool = False):
        """
        Single-step forward for inference with simplified multiplicative gating.

        Args:
            h_t: Hidden state [B, d_model]
            s_prev: Previous state [B, state_dim]
            logits_t: Logits [B, vocab_size] for computing H_t (demand signal).
                     If None, H_t defaults to 10.0 (high uncertainty).
            return_debug: If True, return debug info

        Returns:
            s_new: New state [B, state_dim]
            h_tilde: Enhanced hidden state [B, d_model]
            alpha: Gate value [B] (alpha_0 * H_t * C_t)
            (optional) H_t, C_t, injection_norm if return_debug=True
        """
        batch_size = h_t.size(0)
        device = h_t.device
        dtype = h_t.dtype
        eps = 1e-8

        # ========== Compute Demand (H_t): Full-Vocab Entropy ==========
        if logits_t is not None:
            # Compute H_t from full vocabulary distribution
            with torch.no_grad():
                # Compute probabilities over full vocab
                probs = F.softmax(logits_t, dim=-1)  # [B, vocab_size]
                # Compute entropy: H = -Σ p*log(p)
                H_t = -(probs * torch.log(probs + eps)).sum(dim=-1)  # [B]
                # Note: H_t is NOT normalized here (raw entropy in nats)
        else:
            # Default: use a high entropy value (model is uncertain)
            # Typical max entropy for vocab ~50k is log(50000) ≈ 10.8
            H_t = torch.full((batch_size,), 10.0, device=device, dtype=dtype)  # [B]

        phi_h = self.U_h(h_t)
        phi = phi_h  # Only use hidden state features

        # Integrate ODE
        if self.solver == "rk4":
            s_new = self._integrate_ode(s_prev, phi)
        elif self.solver == "heun":
            s_new = self._step_heun(s_prev, phi)
        elif self.solver == "rk45_adjoint":
            # Adaptive-step Dormand-Prince (dopri5) with adjoint method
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
                print("[vllm rk45_adjoint] start")
            sol = odeint(
                func,
                s_prev,
                t_span,
                rtol=getattr(self, 'rtol', 1e-3),
                atol=getattr(self, 'atol', 1e-4),
                method="dopri5",
                adjoint_params=tuple(self.parameters()),
            )
            s_new = sol[-1]
            if self._debug_adjoint:
                print("[vllm rk45_adjoint] end")
        elif self.solver == "rk4_adjoint":
            if odeint is None:
                raise ImportError("torchdiffeq is required for rk4_adjoint solver. Please install torchdiffeq.")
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
                print("[vllm rk4_adjoint] start")
            sol = odeint(
                func,
                s_prev,
                t_span,
                method="rk4",
                adjoint_params=tuple(self.parameters()),
            )
            s_new = sol[-1]
            if self._debug_adjoint:
                print("[vllm rk4_adjoint] end")
        else:
            s_new = self._step_euler(s_prev, phi)

        # ========== Compute Supply (C_t): Capacity ==========
        # C_t = tanh(λ * ||s_t||_2)
        s_norm = s_new.norm(p=2, dim=-1)  # [B]
        C_t = torch.tanh(self.lambda_capacity * s_norm)  # [B]

        # ========== Gating ==========
        if self.alpha_mode == "normal":
            alpha = self.alpha_0 * H_t * C_t  # [B]
        elif self.alpha_mode == "zero":
            alpha = torch.zeros_like(H_t)
        else:  # no_entropy
            alpha = self.alpha_0 * C_t  # [B]

        # ========== NEW Injection: h̃_t = h_t + α_t * (Tanh(W_g [φ; s]) ⊙ W_p s) ==========
        # Memory projection: W_p s
        memory_proj = self.W_p(s_new)  # [B, d_model]

        # Gating direction: Tanh(W_g [φ; s])
        gate_input = torch.cat([phi, s_new], dim=-1)  # [B, state_dim * 2]
        gate = torch.tanh(self.W_g(gate_input))  # [B, d_model]

        # Gated injection: element-wise product with alpha scaling
        injection_base = gate * memory_proj  # [B, d_model]
        injection = alpha.unsqueeze(-1) * injection_base  # [B, d_model]
        h_tilde = h_t + injection  # [B, d_model]

        # Compute injection norm (||α_t * W_proj(s_t)||_2)
        injection_norm = injection.norm(p=2, dim=-1)  # [B]

        if return_debug:
            return s_new, h_tilde, alpha, H_t, C_t, injection_norm
        else:
            return s_new, h_tilde, alpha


class vLLMODEPatcher:
    def __init__(
        self,
        llm,
        ode_controller: ODEController,
        prompt_mode: str = "full",
        debug_enabled: bool = False,
        debug_save_path: Optional[str] = None,
        debug_max_sequences: int = 5,
        debug_precision: str = "float16",
    ):
        self.llm = llm
        self.ode_controller = ode_controller
        self.prompt_mode = prompt_mode.lower()
        if self.prompt_mode not in ["full", "none", "last"]:
            raise ValueError(f"Invalid prompt_mode: {prompt_mode}. Choose from ['full', 'none', 'last'].")
        self.ode_states: Dict[int, torch.Tensor] = {}
        self.debug_enabled = debug_enabled
        self.debug_save_path = debug_save_path
        self.debug_max_sequences = debug_max_sequences
        self.debug_precision = debug_precision
        self.debug_seq_map: Dict[int, int] = {}
        self.debug_records: Dict[int, Dict[str, list]] = {}

        self.model = llm.llm_engine.model_executor.driver_worker.model_runner.model
        self.is_gpt2 = False
        self.final_norm = self._detect_final_norm(self.model)
        self.readout = self._detect_readout(self.model)

        self._original_compute_logits = None
        self._patch_model()

    def _detect_final_norm(self, model):
        # NOTE: For GPT-2, vLLM's model forward already applies ln_f before returning hidden_states
        # So we should NOT apply it again. For Llama and other models, hidden_states are NOT normalized.
        is_gpt2 = (
            hasattr(model, "transformer")
            and hasattr(model.transformer, "ln_f")
            and hasattr(model.transformer, "wte")  # GPT-2 specific: word token embeddings
        )
        self.is_gpt2 = is_gpt2

        if is_gpt2:
            # GPT-2 models: skip final norm (already applied in vLLM's forward)
            print("[ODE DEBUG] Detected GPT-2 model, skipping final norm")
            return None
        elif hasattr(model, "model") and hasattr(model.model, "norm"):
            # Llama models
            print("[ODE DEBUG] Detected Llama model, using model.norm")
            return model.model.norm
        elif hasattr(model, "model") and hasattr(model.model, "final_layernorm"):
            # Other models with final_layernorm
            print("[ODE DEBUG] Detected model with final_layernorm")
            return model.model.final_layernorm
        else:
            # No final norm found
            print("[ODE DEBUG] No final norm found")
            return None

    def _detect_readout(self, model):
        if hasattr(model, "lm_head"):
            return model.lm_head.weight
        if hasattr(model, "output"):
            return model.output.weight
        if hasattr(model, "model") and hasattr(model.model, "lm_head"):
            return model.model.lm_head.weight
        raise ValueError("Cannot find lm_head for ODE patch.")

    def _init_state(self, device: torch.device) -> torch.Tensor:
        return torch.zeros(self.ode_controller.state_dim, device=device, dtype=self.readout.dtype)

    def _patch_model(self):
        model = self.model
        if not hasattr(model, "compute_logits"):
            raise ValueError("Model doesn't have compute_logits, cannot patch")
        self._original_compute_logits = model.compute_logits
        patcher = self

        def patched_compute_logits(hidden_states, sampling_metadata):
            return patcher._compute_logits(hidden_states, sampling_metadata)

        model.compute_logits = patched_compute_logits

        # CHANGED: Work in NORMALIZED space (after final_norm)
        # This is simpler, more stable, and compatible with training code
        print("vLLM ODE patch: Working in NORMALIZED space (after final_norm)")
        print("Successfully patched vLLM model for ODE inference")

    def _get_debug_idx(self, seq_id: int) -> Optional[int]:
        if not self.debug_enabled:
            return None
        if seq_id in self.debug_seq_map:
            return self.debug_seq_map[seq_id]
        if len(self.debug_seq_map) >= self.debug_max_sequences:
            return None
        idx = len(self.debug_seq_map)
        self.debug_seq_map[seq_id] = idx
        self.debug_records[idx] = {
            "seq_id": seq_id,
            "alpha": [],
            "s_prev": [],
            "h_t": [],
            "h_tilde": [],
            "entropy": [],
            "H_t": [],
            "C_t": [],
            "injection_norm": [],
            "injection": [],
            "injection_base": [],
            "probs": [],  # Softmax probabilities [vocab_size]
            "generated_text": None,  # Will be set after generation completes
            "token_ids": None,
            "tokens": None,
        }
        return idx

    def _flatten_to_cpu(self, tensor: torch.Tensor) -> torch.Tensor:
        if tensor is None:
            return None
        target_dtype = torch.float16 if self.debug_precision == "float16" else tensor.dtype
        return tensor.detach().to(device="cpu", dtype=target_dtype).reshape(-1)

    def _record_step(
        self,
        debug_idx: Optional[int],
        s_prev: torch.Tensor,
        h_t: torch.Tensor,
        h_tilde: torch.Tensor,
        alpha: torch.Tensor,
        entropy: torch.Tensor,
        H_t: torch.Tensor,
        C_t: torch.Tensor,
        injection_norm: torch.Tensor,
        probs: Optional[torch.Tensor] = None,
        top50_entropy: Optional[torch.Tensor] = None,
        injection: Optional[torch.Tensor] = None,
        injection_base: Optional[torch.Tensor] = None,
    ):
        if debug_idx is None:
            return
        record = self.debug_records.get(debug_idx)
        if record is None:
            return
        record["s_prev"].append(self._flatten_to_cpu(s_prev))
        record["h_t"].append(self._flatten_to_cpu(h_t))
        record["h_tilde"].append(self._flatten_to_cpu(h_tilde))
        record["alpha"].append(self._flatten_to_cpu(alpha))
        record["entropy"].append(self._flatten_to_cpu(entropy))
        if top50_entropy is not None:
            record.setdefault("top50_entropy", [])
            record["top50_entropy"].append(self._flatten_to_cpu(top50_entropy))
        record["H_t"].append(self._flatten_to_cpu(H_t))
        record["C_t"].append(self._flatten_to_cpu(C_t))
        record["injection_norm"].append(self._flatten_to_cpu(injection_norm))
        if injection is not None:
            record["injection"].append(self._flatten_to_cpu(injection))
        if injection_base is not None:
            record.setdefault("injection_base", [])
            record["injection_base"].append(self._flatten_to_cpu(injection_base))
        if probs is not None:
            record["probs"].append(self._flatten_to_cpu(probs))

    def set_generated_text(self, seq_id: int, text: str):
        """Set generated text for a debug sequence (called after generation completes)."""
        if not self.debug_enabled:
            return
        if seq_id in self.debug_seq_map:
            idx = self.debug_seq_map[seq_id]
            if idx in self.debug_records:
                self.debug_records[idx]["generated_text"] = text

    def set_generated_tokens(self, seq_id: int, token_ids, tokenizer=None):
        """
        Attach generated token ids (and decoded tokens if tokenizer is provided)
        to the debug record. The length should match the number of recorded steps.
        """
        if not self.debug_enabled:
            return
        if seq_id not in self.debug_seq_map:
            return
        idx = self.debug_seq_map[seq_id]
        record = self.debug_records.get(idx)
        if record is None:
            return

        # Convert to plain Python ints to keep the debug file lightweight
        token_list = [int(t) for t in token_ids]
        record["token_ids"] = token_list

        tokens = None
        if tokenizer is not None:
            try:
                tokens = tokenizer.convert_ids_to_tokens(token_list)
            except Exception:
                try:
                    tokens = [tokenizer.decode([t], skip_special_tokens=False) for t in token_list]
                except Exception:
                    tokens = None

        if tokens is not None:
            record["tokens"] = tokens

    def save_debug(self):
        if not self.debug_enabled or not self.debug_save_path:
            return
        os.makedirs(os.path.dirname(self.debug_save_path) or ".", exist_ok=True)
        serialized = []
        for idx in sorted(self.debug_records.keys()):
            rec = self.debug_records[idx]
            if not rec["alpha"]:
                continue

            serialized_entry = {
                "debug_index": idx,
                "seq_id": rec["seq_id"],
                "alpha": torch.stack(rec["alpha"]),
                "s_prev": torch.stack(rec["s_prev"]),
                "h_t": torch.stack(rec["h_t"]),
                "h_tilde": torch.stack(rec["h_tilde"]),
                "entropy": torch.stack(rec["entropy"]),
                "top50_entropy": torch.stack(rec["top50_entropy"]) if "top50_entropy" in rec else None,
                "H_t": torch.stack(rec["H_t"]),
                "C_t": torch.stack(rec["C_t"]),
                "injection_norm": torch.stack(rec["injection_norm"]),
                "injection": torch.stack(rec["injection"]) if rec["injection"] else None,
                "injection_base": torch.stack(rec["injection_base"]) if rec["injection_base"] else None,
                "generated_text": rec.get("generated_text", ""),
                "token_ids": rec.get("token_ids", None),
                "tokens": rec.get("tokens", None),
            }
            # Add probs if available
            if rec["probs"]:
                serialized_entry["probs"] = torch.stack(rec["probs"])
            serialized.append(serialized_entry)
        torch.save(serialized, self.debug_save_path)
        print(f"Saved ODE debug traces for {len(serialized)} sequences to {self.debug_save_path}")


    def _compute_logits(self, hidden_states: torch.Tensor, sampling_metadata):
        orig_dtype = hidden_states.dtype
        device = hidden_states.device

        # CHANGED: Work in NORMALIZED space (after final_norm)
        # vLLM's compute_logits receives hidden_states that are ALREADY normalized by final_norm
        # We perform ODE injection in this normalized space, matching the training code
        hidden_states_normalized = hidden_states  # [num_tokens, d_model]

        seq_groups = sampling_metadata.seq_groups
        h_tilde_list = []
        token_offset = 0

        for seq_group in seq_groups:
            for seq_id, seq_data in seq_group.seq_data.items():
                if seq_group.query_len is not None:
                    num_tokens = seq_group.query_len
                elif seq_group.is_prompt:
                    num_tokens = seq_data.get_len()
                else:
                    num_tokens = 1

                h_seq_normalized = hidden_states_normalized[token_offset : token_offset + num_tokens]
                token_offset += num_tokens

                if seq_id not in self.ode_states:
                    self.ode_states[seq_id] = self._init_state(device)
                s_prev = self.ode_states[seq_id]
                debug_idx = self._get_debug_idx(seq_id)

                outputs = []
                # Only record debug info during generation (decode) phase, not during prompt (prefill)
                # This matches vanilla debug behavior and reduces debug data size
                is_generation_phase = not seq_group.is_prompt
                debug_token_count = 0

                for t in range(num_tokens):
                    h_t_normalized = h_seq_normalized[t : t + 1]  # [1, d_model] NORMALIZED
                    s_prev_before = s_prev

                    # Decide whether to apply ODE on prompt tokens
                    apply_ode = True
                    if seq_group.is_prompt:
                        if self.prompt_mode == "none":
                            apply_ode = False
                        elif self.prompt_mode == "last":
                            apply_ode = t == (num_tokens - 1)

                    if not apply_ode:
                        outputs.append(h_t_normalized)
                        continue

                    with torch.no_grad():
                        # Compute logits from NORMALIZED hidden states
                        logits = torch.matmul(h_t_normalized, self.readout.t())  # [1, vocab_size]

                        # GPT-2: compute entropy in fp32 to avoid softmax underflow / -inf log_probs
                        entropy_logits = logits.float() if self.is_gpt2 else logits
                        probs = torch.softmax(entropy_logits, dim=-1)  # [1, vocab_size]
                        log_probs = torch.log(probs.clamp(min=1e-9) if self.is_gpt2 else (probs + 1e-10))

                        # Compute legacy entropy for compatibility (although now unused)
                        entropy = -(probs * log_probs).sum(dim=-1, keepdim=True)  # [1, 1]

                        # Top-50 entropy: take top-50 logits, renormalize within top-50, then entropy
                        topk_vals, _ = torch.topk(entropy_logits, k=min(50, entropy_logits.size(-1)), dim=-1)
                        topk_log_probs = torch.log_softmax(topk_vals, dim=-1)  # [1, k]
                        top50_entropy = -(torch.softmax(topk_vals, dim=-1) * topk_log_probs).sum(dim=-1, keepdim=True)

                    # CHANGED: Call controller with NORMALIZED hidden states
                    # Controller injects in normalized space (after final_norm)
                    if debug_idx is not None or debug_token_count == 0:
                        (
                            s_prev,
                            h_tilde,
                            alpha,
                            H_t,
                            C_t,
                            injection_norm,
                        ) = self.ode_controller(h_t_normalized, s_prev.unsqueeze(0), logits, return_debug=True)
                    else:
                        s_prev, h_tilde, alpha = self.ode_controller(h_t_normalized, s_prev.unsqueeze(0), logits)
                        H_t, C_t, injection_norm = None, None, None

                    # h_tilde is already in normalized space, ready to pass to lm_head

                    debug_token_count += 1

                    # Record debug ONLY during generation phase (skip prompt tokens)
                    # This ensures debug.pt only contains generated tokens for visualization
                    if is_generation_phase:
                        # Compute injection vectors for visualization
                        injection_vec = h_tilde - h_t_normalized
                        alpha_safe = alpha.unsqueeze(-1)
                        # Avoid division by zero when alpha is near zero
                        injection_base = torch.where(
                            alpha_safe.abs() > 1e-6,
                            injection_vec / (alpha_safe + 1e-9),
                            torch.zeros_like(injection_vec),
                        )
                        self._record_step(
                            debug_idx=debug_idx,
                            s_prev=s_prev_before,
                            h_t=h_t_normalized,  # Record normalized hidden states
                            h_tilde=h_tilde,     # Record ODE-enhanced hidden states
                            alpha=alpha,
                            entropy=entropy if entropy is not None else torch.zeros_like(alpha.unsqueeze(-1)),
                            H_t=H_t if H_t is not None else torch.zeros_like(alpha),
                            C_t=C_t if C_t is not None else torch.zeros_like(alpha),
                            injection_norm=injection_norm if injection_norm is not None else torch.zeros_like(alpha),
                            probs=probs if debug_idx is not None else None,
                            top50_entropy=top50_entropy if debug_idx is not None else None,
                            injection=injection_vec,
                            injection_base=injection_base,
                        )
                    outputs.append(h_tilde)
                    s_prev = s_prev.squeeze(0)

                self.ode_states[seq_id] = s_prev
                h_tilde_list.append(torch.cat(outputs, dim=0))

        h_tilde_all = torch.cat(h_tilde_list, dim=0)
        if h_tilde_all.dtype != orig_dtype:
            h_tilde_all = h_tilde_all.to(dtype=orig_dtype)

        return self._original_compute_logits(h_tilde_all, sampling_metadata)

    def reset_states(self):
        self.ode_states.clear()

    def clear_state(self, seq_id: int):
        if seq_id in self.ode_states:
            del self.ode_states[seq_id]

    def unpatch(self):
        if self._original_compute_logits is not None:
            self.model.compute_logits = self._original_compute_logits
            print("Restored original vLLM compute_logits")


def patch_vllm_for_ode(
    llm,
    d_model: int,
    ode_checkpoint_path: str,
    state_dim: int = 128,
    hidden_dim: int = 512,
    mlp_depth: int = 2,
    gamma: float = 1.0,
    solver: str = "rk4",
    num_steps: int = 10,  # Number of steps from t=0 to t=1
    alpha_0: float = 10.0,
    alpha_mode: str = "normal",
    prompt_mode: str = "full",  # "full" | "none" | "last"
    debug: bool = False,
    debug_save_path: Optional[str] = None,
    debug_max_sequences: int = 5,
    debug_precision: str = "float16",
):
    model = llm.llm_engine.model_executor.driver_worker.model_runner.model
    param = next(model.parameters())
    device = param.device
    dtype = param.dtype

    # Note: Fixed gating parameter alpha_0 is defined in ODEController class
    controller = ODEController(
        d_model=d_model,
        state_dim=state_dim,
        hidden_dim=hidden_dim,
        mlp_depth=mlp_depth,
        gamma=gamma,
        gate_bias=-1.0,  # deprecated, kept for backward compatibility
        solver=solver,
        num_steps=num_steps,
        alpha_0=alpha_0,
        alpha_mode=alpha_mode,
        device=device,
        dtype=dtype,
    )
    controller.load_checkpoint(ode_checkpoint_path)
    controller = controller.to(device=device)
    controller.eval()

    patcher = vLLMODEPatcher(
        llm,
        controller,
        prompt_mode=prompt_mode,
        debug_enabled=debug,
        debug_save_path=debug_save_path,
        debug_max_sequences=debug_max_sequences,
        debug_precision=debug_precision,
    )
    return patcher
