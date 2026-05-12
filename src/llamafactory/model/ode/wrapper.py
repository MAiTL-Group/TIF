import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Any, Optional, Tuple, Union
from transformers.modeling_outputs import CausalLMOutputWithPast

from .controller import ODEController


class ODEModelWrapper(nn.Module):
    r"""Wrap base CausalLM with meta-adaptive ODE head."""

    def __init__(
        self,
        base_model: nn.Module,
        d_model: int,
        state_dim: int = 128,
        hidden_dim: int = 512,
        mlp_depth: int = 2,
        gamma: float = 1.0,
        lambda_energy: float = 0.01,
        proj_zero_init: bool = True,
        solver: str = "rk4",
        num_steps: int = 10,
        alpha_0: float = 10.0,
        rtol: float = 1e-3,
        atol: float = 1e-4,
        freeze_transformer: bool = False,
        lambda_aux: float = 1.0,
        rho_min_aux: float = 0.4,
        rho_max_aux: float = 0.7,
        rho_0_aux: float = 0.02,
        top_k_entropy: float = 0.2,
        lambda_use: float = 1.0,
    ):
        super().__init__()
        self.base_model = base_model
        self.config = base_model.config
        self.freeze_transformer = freeze_transformer

        self.ode_controller = ODEController(
            d_model=d_model,
            state_dim=state_dim,
            hidden_dim=hidden_dim,
            mlp_depth=mlp_depth,
            gamma=gamma,
            proj_zero_init=proj_zero_init,
            solver=solver,
            num_steps=num_steps,
            alpha_0=alpha_0,
            rtol=rtol,
            atol=atol,
        )
        self.lambda_energy = lambda_energy
        self.lambda_aux = lambda_aux
        self.rho_min_aux = rho_min_aux
        self.rho_max_aux = rho_max_aux
        self.rho_0_aux = rho_0_aux
        self.top_k_entropy = top_k_entropy
        self.lambda_use = lambda_use

        # Buffers for logging
        self._ce_loss_sum = 0.0
        self._loss_count = 0
        self._alpha_sum = 0.0
        self._alpha_count = 0
        self._grad_U_h_sum = 0.0
        self._grad_proj_sum = 0.0
        self._grad_g_theta_sum = 0.0
        self._grad_g_theta_max_sum = 0.0
        self._grad_count = 0
        self._grad_hooks_registered = False
        # New monitoring metrics
        self._entropy_sum = 0.0
        self._entropy_count = 0
        self._capacity_sum = 0.0
        self._capacity_count = 0
        self._lambda_sum = 0.0
        self._lambda_count = 0
        self._gate_scale_sum = 0.0
        self._gate_scale_count = 0
        self._injection_norm_sum = 0.0
        self._injection_norm_count = 0
        self._s_norm_sum = 0.0
        self._s_norm_count = 0
        self._h_norm_sum = 0.0
        self._h_norm_count = 0
        self._h_tilde_norm_sum = 0.0
        self._h_tilde_norm_count = 0
        self._delta_h_norm_sum = 0.0
        self._delta_h_norm_count = 0
        self._alpha_delta_h_norm_sum = 0.0
        self._alpha_delta_h_norm_count = 0
        self._aux_loss_sum = 0.0
        self._aux_loss_count = 0
        self._aux_loss_high_sum = 0.0
        self._aux_loss_high_count = 0
        self._aux_loss_low_sum = 0.0
        self._aux_loss_low_count = 0
        self._rho_sum = 0.0
        self._rho_count = 0
        self._high_entropy_ratio_sum = 0.0
        self._high_entropy_ratio_count = 0
        self._q_80_sum = 0.0
        self._q_80_count = 0
        self._high_entropy_compliant_ratio_sum = 0.0
        self._high_entropy_compliant_ratio_count = 0
        self._low_entropy_compliant_ratio_sum = 0.0
        self._low_entropy_compliant_ratio_count = 0
        self._use_loss_sum = 0.0
        self._use_loss_count = 0
        self._use_improved_ratio_sum = 0.0
        self._use_improved_ratio_count = 0
        self._low_entropy_ratio_sum = 0.0
        self._low_entropy_ratio_count = 0
        # NEW: Multiplicative gating metrics
        self._H_t_sum = 0.0
        self._H_t_count = 0
        self._H_t_max_sum = 0.0
        self._H_t_max_count = 0
        self._H_t_min_sum = 0.0
        self._H_t_min_count = 0
        self._C_t_sum = 0.0
        self._C_t_count = 0
        self._lambda_capacity_sum = 0.0
        self._lambda_capacity_count = 0

        # Cache readout weight/layer and final norm (not registered as parameters)
        object.__setattr__(self, "_readout_weight", None)
        object.__setattr__(self, "_readout_layer", None)
        object.__setattr__(self, "_final_norm", None)
        self._setup_model_components()

        # Mark ODE controller as a leaf module for DeepSpeed Zero-3
        # This ensures all parameters are gathered once when entering the controller,
        # preventing deadlocks from different ranks gathering parameters at different times
        try:
            from deepspeed.utils import set_z3_leaf_modules
            set_z3_leaf_modules(self, [ODEController])
        except (ImportError, Exception):
            pass  # Not using DeepSpeed Zero-3 or failed to set

        if self.freeze_transformer:
            self.freeze_base_transformer()

    def _setup_model_components(self):
        model = self.base_model

        # Find lm_head (readout layer)
        readout_weight = None
        readout_layer = None
        if hasattr(model, "lm_head"):
            readout_layer = model.lm_head
            readout_weight = readout_layer.weight
        elif hasattr(model, "output"):
            readout_layer = model.output
            readout_weight = readout_layer.weight
        else:
            raise ValueError("Cannot find lm_head or output layer in base model")
        object.__setattr__(self, "_readout_weight", readout_weight)
        object.__setattr__(self, "_readout_layer", readout_layer)

        # Find final norm - CHANGED: We now keep reference to apply it AFTER injection
        # Strategy: Inject in pre-normalized space, then apply final_norm to ensure
        # proper distribution for lm_head
        #
        # Model structures:
        # - Qwen2ForCausalLM: model.model.norm
        # - LlamaForCausalLM: model.model.norm
        # - GPT2LMHeadModel: model.transformer.ln_f
        final_norm = None
        if hasattr(model, "model") and hasattr(model.model, "norm"):
            # Llama, Qwen: model.model.norm
            final_norm = model.model.norm
        elif hasattr(model, "transformer") and hasattr(model.transformer, "ln_f"):
            # GPT-2: model.transformer.ln_f
            final_norm = model.transformer.ln_f
        elif hasattr(model, "norm"):
            # Direct access (Gemma2, etc)
            final_norm = model.norm
        elif getattr(model.config, "model_type", "") == "gemma3":
            # Deterministic checks for Gemma 3 variants based on modeling_gemma3.py structure
            if hasattr(model, "model") and hasattr(model.model, "norm"):
                # Case: Gemma3ForCausalLM -> self.model (Gemma3TextModel) -> self.norm
                final_norm = model.model.norm
            elif hasattr(model, "model") and hasattr(model.model, "language_model") and hasattr(model.model.language_model, "norm"):
                 # Case: Gemma3ForConditionalGeneration -> self.model (Gemma3Model) -> self.language_model (Gemma3TextModel) -> self.norm
                 final_norm = model.model.language_model.norm
            elif hasattr(model, "language_model") and hasattr(model.language_model, "norm"):
                 # Case: Gemma3Model -> self.language_model (Gemma3TextModel) -> self.norm
                 final_norm = model.language_model.norm

        if final_norm is None:
            raise ValueError(
                f"Cannot find final norm layer in base model. "
                f"Model type: {type(model).__name__}, "
                f"has model.model: {hasattr(model, 'model')}, "
                f"has model.model.norm: {hasattr(model, 'model') and hasattr(model.model, 'norm')}"
            )

        object.__setattr__(self, "_final_norm", final_norm)

    def freeze_base_transformer(self):
        """Freeze transformer/base model; keep ODE controller and readout trainable."""
        for p in self.base_model.parameters():
            p.requires_grad = False
        if self._readout_layer is not None:
            for p in self._readout_layer.parameters():
                p.requires_grad = True
        elif self._readout_weight is not None and hasattr(self._readout_weight, "requires_grad"):
            self._readout_weight.requires_grad = True
        for p in self.ode_controller.parameters():
            p.requires_grad = True

    def _register_grad_hooks(self):
        if self._grad_hooks_registered:
            return

        def _accumulate_grad_U_h(grad):
            if grad is None:
                return
            self._grad_U_h_sum += grad.norm().item()
            self._grad_count += 1

        def _accumulate_grad_proj(grad):
            if grad is None:
                return
            self._grad_proj_sum += grad.norm().item()
            self._grad_count += 1

        def _accumulate_grad_g_theta(grad):
            if grad is None:
                return
            norm_val = grad.norm().item()
            self._grad_g_theta_sum += norm_val
            self._grad_g_theta_max_sum = max(self._grad_g_theta_max_sum, norm_val)
            self._grad_count += 1

        self.ode_controller.U_h.weight.register_hook(_accumulate_grad_U_h)
        if self.ode_controller.U_h.bias is not None:
            self.ode_controller.U_h.bias.register_hook(_accumulate_grad_U_h)

        # Register hooks for projection layer
        self.ode_controller.proj.weight.register_hook(_accumulate_grad_proj)
        if self.ode_controller.proj.bias is not None:
            self.ode_controller.proj.bias.register_hook(_accumulate_grad_proj)

        for p in self.ode_controller.g_theta.parameters():
            p.register_hook(_accumulate_grad_g_theta)

        self._grad_hooks_registered = True

    @property
    def device(self):
        return next(self.parameters()).device

    @property
    def dtype(self):
        return next(self.parameters()).dtype

    def _compute_entropy_sequence(self, hidden_states: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute entropy H_t = -sum(p * log p) for each timestep.
        Also returns logits for later computing log_probs (memory efficient).

        Memory optimization: Compute entropy in chunks to avoid storing full [B, T, vocab] probs/log_probs.

        Args:
            hidden_states: [B, T, d_model] - hidden states sequence

        Returns:
            entropy_seq: [B, T] - entropy for each timestep (DETACHED, no gradients)
            logits: [B, T, vocab_size] - logits (DETACHED, used for computing log_probs later)
        """
        batch_size, seq_len, _ = hidden_states.shape

        # Compute logits through lm_head for all timesteps
        # [B, T, d_model] -> [B, T, vocab_size]
        if self._readout_layer is not None:
            logits = self._readout_layer(hidden_states)
        else:
            logits = torch.matmul(hidden_states, self._readout_weight.t())

        # Memory-efficient entropy computation: process in chunks along time dimension
        # This avoids creating full [B, T, vocab] probs and log_probs tensors simultaneously
        chunk_size = 512  # Process 512 timesteps at a time
        entropy_list = []

        for i in range(0, seq_len, chunk_size):
            end = min(i + chunk_size, seq_len)
            logits_chunk = logits[:, i:end, :]  # [B, chunk, vocab]

            # Compute entropy for this chunk
            log_probs_chunk = F.log_softmax(logits_chunk, dim=-1)  # [B, chunk, vocab]
            probs_chunk = torch.exp(log_probs_chunk)                # [B, chunk, vocab]
            entropy_chunk = -(probs_chunk * log_probs_chunk).sum(dim=-1)  # [B, chunk]

            entropy_list.append(entropy_chunk)

            # Release intermediate tensors immediately
            del log_probs_chunk, probs_chunk

        # Concatenate chunks to get full entropy sequence
        entropy = torch.cat(entropy_list, dim=1)  # [B, T]

        # IMPORTANT: Detach gradients - we don't want usefulness loss to affect base LLM
        # Return logits instead of log_probs to save memory (compute log_probs on shifted version later)
        entropy = entropy.detach()
        logits = logits.detach()

        return entropy, logits

    def forward(
        self,
        input_ids: torch.LongTensor = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[Tuple] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        **kwargs,
    ) -> Union[Tuple, CausalLMOutputWithPast]:
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        # CHANGED: Work in NORMALIZED space (after final_norm)
        # This is simpler, more stable, and compatible with vLLM inference
        outputs = self.base_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            labels=None,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=True,
            return_dict=True,
            **kwargs,
        )

        # Get normalized hidden states (after final_norm)
        # outputs.hidden_states[-1] is the output from the last transformer layer BEFORE final_norm
        # We apply final_norm to get normalized states
        hidden_states_after_last_layer = outputs.hidden_states[-1]  # [B, T, d] - before final_norm

        # FIX: GPT-2 hidden_states[-1] is ALREADY normalized (contains final norm).
        # Qwen3 family also returns hidden_states that have already been normalized.
        # Only apply final_norm for models that need it.
        model_type = getattr(self.config, "model_type", None)
        if model_type == "gpt2":
            hidden_states_normalized = hidden_states_after_last_layer
        elif model_type is not None and (
            model_type.startswith("qwen3")
            or model_type.startswith("qwen2")
            or model_type.startswith("gemma")
            or "gemma" in model_type  # covers gemma2, paligemma, recurrent_gemma, vaultgemma, etc.
        ):
            hidden_states_normalized = hidden_states_after_last_layer
        else:
            hidden_states_normalized = self._final_norm(hidden_states_after_last_layer)  # [B, T, d] - after final_norm

        batch_size, seq_len, _ = hidden_states_normalized.size()

        # Compute logits for computing demand (H_t) and usefulness loss
        # Use NORMALIZED states for correct logits computation
        entropy_seq, logits_vanilla = self._compute_entropy_sequence(hidden_states_normalized)  # [B, T], [B, T, vocab]

        # IMPORTANT: For progressive unfreezing with DeepSpeed ZeRO-3
        # Even if base_model is frozen, we need the output tensor to require gradients
        # Otherwise ZeRO-3 will raise: "A module cannot be set as a leaf module when it does not have
        # any input tensors that require gradients and has output tensors that require gradients"
        if not hidden_states_normalized.requires_grad:
            hidden_states_normalized = hidden_states_normalized.detach().requires_grad_(True)

        # Run ODE dynamics with Demand-Gated FiLM Injection
        # CHANGED: Pass NORMALIZED hidden states to controller
        # Controller will inject in normalized space (after final_norm)
        h_tilde_seq, s_seq, alpha_seq, metrics = self.ode_controller(
            hidden_states_normalized, logits_seq=logits_vanilla, inject_mask=None
        )

        # Synchronize all ranks before calling readout layer (which triggers parameter gathering)
        if torch.distributed.is_initialized():
            torch.distributed.barrier()

        # Compute logits from NORMALIZED h_tilde
        logits = (
            self._readout_layer(h_tilde_seq)
            if self._readout_layer is not None
            else torch.matmul(h_tilde_seq, self._readout_weight.t())
        )

        loss = None
        if labels is not None:
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            ce_loss = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
            )

            # Injection Amplitude Regularization with Band-Pass + Suppression
            # Reference: rho_t = ||alpha_t * Proj(s_t)||_2 / (||h_t||_2 + eps)
            # High-entropy (Top 20%): band-pass constraint [rho_min, rho_max]
            # Low-entropy: suppression constraint <= rho_0
            #
            # IMPORTANT: Only compute loss and statistics on ANSWER tokens (where labels != IGNORE_INDEX)
            # This matches inference behavior where only generation phase is affected

            # Create answer mask: only compute loss/stats where we have valid labels
            # shift_labels is [B, T-1], so we need to align with [B, T] tensors
            from llamafactory.extras.constants import IGNORE_INDEX
            answer_mask = (shift_labels != IGNORE_INDEX).float()  # [B, T-1]
            # Pad with 0 at the beginning to match [B, T] shape (first token is always prompt)
            answer_mask = F.pad(answer_mask, (1, 0), value=0.0)  # [B, T]

            # 1. Compute injection amplitude rho_t (on full sequence for ODE dynamics)
            # Use injection_norm_seq from metrics (||effective injection||_2)
            injection_norm_seq = metrics["injection_norm_seq"]  # [B, T]
            # Use normalized states for computing h_norm (since injection happens in normalized space)
            h_norm = hidden_states_normalized.norm(p=2, dim=-1)  # [B, T]
            rho_t = injection_norm_seq / (h_norm + 1e-8)  # [B, T], relative injection amplitude

            # 2. Compute Top-K entropy mask ONLY on answer tokens (per-sequence quantile)
            # Filter entropy values to only consider answer tokens
            entropy_answer = entropy_seq * answer_mask + (1 - answer_mask) * (-1e10)  # Mask out prompt tokens
            # For quantile, we need valid values only, so use masked entropy
            # Compute quantile only on answer tokens (ignore masked values)
            quantile_threshold = 1.0 - self.top_k_entropy  # 0.8 for top 20%
            # Use only answer tokens for quantile calculation
            q_80_list = []
            for b in range(entropy_seq.size(0)):
                valid_entropy = entropy_seq[b][answer_mask[b] > 0.5]  # Get answer tokens only
                if valid_entropy.numel() > 0:
                    q_80_b = torch.quantile(valid_entropy.float(), quantile_threshold)
                else:
                    q_80_b = torch.tensor(0.0, device=entropy_seq.device, dtype=entropy_seq.dtype)
                q_80_list.append(q_80_b)
            q_80 = torch.stack(q_80_list).unsqueeze(-1)  # [B, 1]

            # Hard mask: m_t = 1 if H_t >= q_80 (high entropy) AND in answer, else 0
            m_t = ((entropy_seq >= q_80.to(entropy_seq.dtype)).float() * answer_mask)  # [B, T]

            # 3. High-entropy band-pass loss (only on answer tokens)
            # L_high = m_t * [ReLU(rho_min - rho_t)^2 + ReLU(rho_t - rho_max)^2]
            L_high = m_t * (
                F.relu(self.rho_min_aux - rho_t) ** 2 +  # penalty if too small
                F.relu(rho_t - self.rho_max_aux) ** 2    # penalty if too large
            )  # [B, T]
            # Average only over answer tokens
            L_high_mean = L_high.sum() / (answer_mask.sum() + 1e-8)  # scalar

            # 4. Low-entropy suppression loss (only on answer tokens)
            # L_low = (1 - m_t) * ReLU(rho_t - rho_0)^2, but only where answer_mask=1
            low_entropy_mask = (1 - m_t / (answer_mask + 1e-8)) * answer_mask  # Low entropy in answer region
            L_low = low_entropy_mask * F.relu(rho_t - self.rho_0_aux) ** 2  # [B, T]
            L_low_mean = L_low.sum() / (answer_mask.sum() + 1e-8)  # scalar

            # 5. Compute compliance ratios (only on answer tokens)
            # High-entropy compliance: percentage of high-entropy answer tokens with rho in [rho_min, rho_max]
            high_entropy_compliant = ((rho_t >= self.rho_min_aux) & (rho_t <= self.rho_max_aux) & (m_t > 0.5)).float()
            high_entropy_compliant_ratio = high_entropy_compliant.sum() / (m_t.sum() + 1e-8)  # scalar

            # Low-entropy compliance: percentage of low-entropy answer tokens with rho <= rho_0
            low_entropy_answer = low_entropy_mask > 0.5
            low_entropy_compliant = ((rho_t <= self.rho_0_aux) & low_entropy_answer).float()
            low_entropy_compliant_ratio = low_entropy_compliant.sum() / (low_entropy_answer.float().sum() + 1e-8)

            # 6. Total injection impact regularization
            #L_impact = L_high_mean + L_low_mean
            L_impact = L_high_mean
            aux_loss = self.lambda_aux * L_impact

            # 7. Usefulness regularization: ensure ODE injection improves gold token probability
            # P(gold | h_tilde) > P(gold | h)
            # Loss: L_use = ReLU(log_p_gold_vanilla - log_p_gold_ode) * low_entropy_answer_mask
            # IMPORTANT: Only apply on LOW-ENTROPY answer tokens (where model is more confident)
            # Compute log_probs only on shifted versions to save memory (avoid storing full [B,T,vocab] tensors)

            # Compute low-entropy answer token mask
            # m_t = 1 for high-entropy answer tokens, 0 for low-entropy or prompt tokens
            # low_entropy_answer_mask = answer tokens with low entropy
            low_entropy_answer_mask = answer_mask - m_t  # [B, T]
            # This gives: 1 for low-entropy answer tokens, 0 otherwise

            # Memory-efficient: compute log_probs only on shifted logits (not full sequence)
            # This avoids storing 2 * [B, T, vocab] log_probs tensors and their shifted copies
            shift_logits_vanilla = logits_vanilla[..., :-1, :].contiguous()  # [B, T-1, vocab]
            shift_log_probs_vanilla = F.log_softmax(shift_logits_vanilla, dim=-1)  # [B, T-1, vocab]

            shift_logits_ode = logits[..., :-1, :].contiguous()  # [B, T-1, vocab]
            shift_log_probs_ode = F.log_softmax(shift_logits_ode, dim=-1)  # [B, T-1, vocab]
            # shift_labels already defined above (line 332)

            # Extract gold token log probabilities using gather
            # IMPORTANT: shift_labels contains IGNORE_INDEX (-100), which is invalid for gather
            # Replace IGNORE_INDEX with 0 (a valid index), then use answer_mask to filter
            from llamafactory.extras.constants import IGNORE_INDEX
            shift_labels_safe = shift_labels.clone()
            shift_labels_safe[shift_labels == IGNORE_INDEX] = 0  # Replace invalid indices with 0

            labels_expanded = shift_labels_safe.unsqueeze(-1)  # [B, T-1, 1]
            log_p_gold_vanilla = torch.gather(shift_log_probs_vanilla, dim=-1, index=labels_expanded).squeeze(-1)  # [B, T-1]
            log_p_gold_ode = torch.gather(shift_log_probs_ode, dim=-1, index=labels_expanded).squeeze(-1)  # [B, T-1]

            # Pad to match [B, T] shape (low_entropy_answer_mask is [B, T])
            log_p_gold_vanilla = F.pad(log_p_gold_vanilla, (1, 0), value=0.0)  # [B, T]
            log_p_gold_ode = F.pad(log_p_gold_ode, (1, 0), value=0.0)  # [B, T]

            # Compute usefulness loss: penalize when ODE makes gold token less likely
            # Only compute on LOW-ENTROPY answer tokens
            L_use = F.relu(log_p_gold_vanilla - log_p_gold_ode) * low_entropy_answer_mask  # [B, T]
            L_use_mean = L_use.sum() / (low_entropy_answer_mask.sum() + 1e-8)  # scalar
            use_loss = self.lambda_use * L_use_mean

            # Compute usefulness improvement ratio: percentage of low-entropy answer tokens where ODE improved gold prob
            use_improved = ((log_p_gold_ode > log_p_gold_vanilla) & (low_entropy_answer_mask > 0.5)).float()
            use_improved_ratio = use_improved.sum() / (low_entropy_answer_mask.sum() + 1e-8)  # scalar

            loss = ce_loss + aux_loss + use_loss

            # logging accumulators (only on answer tokens to match loss computation)
            self._ce_loss_sum += ce_loss.detach().item()
            self._loss_count += 1
            self._aux_loss_sum += aux_loss.detach().item()
            self._aux_loss_count += 1
            self._aux_loss_high_sum += L_high_mean.detach().item()
            self._aux_loss_high_count += 1
            self._aux_loss_low_sum += L_low_mean.detach().item()
            self._aux_loss_low_count += 1
            self._use_loss_sum += use_loss.detach().item()
            self._use_loss_count += 1

            # Compute masked statistics (only on answer tokens)
            num_answer_tokens = answer_mask.sum()
            if num_answer_tokens > 0:
                # Injection amplitude (only answer tokens)
                rho_answer_mean = (rho_t * answer_mask).sum() / num_answer_tokens
                self._rho_sum += rho_answer_mean.detach().item()
                self._rho_count += 1

                # High-entropy ratio (only answer tokens)
                high_entropy_answer_ratio = m_t.sum() / num_answer_tokens
                self._high_entropy_ratio_sum += high_entropy_answer_ratio.detach().item()
                self._high_entropy_ratio_count += 1

                # Low-entropy ratio (only answer tokens) - used for usefulness loss
                low_entropy_answer_ratio = low_entropy_answer_mask.sum() / num_answer_tokens
                self._low_entropy_ratio_sum += low_entropy_answer_ratio.detach().item()
                self._low_entropy_ratio_count += 1

                # Entropy quantile (per-batch average)
                self._q_80_sum += q_80.detach().mean().item()
                self._q_80_count += 1

                # Compliance ratios
                self._high_entropy_compliant_ratio_sum += high_entropy_compliant_ratio.detach().item()
                self._high_entropy_compliant_ratio_count += 1
                self._low_entropy_compliant_ratio_sum += low_entropy_compliant_ratio.detach().item()
                self._low_entropy_compliant_ratio_count += 1

                # Usefulness improvement ratio
                self._use_improved_ratio_sum += use_improved_ratio.detach().item()
                self._use_improved_ratio_count += 1

                # Alpha statistics (only answer tokens)
                alpha_answer_mean = (alpha_seq * answer_mask).sum() / num_answer_tokens
                self._alpha_sum += alpha_answer_mean.detach().item()
                self._alpha_count += 1

                # Entropy statistics (only answer tokens)
                entropy_answer_mean = (entropy_seq * answer_mask).sum() / num_answer_tokens
                self._entropy_sum += entropy_answer_mean.detach().item()
                self._entropy_count += 1

                # NEW: Multiplicative gating metrics (only answer tokens)
                # H_t: full-vocab entropy (demand)
                H_t_answer_mean = (metrics["H_t_seq"] * answer_mask).sum() / num_answer_tokens
                self._H_t_sum += H_t_answer_mean.detach().item()
                self._H_t_count += 1

                # H_t max and min (only answer tokens)
                H_t_answer_vals = metrics["H_t_seq"][answer_mask > 0.5]
                if H_t_answer_vals.numel() > 0:
                    H_t_answer_max_val = H_t_answer_vals.max()
                    H_t_answer_min_val = H_t_answer_vals.min()
                    self._H_t_max_sum += H_t_answer_max_val.detach().item()
                    self._H_t_max_count += 1
                    self._H_t_min_sum += H_t_answer_min_val.detach().item()
                    self._H_t_min_count += 1

                # C_t: capacity (supply)
                C_t_answer_mean = (metrics["C_t_seq"] * answer_mask).sum() / num_answer_tokens
                self._C_t_sum += C_t_answer_mean.detach().item()
                self._C_t_count += 1

                # Log learnable parameter λ (capacity scaling)
                self._lambda_capacity_sum += self.ode_controller.lambda_capacity.detach().item()
                self._lambda_capacity_count += 1

                # Log state norm statistics (only answer tokens)
                # Compute s_norm from s_seq [B, T, state_dim]
                s_norm_seq = s_seq.detach().norm(p=2, dim=-1)  # [B, T]
                s_norm_answer_mean = (s_norm_seq * answer_mask).sum() / num_answer_tokens
                self._s_norm_sum += s_norm_answer_mean.item()
                self._s_norm_count += 1

                # Log hidden state norms (only answer tokens)
                # Use normalized states for logging since that's what we inject into
                h_norm_seq = hidden_states_normalized.detach().norm(p=2, dim=-1)  # [B, T]
                h_norm_answer_mean = (h_norm_seq * answer_mask).sum() / num_answer_tokens
                self._h_norm_sum += h_norm_answer_mean.item()
                self._h_norm_count += 1

                # Log enhanced hidden state norms (only answer tokens)
                h_tilde_norm_seq = h_tilde_seq.detach().norm(p=2, dim=-1)  # [B, T]
                h_tilde_norm_answer_mean = (h_tilde_norm_seq * answer_mask).sum() / num_answer_tokens
                self._h_tilde_norm_sum += h_tilde_norm_answer_mean.item()
                self._h_tilde_norm_count += 1

                # Log injection norm (||alpha_t * Proj(s_t)||_2) from controller (only answer tokens)
                injection_norm_answer_mean = (injection_norm_seq.detach() * answer_mask).sum() / num_answer_tokens
                self._delta_h_norm_sum += injection_norm_answer_mean.item()
                self._delta_h_norm_count += 1

                # Log alpha * delta_h norm (same as injection norm, only answer tokens)
                self._alpha_delta_h_norm_sum += injection_norm_answer_mean.item()
                self._alpha_delta_h_norm_count += 1
                # Log injection norm separately for clarity
                self._injection_norm_sum += injection_norm_answer_mean.item()
                self._injection_norm_count += 1

        # Register gradient hooks lazily (once) to monitor ODE component grads
        if self.training:
            self._register_grad_hooks()

        if not return_dict:
            output = (logits,) + outputs[1:]
            return (loss,) + output if loss is not None else output

        return CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states if output_hidden_states else None,
            attentions=outputs.attentions if output_attentions else None,
        )

    def save_pretrained(self, save_directory: str, **kwargs):
        """
        Save the model with separate ODE and base components.

        This saves:
        1. Base model (via base_model.save_pretrained)
        2. ODE controller (ode_controller.pt + ode_config.json)
        """
        import os
        import json

        os.makedirs(save_directory, exist_ok=True)

        # Save base model if supported (mirrors SSMModelWrapper behavior)
        if hasattr(self.base_model, "save_pretrained"):
            self.base_model.save_pretrained(save_directory, **kwargs)

        # Save ODE controller weights
        ode_path = os.path.join(save_directory, "ode_controller.pt")
        torch.save(self.ode_controller.state_dict(), ode_path)

        # Save ODE config
        ode_config = {
            "d_model": self.ode_controller.d_model,
            "state_dim": self.ode_controller.state_dim,
            "hidden_dim": self.ode_controller.hidden_dim,
            "mlp_depth": self.ode_controller.mlp_depth,
            "gamma": self.ode_controller.gamma,
            "lambda_energy": self.lambda_energy,
            "alpha_0": self.ode_controller.alpha_0,
            "solver": self.ode_controller.solver,
            "proj_zero_init": self.ode_controller.proj_zero_init,
            "num_steps": self.ode_controller.num_steps,
            "step_size": self.ode_controller.step_size,
            "lambda_capacity": float(self.ode_controller.lambda_capacity.detach().float().item()),
            "lambda_aux": self.lambda_aux,
            "rho_min_aux": self.rho_min_aux,
            "rho_max_aux": self.rho_max_aux,
            "rho_0_aux": self.rho_0_aux,
            "top_k_entropy": self.top_k_entropy,
            "lambda_use": self.lambda_use,
        }

        with open(os.path.join(save_directory, "ode_config.json"), "w") as f:
            json.dump(ode_config, f, indent=2)

    def load_ode_checkpoint(self, path: str):
        state_dict = torch.load(path, map_location="cpu")

        # Backward compatibility: handle old checkpoints that only have 'proj'
        # Copy 'proj' to 'W_p' if W_p is missing
        if "proj.weight" in state_dict and "W_p.weight" not in state_dict:
            print("[ODE] Loading old checkpoint format: copying proj -> W_p")
            state_dict["W_p.weight"] = state_dict["proj.weight"]
            if "proj.bias" in state_dict:
                state_dict["W_p.bias"] = state_dict["proj.bias"]
            # W_g will be randomly initialized (zero-init was already done in __init__)

        self.ode_controller.load_state_dict(state_dict, strict=False)

    def generate(
        self,
        inputs: Optional[torch.LongTensor] = None,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        generation_config: Optional[Any] = None,
        max_new_tokens: Optional[int] = None,
        max_length: Optional[int] = None,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        top_k: Optional[int] = None,
        do_sample: Optional[bool] = None,
        eos_token_id: Optional[Union[int, list]] = None,
        pad_token_id: Optional[int] = None,
        num_return_sequences: int = 1,
        **kwargs,
    ) -> torch.LongTensor:
        """
        Generate text with ODE enhancement.

        Note: This is a simple implementation without KV cache.
        For better performance with very long sequences, consider optimizations.
        """
        # Handle input_ids vs inputs
        if input_ids is None:
            input_ids = inputs
        if input_ids is None:
            raise ValueError("input_ids or inputs must be provided")

        # Extract parameters from generation_config if provided
        if generation_config is not None:
            if max_new_tokens is None:
                max_new_tokens = getattr(generation_config, "max_new_tokens", None)
            if max_length is None:
                max_length = getattr(generation_config, "max_length", None)
            if temperature is None:
                temperature = getattr(generation_config, "temperature", None)
            if top_p is None:
                top_p = getattr(generation_config, "top_p", None)
            if do_sample is None:
                do_sample = getattr(generation_config, "do_sample", None)
            if eos_token_id is None:
                eos_token_id = getattr(generation_config, "eos_token_id", None)
            if pad_token_id is None:
                pad_token_id = getattr(generation_config, "pad_token_id", None)

        # Set defaults
        if max_new_tokens is None:
            if max_length is not None:
                max_new_tokens = max_length - input_ids.size(1)
            else:
                max_new_tokens = 512
        if temperature is None:
            temperature = 1.0
        if top_p is None:
            top_p = 1.0
        if do_sample is None:
            do_sample = False

        batch_size = input_ids.size(0)
        device = input_ids.device
        dtype = next(self.parameters()).dtype

        # Initialize ODE state
        s_t = torch.zeros(batch_size, self.ode_controller.state_dim, device=device, dtype=dtype)

        generated_ids = input_ids.clone()

        for _ in range(max_new_tokens):
            # Forward through base model (full sequence)
            outputs = self.base_model(
                input_ids=generated_ids,
                attention_mask=attention_mask,
                labels=None,
                use_cache=False,
                output_hidden_states=True,
                return_dict=True,
            )

            # Get last layer hidden states
            if hasattr(outputs, "hidden_states") and outputs.hidden_states is not None:
                hidden_states = outputs.hidden_states[-1]  # [B, T, d]
            else:
                raise ValueError("Model did not return hidden_states")

            # Apply final norm
            # FIX: GPT-2 hidden_states[-1] is ALREADY normalized.
            if self._final_norm is not None and getattr(self.config, "model_type", None) != "gpt2":
                hidden_states = self._final_norm(hidden_states)

            # Get last hidden state
            h_t = hidden_states[:, -1, :]  # [B, d]

            # Compute entropy (demand) for last position
            # We need to pass through lm_head to get logits first
            if self._readout_layer is not None:
                logits_for_entropy = self._readout_layer(h_t.unsqueeze(1))  # [B, 1, vocab]
            else:
                logits_for_entropy = torch.matmul(h_t.unsqueeze(1), self._readout_weight.t())  # [B, 1, vocab]

            probs_for_entropy = F.softmax(logits_for_entropy, dim=-1)  # [B, 1, vocab]
            log_probs = torch.log(probs_for_entropy + 1e-10)
            entropy_t = -(probs_for_entropy * log_probs).sum(dim=-1)  # [B, 1]
            entropy_t = entropy_t.detach()  # Don't backprop through entropy

            # Compute meta features
            phi_h = self.ode_controller.U_h(h_t)  # [B, state_dim]
            phi = phi_h  # [B, state_dim]

            # Update ODE state
            if self.ode_controller.solver == "rk4":
                from .controller import rk4_step

                s_new = s_t
                for _ in range(self.ode_controller.num_steps):
                    s_new = rk4_step(
                        self.ode_controller.g_theta, s_new, phi, self.ode_controller.step_size, self.ode_controller.gamma
                    )
            elif self.ode_controller.solver == "heun":
                s_new = self.ode_controller._step_heun(s_t, phi)
            else:  # euler
                s_new = self.ode_controller._step_euler(s_t, phi)

            # Compute capacity (supply)
            capacity = self.ode_controller._compute_capacity(s_new)  # [B, 1]

            # Compute gating: alpha = alpha_0 * H_t * C_t
            alpha = self.ode_controller.alpha_0 * entropy_t * capacity  # [B, 1]

            # Enhanced hidden state
            delta_h = self.ode_controller.proj(s_new)  # [B, d_model]
            h_tilde_t = h_t + alpha * delta_h  # [B, d_model]

            # Compute logits for next token
            if self._readout_layer is not None:
                logits = self._readout_layer(h_tilde_t)  # [B, vocab]
            else:
                logits = torch.matmul(h_tilde_t, self._readout_weight.t())  # [B, vocab]

            # Sample next token
            if do_sample and temperature > 0:
                logits = logits / temperature
                if top_p < 1.0:
                    sorted_logits, sorted_indices = torch.sort(logits, descending=True)
                    cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
                    sorted_indices_to_remove = cumulative_probs > top_p
                    sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
                    sorted_indices_to_remove[..., 0] = 0
                    indices_to_remove = sorted_indices_to_remove.scatter(1, sorted_indices, sorted_indices_to_remove)
                    logits[indices_to_remove] = float("-inf")
                probs = F.softmax(logits, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)
            else:
                next_token = logits.argmax(dim=-1, keepdim=True)

            # Append
            generated_ids = torch.cat([generated_ids, next_token], dim=-1)

            # Update attention mask if provided
            if attention_mask is not None:
                attention_mask = torch.cat(
                    [attention_mask, torch.ones((batch_size, 1), device=device, dtype=attention_mask.dtype)], dim=-1
                )

            # Update ODE state for next iteration
            s_t = s_new

            # Check for EOS
            if eos_token_id is not None:
                if isinstance(eos_token_id, list):
                    if any((next_token == eid).all() for eid in eos_token_id):
                        break
                elif (next_token == eos_token_id).all():
                    break

        return generated_ids
