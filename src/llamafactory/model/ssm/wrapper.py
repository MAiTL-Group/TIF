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
SSM Model Wrapper for LLaMA-Factory.

Wraps a base CausalLM model and adds SSM dynamic head on top.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Any, Optional, Tuple, Union
from transformers.modeling_outputs import CausalLMOutputWithPast

from .controller import SSMController, spectral_radius_power_iteration


class SSMModelWrapper(nn.Module):
    """
    Wraps a base CausalLM model with SSM dynamic head.

    The SSM controller processes the hidden states from the transformer
    and produces enhanced hidden states for logit computation.
    """

    def __init__(
        self,
        base_model: nn.Module,
        d_model: int,
        ssm_state_dim: int = 128,
        ssm_low_rank: int = 16,
        ssm_use_gate: bool = True,
        ssm_max_norm: float = 10.0,
        ssm_init_radius: float = 0.99,
        ssm_parametrization: str = "tanh",
        ssm_lambda_smooth: float = 0.0001,
        ssm_lambda_stab: float = 0.01,
        ssm_target_radius: float = 0.7,
    ):
        super().__init__()
        self.base_model = base_model
        self.config = base_model.config

        # SSM Controller
        self.ssm_controller = SSMController(
            d_model=d_model,
            m=ssm_state_dim,
            low_rank=ssm_low_rank,
            use_gate=ssm_use_gate,
            init_radius=ssm_init_radius,
            parametrization=ssm_parametrization,
            max_norm=ssm_max_norm,
        )

        # Regularization parameters
        self.ssm_lambda_smooth = ssm_lambda_smooth
        self.ssm_lambda_stab = ssm_lambda_stab
        self.ssm_target_radius = ssm_target_radius

        # Store last z_seq for regularization computation
        self._last_z_seq = None

        # Store individual losses for logging (accumulated for averaging)
        self._last_ce_loss = None
        self._last_smooth_loss = None
        self._last_stab_loss = None
        # Accumulator for averaging over logging steps
        self._ce_loss_sum = 0.0
        self._smooth_loss_sum = 0.0
        self._stab_loss_sum = 0.0
        self._loss_count = 0

        # Get readout weight reference (not saved in state_dict)
        # Using object.__setattr__ to bypass nn.Module's parameter tracking
        object.__setattr__(self, '_readout_weight', None)
        object.__setattr__(self, '_final_norm', None)
        self._setup_model_components()

    def _setup_model_components(self):
        """Setup references to model components based on architecture."""
        model = self.base_model

        # Handle PEFT-wrapped models
        if hasattr(model, 'base_model') and hasattr(model.base_model, 'model'):
            # PEFT model: model.base_model.model is the actual transformer
            inner_model = model.base_model.model
        else:
            inner_model = model

        # Try to get readout weight (lm_head)
        readout_weight = None
        if hasattr(inner_model, 'lm_head'):
            readout_weight = inner_model.lm_head.weight
        elif hasattr(model, 'lm_head'):
            readout_weight = model.lm_head.weight
        elif hasattr(inner_model, 'output'):
            readout_weight = inner_model.output.weight
        else:
            raise ValueError("Cannot find lm_head or output layer in base model")
        object.__setattr__(self, '_readout_weight', readout_weight)

        # Try to get final normalization layer
        # For PEFT models, we need to look deeper
        final_norm = None

        # Check various model architectures
        if hasattr(inner_model, 'model') and hasattr(inner_model.model, 'norm'):
            # Llama, Qwen, etc.
            final_norm = inner_model.model.norm
        elif hasattr(inner_model, 'transformer') and hasattr(inner_model.transformer, 'ln_f'):
            # GPT-2 style
            final_norm = inner_model.transformer.ln_f
        elif hasattr(inner_model, 'model') and hasattr(inner_model.model, 'final_layernorm'):
            # Some other architectures
            final_norm = inner_model.model.final_layernorm
        # Note: some models apply norm inside lm_head, so final_norm may be None
        object.__setattr__(self, '_final_norm', final_norm)

    @property
    def device(self):
        return next(self.parameters()).device

    @property
    def dtype(self):
        return next(self.parameters()).dtype

    def get_input_embeddings(self):
        return self.base_model.get_input_embeddings()

    def set_input_embeddings(self, value):
        self.base_model.set_input_embeddings(value)

    def get_output_embeddings(self):
        return self.base_model.get_output_embeddings()

    def set_output_embeddings(self, new_embeddings):
        self.base_model.set_output_embeddings(new_embeddings)

    def resize_token_embeddings(self, new_num_tokens):
        return self.base_model.resize_token_embeddings(new_num_tokens)

    def prepare_inputs_for_generation(self, *args, **kwargs):
        return self.base_model.prepare_inputs_for_generation(*args, **kwargs)

    def can_generate(self):
        return True

    def create_or_update_model_card(self, output_dir: str):
        """Create model card - delegate to base model if available."""
        if hasattr(self.base_model, 'create_or_update_model_card'):
            self.base_model.create_or_update_model_card(output_dir)
        # Otherwise skip - SSM wrapper doesn't need its own model card

    def compute_ssm_regularization(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute SSM regularization losses.

        Returns:
            smooth_loss: ||z_{t+1} - z_t||^2 averaged
            stab_loss: max(0, rho(A) - target_radius)^2
        """
        smooth_loss = torch.tensor(0.0, device=self.device)
        stab_loss = torch.tensor(0.0, device=self.device)

        # Smoothness loss
        if self._last_z_seq is not None and self._last_z_seq.size(1) > 1:
            z_diff = self._last_z_seq[:, 1:] - self._last_z_seq[:, :-1]
            smooth_loss = (z_diff ** 2).mean()

        # Stability loss
        A = self.ssm_controller.get_A()
        rho = spectral_radius_power_iteration(A)
        stab_loss = F.relu(rho - self.ssm_target_radius) ** 2

        return smooth_loss, stab_loss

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
        """
        Forward pass with SSM enhancement.

        The flow is:
        1. Run base model to get hidden states
        2. Apply final normalization
        3. Run SSM controller to get enhanced hidden states
        4. Compute logits from enhanced hidden states
        5. Compute loss if labels provided
        """
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        # Forward through base model with output_hidden_states=True
        # This works with both regular models and PEFT-wrapped models
        outputs = self.base_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            labels=None,  # Don't compute loss in base model
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=True,  # Need hidden states
            return_dict=True,
            **kwargs,
        )

        # Get hidden states from the output
        # For CausalLM models, hidden_states is a tuple of all layer outputs
        if hasattr(outputs, 'hidden_states') and outputs.hidden_states is not None:
            hidden_states = outputs.hidden_states[-1]  # Last layer hidden states [B, T, d]
        else:
            raise ValueError("Model did not return hidden_states. Make sure output_hidden_states=True")

        # Apply final normalization if exists
        if self._final_norm is not None:
            hidden_states = self._final_norm(hidden_states)

        # Run SSM controller
        h_tilde_seq, z_seq = self.ssm_controller(hidden_states)  # [B, T, d], [B, T, m]
        self._last_z_seq = z_seq  # Store for regularization

        # Compute logits
        # Use base model's output layer so Zero-3 can handle weight gathering
        output_layer = self.base_model.get_output_embeddings()
        flat_h = h_tilde_seq.reshape(-1, h_tilde_seq.size(-1))
        logits = output_layer(flat_h).view(h_tilde_seq.size(0), h_tilde_seq.size(1), -1)

        # Compute loss if labels provided
        loss = None
        if labels is not None:
            # Shift for next token prediction
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()

            # Compute CE loss
            loss_fct = nn.CrossEntropyLoss()
            ce_loss = loss_fct(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1)
            )
            loss = ce_loss

            # Accumulate CE loss for averaging
            ce_loss_val = ce_loss.detach().item()
            self._ce_loss_sum += ce_loss_val
            self._loss_count += 1
            self._last_ce_loss = ce_loss.detach()

            # Add regularization if training
            if self.training:
                smooth_loss, stab_loss = self.compute_ssm_regularization()
                loss = loss + self.ssm_lambda_smooth * smooth_loss + self.ssm_lambda_stab * stab_loss

                # Accumulate individual losses for averaging
                self._smooth_loss_sum += smooth_loss.detach().item()
                self._stab_loss_sum += stab_loss.detach().item()
                self._last_smooth_loss = smooth_loss.detach()
                self._last_stab_loss = stab_loss.detach()

                # DEBUG: Print loss components
                import os
                if int(os.getenv("LOCAL_RANK", "0")) == 0 and self._loss_count % 10 == 0:
                    print(f"[SSM DEBUG] ce_loss={ce_loss.item():.4f}, smooth={smooth_loss.item():.4f}, "
                          f"stab={stab_loss.item():.4f}, total_loss={loss.item():.4f}")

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
        Generate text with SSM enhancement.

        Note: This is a simple implementation without KV cache.
        For better performance, use the standard generate with custom logits processor.
        """
        # Handle input_ids vs inputs
        if input_ids is None:
            input_ids = inputs
        if input_ids is None:
            raise ValueError("input_ids or inputs must be provided")

        # Extract parameters from generation_config if provided
        if generation_config is not None:
            if max_new_tokens is None:
                max_new_tokens = getattr(generation_config, 'max_new_tokens', None)
            if max_length is None:
                max_length = getattr(generation_config, 'max_length', None)
            if temperature is None:
                temperature = getattr(generation_config, 'temperature', None)
            if top_p is None:
                top_p = getattr(generation_config, 'top_p', None)
            if do_sample is None:
                do_sample = getattr(generation_config, 'do_sample', None)
            if eos_token_id is None:
                eos_token_id = getattr(generation_config, 'eos_token_id', None)
            if pad_token_id is None:
                pad_token_id = getattr(generation_config, 'pad_token_id', None)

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

        # Initialize SSM state
        z_t = self.ssm_controller.z0.expand(batch_size, 1, self.ssm_controller.m).squeeze(1)
        z_t = z_t.to(device=device, dtype=dtype)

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
            if hasattr(outputs, 'hidden_states') and outputs.hidden_states is not None:
                hidden_states = outputs.hidden_states[-1]  # [B, T, d]
            else:
                raise ValueError("Model did not return hidden_states")

            # Apply final norm
            if self._final_norm is not None:
                hidden_states = self._final_norm(hidden_states)

            # Get last hidden state
            h_t = hidden_states[:, -1, :]  # [B, d]

            # SSM step
            h_tilde_t, z_t = self.ssm_controller.forward_with_state(h_t, z_t)

            # Compute logits for last position
            output_layer = self.base_model.get_output_embeddings()
            logits = output_layer(h_tilde_t)  # [B, vocab]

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
                    logits[indices_to_remove] = float('-inf')
                probs = F.softmax(logits, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)
            else:
                next_token = logits.argmax(dim=-1, keepdim=True)

            # Append
            generated_ids = torch.cat([generated_ids, next_token], dim=-1)

            # Update attention mask if provided
            if attention_mask is not None:
                attention_mask = torch.cat([
                    attention_mask,
                    torch.ones((batch_size, 1), device=device, dtype=attention_mask.dtype)
                ], dim=-1)

            # Check for EOS
            if eos_token_id is not None:
                if isinstance(eos_token_id, list):
                    if any((next_token == eid).all() for eid in eos_token_id):
                        break
                elif (next_token == eos_token_id).all():
                    break

        return generated_ids

    def save_ssm_checkpoint(self, path: str):
        """Save only SSM controller weights."""
        torch.save(self.ssm_controller.state_dict(), path)

    def load_ssm_checkpoint(self, path: str):
        """Load SSM controller weights."""
        state_dict = torch.load(path, map_location='cpu')
        self.ssm_controller.load_state_dict(state_dict)

    def save_pretrained(self, save_directory: str, **kwargs):
        """
        Save the model with separate SSM and LoRA components.

        This saves:
        1. LoRA adapter (via base_model.save_pretrained)
        2. SSM controller (ssm_controller.pt)
        """
        import os
        os.makedirs(save_directory, exist_ok=True)

        # Save LoRA adapter if base_model supports it
        if hasattr(self.base_model, 'save_pretrained'):
            self.base_model.save_pretrained(save_directory, **kwargs)

        # Save SSM controller separately
        ssm_path = os.path.join(save_directory, 'ssm_controller.pt')
        torch.save(self.ssm_controller.state_dict(), ssm_path)

        # Save SSM config
        ssm_config = {
            'd_model': self.ssm_controller.d_model,
            'm': self.ssm_controller.m,
            'low_rank': self.ssm_controller.low_rank,
            'use_gate': self.ssm_controller.use_gate,
            'max_norm': self.ssm_controller.max_norm,
            'parametrization': self.ssm_controller.parametrization,
            'lambda_smooth': self.ssm_lambda_smooth,
            'lambda_stab': self.ssm_lambda_stab,
            'target_radius': self.ssm_target_radius,
        }
        import json
        config_path = os.path.join(save_directory, 'ssm_config.json')
        with open(config_path, 'w') as f:
            json.dump(ssm_config, f, indent=2)

    @classmethod
    def from_pretrained(cls, base_model, save_directory: str, **kwargs):
        """
        Load SSM model from saved checkpoint.

        Args:
            base_model: The base model (can be PeftModel or regular model)
            save_directory: Directory containing ssm_controller.pt and ssm_config.json
        """
        import os
        import json

        # Load SSM config
        config_path = os.path.join(save_directory, 'ssm_config.json')
        if os.path.exists(config_path):
            with open(config_path, 'r') as f:
                ssm_config = json.load(f)
        else:
            raise ValueError(f"SSM config not found at {config_path}")

        # Create wrapper
        wrapper = cls(
            base_model=base_model,
            d_model=ssm_config['d_model'],
            ssm_state_dim=ssm_config['m'],
            ssm_low_rank=ssm_config['low_rank'],
            ssm_use_gate=ssm_config['use_gate'],
            ssm_max_norm=ssm_config.get('max_norm', 10.0),
            ssm_parametrization=ssm_config['parametrization'],
            ssm_lambda_smooth=ssm_config.get('lambda_smooth', 0.0001),
            ssm_lambda_stab=ssm_config.get('lambda_stab', 0.01),
            ssm_target_radius=ssm_config.get('target_radius', 0.7),
        )

        # Load SSM controller weights
        ssm_path = os.path.join(save_directory, 'ssm_controller.pt')
        if os.path.exists(ssm_path):
            state_dict = torch.load(ssm_path, map_location='cpu')
            wrapper.ssm_controller.load_state_dict(state_dict)
        else:
            raise ValueError(f"SSM controller weights not found at {ssm_path}")

        return wrapper
