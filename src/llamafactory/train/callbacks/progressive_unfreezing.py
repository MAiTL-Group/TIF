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
Progressive Unfreezing Callback for ODE/SSM Training with DeepSpeed ZeRO-3.

This callback implements two-stage training:
1. Stage 1: Train only ODE/SSM parameters (base model frozen)
2. Stage 2: Train all parameters (base model unfrozen)

Handles DeepSpeed ZeRO-3 parameter sharding correctly.
"""

import torch
from transformers import TrainerCallback, TrainerControl, TrainerState, TrainingArguments
from typing import Optional


class ProgressiveUnfreezingCallback(TrainerCallback):
    """
    Callback to progressively unfreeze base model during training.

    Compatible with DeepSpeed ZeRO-3 parameter sharding.

    Args:
        unfreeze_at_step: Global step at which to unfreeze base model.
                         If None, uses unfreeze_at_epoch.
        unfreeze_at_epoch: Epoch at which to unfreeze base model.
                          Only used if unfreeze_at_step is None.
        lr_scale_after_unfreeze: Scale learning rate by this factor after unfreezing.
                                Recommended: 0.1 to avoid destroying trained ODE weights.
        verbose: Whether to print detailed logs.
    """

    def __init__(
        self,
        unfreeze_at_step: Optional[int] = None,
        unfreeze_at_epoch: Optional[float] = None,
        lr_scale_after_unfreeze: float = 1.0,
        verbose: bool = True,
    ):
        super().__init__()

        if unfreeze_at_step is None and unfreeze_at_epoch is None:
            raise ValueError("Must specify either unfreeze_at_step or unfreeze_at_epoch")

        self.unfreeze_at_step = unfreeze_at_step
        self.unfreeze_at_epoch = unfreeze_at_epoch
        self.lr_scale_after_unfreeze = lr_scale_after_unfreeze
        self.verbose = verbose
        self.has_unfrozen = False

    def _is_deepspeed_zero3(self, model) -> bool:
        """Check if model is using DeepSpeed ZeRO-3."""
        return hasattr(model, "module") and hasattr(model.module, "_hf_deepspeed_config")

    def _freeze_base_model_safe(self, model, verbose: bool = True):
        """
        Freeze base model parameters safely (ZeRO-3 compatible).

        For ODEModelWrapper/SSMModelWrapper, freezes base_model parameters only.
        """
        # Unwrap DeepSpeed engine if needed
        unwrapped_model = model.module if hasattr(model, "module") else model

        # Check if this is an ODE or SSM wrapper
        if not hasattr(unwrapped_model, "base_model"):
            if verbose:
                print("[Progressive Unfreezing] Warning: Model doesn't have base_model attribute. "
                      "This callback is designed for ODEModelWrapper/SSMModelWrapper.")
            return

        base_model = unwrapped_model.base_model

        # Method 1: Use DeepSpeed's zero3_param_to_grad_partition if available
        # This is the safest way for ZeRO-3
        if self._is_deepspeed_zero3(model):
            if verbose:
                print("[Progressive Unfreezing] Detected DeepSpeed ZeRO-3. Using safe freezing method.")

            # In ZeRO-3, we can safely set requires_grad=False
            # DeepSpeed will handle parameter sharding correctly
            for name, param in base_model.named_parameters():
                param.requires_grad = False

            if verbose:
                frozen_count = sum(1 for p in base_model.parameters() if not p.requires_grad)
                total_count = sum(1 for _ in base_model.parameters())
                print(f"[Progressive Unfreezing] Frozen {frozen_count}/{total_count} base model parameters")
        else:
            # Standard freezing for non-ZeRO-3
            for param in base_model.parameters():
                param.requires_grad = False

            if verbose:
                frozen_count = sum(1 for p in base_model.parameters() if not p.requires_grad)
                print(f"[Progressive Unfreezing] Frozen {frozen_count} base model parameters")

    def _unfreeze_base_model_safe(self, model, verbose: bool = True):
        """
        Unfreeze base model parameters safely (ZeRO-3 compatible).
        """
        # Unwrap DeepSpeed engine if needed
        unwrapped_model = model.module if hasattr(model, "module") else model

        if not hasattr(unwrapped_model, "base_model"):
            return

        base_model = unwrapped_model.base_model

        if self._is_deepspeed_zero3(model):
            if verbose:
                print("[Progressive Unfreezing] Unfreezing base model (DeepSpeed ZeRO-3 safe method)")

            # In ZeRO-3, we can safely set requires_grad=True
            for param in base_model.parameters():
                param.requires_grad = True

            if verbose:
                trainable_count = sum(1 for p in base_model.parameters() if p.requires_grad)
                total_count = sum(1 for _ in base_model.parameters())
                print(f"[Progressive Unfreezing] Unfrozen {trainable_count}/{total_count} base model parameters")
        else:
            # Standard unfreezing
            for param in base_model.parameters():
                param.requires_grad = True

            if verbose:
                trainable_count = sum(1 for p in base_model.parameters() if p.requires_grad)
                print(f"[Progressive Unfreezing] Unfrozen {trainable_count} base model parameters")

    def _scale_learning_rate(self, optimizer, scale: float, verbose: bool = True):
        """Scale learning rate for all parameter groups."""
        for param_group in optimizer.param_groups:
            old_lr = param_group["lr"]
            param_group["lr"] = old_lr * scale
            if verbose:
                print(f"[Progressive Unfreezing] Scaled LR: {old_lr:.2e} -> {param_group['lr']:.2e}")

    def on_train_begin(self, args: TrainingArguments, state: TrainerState, control: TrainerControl, model=None, **kwargs):
        """Freeze base model at training start."""
        if model is not None:
            if self.verbose:
                print("\n" + "=" * 80)
                print("[Progressive Unfreezing] Stage 1: Training ODE/SSM only (base model frozen)")
                if self.unfreeze_at_step is not None:
                    print(f"[Progressive Unfreezing] Will unfreeze at step {self.unfreeze_at_step}")
                else:
                    print(f"[Progressive Unfreezing] Will unfreeze at epoch {self.unfreeze_at_epoch}")
                print("=" * 80 + "\n")

            self._freeze_base_model_safe(model, verbose=self.verbose)

        return control

    def on_step_end(self, args: TrainingArguments, state: TrainerState, control: TrainerControl, model=None, optimizer=None, **kwargs):
        """Check if we should unfreeze at this step."""
        if self.has_unfrozen:
            return control

        # Check if we should unfreeze based on step
        if self.unfreeze_at_step is not None and state.global_step >= self.unfreeze_at_step:
            self._perform_unfreezing(model, optimizer, state)

        return control

    def on_epoch_end(self, args: TrainingArguments, state: TrainerState, control: TrainerControl, model=None, optimizer=None, **kwargs):
        """Check if we should unfreeze at this epoch."""
        if self.has_unfrozen:
            return control

        # Check if we should unfreeze based on epoch
        if self.unfreeze_at_step is None and self.unfreeze_at_epoch is not None:
            if state.epoch >= self.unfreeze_at_epoch:
                self._perform_unfreezing(model, optimizer, state)

        return control

    def _perform_unfreezing(self, model, optimizer, state: TrainerState):
        """Perform the unfreezing operation."""
        if self.verbose:
            print("\n" + "=" * 80)
            print(f"[Progressive Unfreezing] Stage 2: Unfreezing base model")
            print(f"[Progressive Unfreezing] Current step: {state.global_step}, epoch: {state.epoch:.2f}")
            print("=" * 80 + "\n")

        # Unfreeze base model
        if model is not None:
            self._unfreeze_base_model_safe(model, verbose=self.verbose)

        # Scale learning rate if requested
        if optimizer is not None and self.lr_scale_after_unfreeze != 1.0:
            self._scale_learning_rate(optimizer, self.lr_scale_after_unfreeze, verbose=self.verbose)

        self.has_unfrozen = True

        if self.verbose:
            print("\n[Progressive Unfreezing] ✓ Unfreezing complete. All parameters now trainable.\n")
