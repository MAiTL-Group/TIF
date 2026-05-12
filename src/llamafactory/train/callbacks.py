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

import json
import os
import signal
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from typing import TYPE_CHECKING, Any, Optional

import torch
import transformers
from peft import PeftModel
from transformers import PreTrainedModel, ProcessorMixin, TrainerCallback
from transformers.trainer_utils import PREFIX_CHECKPOINT_DIR, has_length
from transformers.utils import SAFE_WEIGHTS_NAME, WEIGHTS_NAME
from typing_extensions import override

from ..extras import logging
from ..extras.constants import TRAINER_LOG, V_HEAD_SAFE_WEIGHTS_NAME, V_HEAD_WEIGHTS_NAME
from ..extras.misc import get_peak_memory, is_env_enabled, use_ray
from ..extras.packages import is_safetensors_available


if is_safetensors_available():
    from safetensors import safe_open
    from safetensors.torch import save_file


if TYPE_CHECKING:
    from transformers import TrainerControl, TrainerState, TrainingArguments
    from trl import AutoModelForCausalLMWithValueHead

    from ..hparams import DataArguments, FinetuningArguments, GeneratingArguments, ModelArguments


logger = logging.get_logger(__name__)


def fix_valuehead_checkpoint(
    model: "AutoModelForCausalLMWithValueHead", output_dir: str, safe_serialization: bool
) -> None:
    r"""Fix the valuehead checkpoint files.

    The model is already unwrapped.

    There are three cases:
    1. full tuning without ds_zero3: state_dict = {"model.layers.*": ..., "v_head.summary.*": ...}
    2. lora tuning without ds_zero3: state_dict = {"v_head.summary.*": ...}
    3. under deepspeed zero3: state_dict = {"pretrained_model.model.layers.*": ..., "v_head.summary.*": ...}

    We assume `stage3_gather_16bit_weights_on_model_save=true`.
    """
    if not isinstance(model.pretrained_model, (PreTrainedModel, PeftModel)):
        return

    if safe_serialization:
        path_to_checkpoint = os.path.join(output_dir, SAFE_WEIGHTS_NAME)
        with safe_open(path_to_checkpoint, framework="pt", device="cpu") as f:
            state_dict: dict[str, torch.Tensor] = {key: f.get_tensor(key).clone() for key in f.keys()}
    else:
        path_to_checkpoint = os.path.join(output_dir, WEIGHTS_NAME)
        state_dict: dict[str, torch.Tensor] = torch.load(path_to_checkpoint, map_location="cpu", weights_only=True)

    os.remove(path_to_checkpoint)
    decoder_state_dict, v_head_state_dict = {}, {}
    for name, param in state_dict.items():
        if name.startswith("v_head."):
            v_head_state_dict[name] = param
        else:
            decoder_state_dict[name.replace("pretrained_model.", "", 1)] = param

    model.pretrained_model.save_pretrained(
        output_dir, state_dict=decoder_state_dict or None, safe_serialization=safe_serialization
    )

    if safe_serialization:
        save_file(v_head_state_dict, os.path.join(output_dir, V_HEAD_SAFE_WEIGHTS_NAME), metadata={"format": "pt"})
    else:
        torch.save(v_head_state_dict, os.path.join(output_dir, V_HEAD_WEIGHTS_NAME))

    logger.info_rank0(f"Value head model saved at: {output_dir}")


class FixValueHeadModelCallback(TrainerCallback):
    r"""A callback for fixing the checkpoint for valuehead models."""

    @override
    def on_save(self, args: "TrainingArguments", state: "TrainerState", control: "TrainerControl", **kwargs):
        if args.should_save:
            output_dir = os.path.join(args.output_dir, f"{PREFIX_CHECKPOINT_DIR}-{state.global_step}")
            fix_valuehead_checkpoint(
                model=kwargs.pop("model"), output_dir=output_dir, safe_serialization=args.save_safetensors
            )


class SaveProcessorCallback(TrainerCallback):
    r"""A callback for saving the processor."""

    def __init__(self, processor: "ProcessorMixin") -> None:
        self.processor = processor

    @override
    def on_save(self, args: "TrainingArguments", state: "TrainerState", control: "TrainerControl", **kwargs):
        if args.should_save:
            output_dir = os.path.join(args.output_dir, f"{PREFIX_CHECKPOINT_DIR}-{state.global_step}")
            self.processor.save_pretrained(output_dir)

    @override
    def on_train_end(self, args: "TrainingArguments", state: "TrainerState", control: "TrainerControl", **kwargs):
        if args.should_save:
            self.processor.save_pretrained(args.output_dir)


class SaveSSMCallback(TrainerCallback):
    r"""A callback for saving SSM model components properly."""

    def _unwrap_ssm_model(self, model):
        """Unwrap deepspeed/accelerate engines to find the actual SSMModelWrapper."""
        from ..model.ssm import SSMModelWrapper

        visited = set()
        while model is not None and id(model) not in visited:
            visited.add(id(model))
            if isinstance(model, SSMModelWrapper):
                return model
            if hasattr(model, "module"):
                model = getattr(model, "module")
                continue
            if hasattr(model, "model"):
                model = getattr(model, "model")
                continue
            if hasattr(model, "base_model"):
                model = getattr(model, "base_model")
                continue
            break

        return None

    def _save_ssm(self, model, output_dir: str, safe_serialization: bool, is_zero3: bool) -> None:
        """Save SSM components: LoRA adapter + SSM controller + config."""
        from ..model.ssm import SSMModelWrapper

        # Check if model is SSMModelWrapper (unwrap deepspeed/accelerate engines first)
        model = self._unwrap_ssm_model(model)
        if model is None:
            return

        # Save base model (LoRA adapter or full model)
        # CRITICAL: With DeepSpeed ZeRO-3, ALL ranks must participate in gathering.
        # Only rank 0 should write to disk.
        if hasattr(model.base_model, 'save_pretrained'):
            from peft import PeftModel

            if is_zero3:
                import deepspeed
                # Check if this is a PEFT model (LoRA) or full model
                if isinstance(model.base_model, PeftModel):
                    # LoRA: use PEFT-specific state dict gathering
                    from peft import get_peft_model_state_dict
                    state_dict = get_peft_model_state_dict(model.base_model)
                    # Only rank 0 saves
                    if not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0:
                        model.base_model.save_pretrained(
                            output_dir,
                            state_dict=state_dict,
                            safe_serialization=safe_serialization
                        )
                    # Barrier to ensure all ranks are synchronized after LoRA save
                    if torch.distributed.is_initialized():
                        torch.distributed.barrier()
                else:
                    # Full fine-tuning: ALL ranks must call save_pretrained for DeepSpeed ZeRO-3 synchronization
                    # DeepSpeed will handle gathering via stage3_gather_16bit_weights_on_model_save
                    # and only rank 0 will actually write files (handled internally)
                    model.base_model.save_pretrained(
                        output_dir,
                        safe_serialization=safe_serialization
                    )
                    # Barrier to ensure all ranks are synchronized after full model save
                    if torch.distributed.is_initialized():
                        torch.distributed.barrier()
            else:
                # Without ZeRO-3, save normally (only rank 0)
                if not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0:
                    model.base_model.save_pretrained(
                        output_dir,
                        safe_serialization=safe_serialization
                    )

        # Save SSM controller separately
        # IMPORTANT: Under DeepSpeed ZeRO-3, parameters are sharded across GPUs
        # We need to gather them before saving, using clone_tensors_for_torch_save
        ssm_path = os.path.join(output_dir, 'ssm_controller.pt')

        # Gather SSM controller parameters if using DeepSpeed ZeRO-3
        if is_zero3:
            import deepspeed
            # Get all parameters from SSM controller
            ssm_params = list(model.ssm_controller.parameters())
            # Gather parameters and clone them for safe saving
            # Reference: https://deepspeed.readthedocs.io/en/latest/model-checkpointing.html
            with deepspeed.zero.GatheredParameters(ssm_params, modifier_rank=0):
                # Clone the state dict to avoid issues with ZeRO-3 sharding
                state_dict = deepspeed.checkpoint.utils.clone_tensors_for_torch_save(
                    model.ssm_controller.state_dict()
                )
            # Save OUTSIDE the context manager, only on rank 0
            if not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0:
                torch.save(state_dict, ssm_path)
            # Barrier to ensure all ranks are synchronized after SSM controller save
            if torch.distributed.is_initialized():
                torch.distributed.barrier()
        else:
            # Without DeepSpeed, simply save the state dict
            state_dict = model.ssm_controller.state_dict()
            if not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0:
                torch.save(state_dict, ssm_path)

        # Save SSM config (only on rank 0)
        if not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0:
            ssm_config = {
                'd_model': model.ssm_controller.d_model,
                'm': model.ssm_controller.m,
                'low_rank': model.ssm_controller.low_rank,
                'use_gate': model.ssm_controller.use_gate,
                'parametrization': model.ssm_controller.parametrization,
                'lambda_smooth': model.ssm_lambda_smooth,
                'lambda_stab': model.ssm_lambda_stab,
                'target_radius': model.ssm_target_radius,
            }
            config_path = os.path.join(output_dir, 'ssm_config.json')
            with open(config_path, 'w') as f:
                json.dump(ssm_config, f, indent=2)

        # Final barrier to ensure all ranks complete all save operations before returning
        if is_zero3 and torch.distributed.is_initialized():
            torch.distributed.barrier()

        logger.info_rank0(f"SSM model saved at: {output_dir}")

    @override
    def on_save(self, args: "TrainingArguments", state: "TrainerState", control: "TrainerControl", **kwargs):
        from transformers.integrations import is_deepspeed_zero3_enabled

        is_zero3 = is_deepspeed_zero3_enabled()
        # Under ZeRO-3 we must let all ranks participate in parameter gathering to avoid deadlock,
        # even though only rank 0 will eventually write files.
        if not args.should_save and not is_zero3:
            return

        model = kwargs.pop("model")
        output_dir = os.path.join(args.output_dir, f"{PREFIX_CHECKPOINT_DIR}-{state.global_step}")
        self._save_ssm(model, output_dir, args.save_safetensors, is_zero3)

    @override
    def on_train_end(self, args: "TrainingArguments", state: "TrainerState", control: "TrainerControl", **kwargs):
        from transformers.integrations import is_deepspeed_zero3_enabled

        is_zero3 = is_deepspeed_zero3_enabled()
        if not args.should_save and not is_zero3:
            return

        model = kwargs.pop("model")
        self._save_ssm(model, args.output_dir, args.save_safetensors, is_zero3)


class SSMLoggingCallback(TrainerCallback):
    r"""A callback for logging SSM-specific metrics to WandB and SwanLab."""

    @override
    def on_log(self, args: "TrainingArguments", state: "TrainerState", control: "TrainerControl", **kwargs):
        if not args.should_save:
            return

        model = kwargs.get("model")
        if model is None:
            return

        # unwrap wrappers and find the object that carries SSM loss buffers
        def _unwrap_ssm(m):
            visited = set()
            while m is not None and id(m) not in visited:
                visited.add(id(m))
                if hasattr(m, "_ce_loss_sum"):
                    return m
                if hasattr(m, "module"):
                    m = getattr(m, "module")
                    continue
                if hasattr(m, "model"):
                    m = getattr(m, "model")
                    continue
                break
            return None

        model = _unwrap_ssm(model)
        if model is None:
            return

        # Get SSM losses (averaged over logging steps)
        ssm_logs = {}
        if model._loss_count > 0:
            # NOTE: We don't use all_reduce here to avoid hang in multi-GPU training
            # This means ssm/* metrics reflect rank 0 only, while train/loss is averaged across all GPUs
            # The values should be similar but may differ slightly
            def _reduce_sum(val: float) -> float:
                return val

            total_steps = _reduce_sum(float(model._loss_count))
            if total_steps > 0:
                ce_avg = _reduce_sum(model._ce_loss_sum) / total_steps
                ssm_logs["ssm/ce_loss"] = ce_avg

                smooth_avg = None
                if model._last_smooth_loss is not None:
                    smooth_avg = _reduce_sum(model._smooth_loss_sum) / total_steps
                    ssm_logs["ssm/smooth_loss"] = smooth_avg

                stab_avg = None
                if model._last_stab_loss is not None:
                    stab_avg = _reduce_sum(model._stab_loss_sum) / total_steps
                    ssm_logs["ssm/stab_loss"] = stab_avg

                # Total loss seen by backprop (should match train/loss)
                total_loss = ce_avg
                if smooth_avg is not None:
                    total_loss += model.ssm_lambda_smooth * smooth_avg
                if stab_avg is not None:
                    total_loss += model.ssm_lambda_stab * stab_avg
                ssm_logs["ssm/total_loss"] = total_loss

            # Reset accumulators after logging
            model._ce_loss_sum = 0.0
            model._smooth_loss_sum = 0.0
            model._stab_loss_sum = 0.0
            model._loss_count = 0

        if not ssm_logs:
            return

        # Log to WandB
        if "wandb" in args.report_to:
            try:
                import wandb
                if wandb.run is not None:
                    wandb.log(ssm_logs, step=state.global_step)
            except ImportError:
                pass

        # Log to SwanLab
        try:
            import swanlab
            run = swanlab.get_run()
            if run is not None:
                swanlab.log(ssm_logs, step=state.global_step)
        except (ImportError, Exception):
            pass


class SaveODECallback(TrainerCallback):
    r"""A callback for saving ODE model components properly."""

    def _unwrap_ode_model(self, model):
        from ..model.ode.wrapper import ODEModelWrapper

        visited = set()
        while model is not None and id(model) not in visited:
            visited.add(id(model))
            if isinstance(model, ODEModelWrapper):
                return model
            if hasattr(model, "module"):
                model = getattr(model, "module")
                continue
            if hasattr(model, "model"):
                model = getattr(model, "model")
                continue
            if hasattr(model, "base_model"):
                model = getattr(model, "base_model")
                continue
            break
        return None

    def _save_ode(self, model, output_dir: str, safe_serialization: bool, is_zero3: bool) -> None:
        """Save ODE components: base/adapter + ODE controller + config."""
        from ..model.ode.wrapper import ODEModelWrapper

        model = self._unwrap_ode_model(model)
        if model is None:
            return

        # Save base model (LoRA or full)
        if hasattr(model.base_model, "save_pretrained"):
            if is_zero3:
                import deepspeed
                # Handle PEFT adapters explicitly when sharded
                if isinstance(model.base_model, PeftModel):
                    from peft import get_peft_model_state_dict

                    state_dict = get_peft_model_state_dict(model.base_model)
                    if not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0:
                        model.base_model.save_pretrained(
                            output_dir,
                            state_dict=state_dict,
                            safe_serialization=safe_serialization,
                        )
                    if torch.distributed.is_initialized():
                        torch.distributed.barrier()
                else:
                    model.base_model.save_pretrained(output_dir, safe_serialization=safe_serialization)
                    if torch.distributed.is_initialized():
                        torch.distributed.barrier()
            else:
                if not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0:
                    model.base_model.save_pretrained(output_dir, safe_serialization=safe_serialization)

        # Save ODE controller separately
        ode_path = os.path.join(output_dir, "ode_controller.pt")
        if is_zero3:
            import deepspeed

            ode_params = list(model.ode_controller.parameters())
            with deepspeed.zero.GatheredParameters(ode_params, modifier_rank=0):
                state_dict = deepspeed.checkpoint.utils.clone_tensors_for_torch_save(
                    model.ode_controller.state_dict()
                )
            if not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0:
                torch.save(state_dict, ode_path)
            if torch.distributed.is_initialized():
                torch.distributed.barrier()
        else:
            if not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0:
                torch.save(model.ode_controller.state_dict(), ode_path)

        # Save ODE config (rank 0)
        if not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0:
            ode_config = {
                "d_model": model.ode_controller.d_model,
                "state_dim": model.ode_controller.state_dim,
                "hidden_dim": model.ode_controller.hidden_dim,
                "mlp_depth": model.ode_controller.mlp_depth,
                "gamma": model.ode_controller.gamma,
                "lambda_energy": model.lambda_energy,
                # Fixed gating scale used by the controller.
                # NOTE: This must match training-time value for correct inference.
                "alpha_0": float(getattr(model.ode_controller, "alpha_0", 1.0)),
                "solver": model.ode_controller.solver,
                "step_size": model.ode_controller.step_size,
                "num_steps": model.ode_controller.num_steps,
                "proj_zero_init": model.ode_controller.proj_zero_init,
            }
            with open(os.path.join(output_dir, "ode_config.json"), "w") as f:
                json.dump(ode_config, f, indent=2)

        # Final barrier to keep ranks in sync
        if is_zero3 and torch.distributed.is_initialized():
            torch.distributed.barrier()

        logger.info_rank0(f"ODE model saved at: {output_dir}")

    @override
    def on_save(self, args: "TrainingArguments", state: "TrainerState", control: "TrainerControl", **kwargs):
        from transformers.integrations import is_deepspeed_zero3_enabled

        is_zero3 = is_deepspeed_zero3_enabled()
        if not args.should_save and not is_zero3:
            return
        model = kwargs.pop("model")
        output_dir = os.path.join(args.output_dir, f"{PREFIX_CHECKPOINT_DIR}-{state.global_step}")
        self._save_ode(model, output_dir, args.save_safetensors, is_zero3)

    @override
    def on_train_end(self, args: "TrainingArguments", state: "TrainerState", control: "TrainerControl", **kwargs):
        from transformers.integrations import is_deepspeed_zero3_enabled

        is_zero3 = is_deepspeed_zero3_enabled()
        # Under ZeRO-3 we must let all ranks participate in parameter gathering to avoid deadlock,
        # even though only rank 0 will eventually write files.
        if not args.should_save and not is_zero3:
            return

        model = kwargs.pop("model")
        self._save_ode(model, args.output_dir, args.save_safetensors, is_zero3)


class ODELoggingCallback(TrainerCallback):
    r"""A callback for logging ODE-specific metrics."""

    @override
    def on_log(self, args: "TrainingArguments", state: "TrainerState", control: "TrainerControl", **kwargs):
        if not args.should_save:
            return
        model = kwargs.get("model")
        if model is None:
            return

        def _unwrap_ode(m):
            visited = set()
            from ..model.ode.wrapper import ODEModelWrapper
            while m is not None and id(m) not in visited:
                visited.add(id(m))
                if isinstance(m, ODEModelWrapper):
                    return m
                if hasattr(m, "module"):
                    m = getattr(m, "module")
                    continue
                if hasattr(m, "model"):
                    m = getattr(m, "model")
                    continue
                if hasattr(m, "base_model"):
                    m = getattr(m, "base_model")
                    continue
                break
            return None

        model = _unwrap_ode(model)
        if model is None:
            return

        if model._loss_count > 0:
            ce_avg = model._ce_loss_sum / model._loss_count
            logs = {
                "ode/ce_loss": ce_avg,
            }

            # Log alpha statistics
            if model._alpha_count > 0:
                alpha_avg = model._alpha_sum / model._alpha_count
                logs["ode/alpha_mean"] = alpha_avg
                model._alpha_sum = 0.0
                model._alpha_count = 0

            # Log entropy statistics (H_t)
            if model._entropy_count > 0:
                entropy_avg = model._entropy_sum / model._entropy_count
                logs["ode/entropy_mean"] = entropy_avg
                model._entropy_sum = 0.0
                model._entropy_count = 0

            # Capacity/demand removed; capacity kept as ones for compatibility

            # NEW: Multiplicative gating metrics
            # H_t: full-vocab entropy (demand)
            if model._H_t_count > 0:
                H_t_avg = model._H_t_sum / model._H_t_count
                logs["ode/H_t_mean"] = H_t_avg
                model._H_t_sum = 0.0
                model._H_t_count = 0

            # H_t max (only answer tokens)
            if model._H_t_max_count > 0:
                H_t_max_avg = model._H_t_max_sum / model._H_t_max_count
                logs["ode/H_t_max"] = H_t_max_avg
                model._H_t_max_sum = 0.0
                model._H_t_max_count = 0

            # H_t min (only answer tokens)
            if model._H_t_min_count > 0:
                H_t_min_avg = model._H_t_min_sum / model._H_t_min_count
                logs["ode/H_t_min"] = H_t_min_avg
                model._H_t_min_sum = 0.0
                model._H_t_min_count = 0

            # C_t: capacity (supply)
            if model._C_t_count > 0:
                C_t_avg = model._C_t_sum / model._C_t_count
                logs["ode/C_t_mean"] = C_t_avg
                model._C_t_sum = 0.0
                model._C_t_count = 0

            # Learnable parameter λ (capacity scaling)
            if model._lambda_capacity_count > 0:
                lambda_avg = model._lambda_capacity_sum / model._lambda_capacity_count
                logs["ode/lambda_capacity"] = lambda_avg
                model._lambda_capacity_sum = 0.0
                model._lambda_capacity_count = 0

            # Log alpha_0 (fixed hyperparameter)
            logs["ode/alpha_0"] = model.ode_controller.alpha_0

            # Log state norm statistics (||s_t||_2)
            if model._s_norm_count > 0:
                s_norm_avg = model._s_norm_sum / model._s_norm_count
                logs["ode/s_norm_mean"] = s_norm_avg
                model._s_norm_sum = 0.0
                model._s_norm_count = 0

            # Log hidden state norms (||h_t||_2)
            if model._h_norm_count > 0:
                h_norm_avg = model._h_norm_sum / model._h_norm_count
                logs["ode/h_norm_mean"] = h_norm_avg
                model._h_norm_sum = 0.0
                model._h_norm_count = 0

            # Log enhanced hidden state norms (||h_tilde||_2)
            if model._h_tilde_norm_count > 0:
                h_tilde_norm_avg = model._h_tilde_norm_sum / model._h_tilde_norm_count
                logs["ode/h_tilde_norm_mean"] = h_tilde_norm_avg
                model._h_tilde_norm_sum = 0.0
                model._h_tilde_norm_count = 0

            # Log delta_h norms
            if model._delta_h_norm_count > 0:
                delta_h_norm_avg = model._delta_h_norm_sum / model._delta_h_norm_count
                logs["ode/delta_h_norm_mean"] = delta_h_norm_avg
                model._delta_h_norm_sum = 0.0
                model._delta_h_norm_count = 0

            # Log alpha * delta_h norms (actual perturbation)
            if model._alpha_delta_h_norm_count > 0:
                alpha_delta_h_norm_avg = model._alpha_delta_h_norm_sum / model._alpha_delta_h_norm_count
                logs["ode/alpha_delta_h_norm_mean"] = alpha_delta_h_norm_avg
                model._alpha_delta_h_norm_sum = 0.0
                model._alpha_delta_h_norm_count = 0

            # Log injection norm (same as alpha*delta_h with relative scaling)
            if model._injection_norm_count > 0:
                injection_norm_avg = model._injection_norm_sum / model._injection_norm_count
                logs["ode/injection_norm_mean"] = injection_norm_avg
                model._injection_norm_sum = 0.0
                model._injection_norm_count = 0

            # NOTE: alpha_0 removed in Demand-Gated FiLM (alpha is now dynamic)

            # Log auxiliary loss statistics
            if model._aux_loss_count > 0:
                aux_loss_avg = model._aux_loss_sum / model._aux_loss_count
                logs["ode/aux_loss"] = aux_loss_avg
                model._aux_loss_sum = 0.0
                model._aux_loss_count = 0

            # Log auxiliary loss components (high-entropy band-pass + low-entropy suppression)
            if model._aux_loss_high_count > 0:
                aux_loss_high_avg = model._aux_loss_high_sum / model._aux_loss_high_count
                logs["ode/aux_loss_high"] = aux_loss_high_avg
                model._aux_loss_high_sum = 0.0
                model._aux_loss_high_count = 0

            if model._aux_loss_low_count > 0:
                aux_loss_low_avg = model._aux_loss_low_sum / model._aux_loss_low_count
                logs["ode/aux_loss_low"] = aux_loss_low_avg
                model._aux_loss_low_sum = 0.0
                model._aux_loss_low_count = 0

            # Log usefulness loss
            if model._use_loss_count > 0:
                use_loss_avg = model._use_loss_sum / model._use_loss_count
                logs["ode/use_loss"] = use_loss_avg
                model._use_loss_sum = 0.0
                model._use_loss_count = 0

            # Log injection amplitude statistics
            if model._rho_count > 0:
                rho_avg = model._rho_sum / model._rho_count
                logs["ode/rho_mean"] = rho_avg
                model._rho_sum = 0.0
                model._rho_count = 0

            # Log high-entropy ratio (percentage of tokens classified as high-entropy)
            if model._high_entropy_ratio_count > 0:
                high_entropy_ratio_avg = model._high_entropy_ratio_sum / model._high_entropy_ratio_count
                logs["ode/high_entropy_ratio"] = high_entropy_ratio_avg
                model._high_entropy_ratio_sum = 0.0
                model._high_entropy_ratio_count = 0

            # Log low-entropy ratio (percentage of answer tokens with low entropy - used for usefulness loss)
            if model._low_entropy_ratio_count > 0:
                low_entropy_ratio_avg = model._low_entropy_ratio_sum / model._low_entropy_ratio_count
                logs["ode/low_entropy_ratio"] = low_entropy_ratio_avg
                model._low_entropy_ratio_sum = 0.0
                model._low_entropy_ratio_count = 0

            # Log entropy quantile threshold (80th percentile)
            if model._q_80_count > 0:
                q_80_avg = model._q_80_sum / model._q_80_count
                logs["ode/q_80_mean"] = q_80_avg
                model._q_80_sum = 0.0
                model._q_80_count = 0

            # Log compliance ratios
            if model._high_entropy_compliant_ratio_count > 0:
                high_entropy_compliant_ratio_avg = model._high_entropy_compliant_ratio_sum / model._high_entropy_compliant_ratio_count
                logs["ode/high_entropy_compliant_ratio"] = high_entropy_compliant_ratio_avg
                model._high_entropy_compliant_ratio_sum = 0.0
                model._high_entropy_compliant_ratio_count = 0

            if model._low_entropy_compliant_ratio_count > 0:
                low_entropy_compliant_ratio_avg = model._low_entropy_compliant_ratio_sum / model._low_entropy_compliant_ratio_count
                logs["ode/low_entropy_compliant_ratio"] = low_entropy_compliant_ratio_avg
                model._low_entropy_compliant_ratio_sum = 0.0
                model._low_entropy_compliant_ratio_count = 0

            # Log usefulness improvement ratio
            if model._use_improved_ratio_count > 0:
                use_improved_ratio_avg = model._use_improved_ratio_sum / model._use_improved_ratio_count
                logs["ode/use_improved_ratio"] = use_improved_ratio_avg
                model._use_improved_ratio_sum = 0.0
                model._use_improved_ratio_count = 0

            # Log ODE parameter gradients (averaged over logging steps)
            if model._grad_count > 0:
                grad_U_h_avg = model._grad_U_h_sum / model._grad_count
                grad_proj_avg = model._grad_proj_sum / model._grad_count
                grad_g_theta_avg = model._grad_g_theta_sum / model._grad_count
                grad_g_theta_max = model._grad_g_theta_max_sum / model._grad_count

                logs["ode/grad_norm_U_h"] = grad_U_h_avg
                logs["ode/grad_norm_proj"] = grad_proj_avg
                logs["ode/grad_norm_g_theta_avg"] = grad_g_theta_avg
                logs["ode/grad_norm_g_theta_max"] = grad_g_theta_max

                # Reset gradient accumulators
                model._grad_U_h_sum = 0.0
                model._grad_proj_sum = 0.0
                model._grad_g_theta_sum = 0.0
                model._grad_g_theta_max_sum = 0.0
                model._grad_count = 0

            model._ce_loss_sum = 0.0
            model._loss_count = 0

            if "wandb" in args.report_to:
                try:
                    import wandb
                    if wandb.run is not None:
                        wandb.log(logs, step=state.global_step)
                except ImportError:
                    pass

            try:
                import swanlab
                run = swanlab.get_run()
                if run is not None:
                    swanlab.log(logs, step=state.global_step)
            except (ImportError, Exception):
                pass


class PissaConvertCallback(TrainerCallback):
    r"""A callback for converting the PiSSA adapter to a normal one."""

    @override
    def on_train_begin(self, args: "TrainingArguments", state: "TrainerState", control: "TrainerControl", **kwargs):
        if args.should_save:
            model = kwargs.pop("model")
            pissa_init_dir = os.path.join(args.output_dir, "pissa_init")
            logger.info_rank0(f"Initial PiSSA adapter will be saved at: {pissa_init_dir}.")
            if isinstance(model, PeftModel):
                init_lora_weights = getattr(model.peft_config["default"], "init_lora_weights")
                setattr(model.peft_config["default"], "init_lora_weights", True)
                model.save_pretrained(pissa_init_dir, safe_serialization=args.save_safetensors)
                setattr(model.peft_config["default"], "init_lora_weights", init_lora_weights)

    @override
    def on_train_end(self, args: "TrainingArguments", state: "TrainerState", control: "TrainerControl", **kwargs):
        if args.should_save:
            model = kwargs.pop("model")
            pissa_init_dir = os.path.join(args.output_dir, "pissa_init")
            pissa_backup_dir = os.path.join(args.output_dir, "pissa_backup")
            pissa_convert_dir = os.path.join(args.output_dir, "pissa_converted")
            logger.info_rank0(f"Converted PiSSA adapter will be saved at: {pissa_convert_dir}.")
            # 1. save a pissa backup with init_lora_weights: True
            # 2. save a converted lora with init_lora_weights: pissa
            # 3. load the pissa backup with init_lora_weights: True
            # 4. delete the initial adapter and change init_lora_weights to pissa
            if isinstance(model, PeftModel):
                init_lora_weights = getattr(model.peft_config["default"], "init_lora_weights")
                setattr(model.peft_config["default"], "init_lora_weights", True)
                model.save_pretrained(pissa_backup_dir, safe_serialization=args.save_safetensors)
                setattr(model.peft_config["default"], "init_lora_weights", init_lora_weights)
                model.save_pretrained(
                    pissa_convert_dir,
                    safe_serialization=args.save_safetensors,
                    path_initial_model_for_weight_conversion=pissa_init_dir,
                )
                model.load_adapter(pissa_backup_dir, "default", is_trainable=True)
                model.set_adapter("default")
                setattr(model.peft_config["default"], "init_lora_weights", init_lora_weights)


class LogCallback(TrainerCallback):
    r"""A callback for logging training and evaluation status."""

    def __init__(self) -> None:
        # Progress
        self.start_time = 0
        self.cur_steps = 0
        self.max_steps = 0
        self.elapsed_time = ""
        self.remaining_time = ""
        self.thread_pool: Optional[ThreadPoolExecutor] = None
        # Status
        self.aborted = False
        self.do_train = False
        # Web UI
        self.webui_mode = is_env_enabled("LLAMABOARD_ENABLED")
        if self.webui_mode and not use_ray():
            signal.signal(signal.SIGABRT, self._set_abort)
            self.logger_handler = logging.LoggerHandler(os.getenv("LLAMABOARD_WORKDIR"))
            logging.add_handler(self.logger_handler)
            transformers.logging.add_handler(self.logger_handler)

    def _set_abort(self, signum, frame) -> None:
        self.aborted = True

    def _reset(self, max_steps: int = 0) -> None:
        self.start_time = time.time()
        self.cur_steps = 0
        self.max_steps = max_steps
        self.elapsed_time = ""
        self.remaining_time = ""

    def _timing(self, cur_steps: int) -> None:
        cur_time = time.time()
        elapsed_time = cur_time - self.start_time
        avg_time_per_step = elapsed_time / cur_steps if cur_steps != 0 else 0
        remaining_time = (self.max_steps - cur_steps) * avg_time_per_step
        self.cur_steps = cur_steps
        self.elapsed_time = str(timedelta(seconds=int(elapsed_time)))
        self.remaining_time = str(timedelta(seconds=int(remaining_time)))

    def _write_log(self, output_dir: str, logs: dict[str, Any]) -> None:
        with open(os.path.join(output_dir, TRAINER_LOG), "a", encoding="utf-8") as f:
            f.write(json.dumps(logs) + "\n")

    def _create_thread_pool(self, output_dir: str) -> None:
        os.makedirs(output_dir, exist_ok=True)
        self.thread_pool = ThreadPoolExecutor(max_workers=1)

    def _close_thread_pool(self) -> None:
        if self.thread_pool is not None:
            self.thread_pool.shutdown(wait=True)
            self.thread_pool = None

    @override
    def on_init_end(self, args: "TrainingArguments", state: "TrainerState", control: "TrainerControl", **kwargs):
        if (
            args.should_save
            and os.path.exists(os.path.join(args.output_dir, TRAINER_LOG))
            and args.overwrite_output_dir
        ):
            logger.warning_rank0_once("Previous trainer log in this folder will be deleted.")
            os.remove(os.path.join(args.output_dir, TRAINER_LOG))

    @override
    def on_train_begin(self, args: "TrainingArguments", state: "TrainerState", control: "TrainerControl", **kwargs):
        if args.should_save:
            self.do_train = True
            self._reset(max_steps=state.max_steps)
            self._create_thread_pool(output_dir=args.output_dir)

    @override
    def on_train_end(self, args: "TrainingArguments", state: "TrainerState", control: "TrainerControl", **kwargs):
        self._close_thread_pool()

    @override
    def on_substep_end(self, args: "TrainingArguments", state: "TrainerState", control: "TrainerControl", **kwargs):
        if self.aborted:
            control.should_epoch_stop = True
            control.should_training_stop = True

    @override
    def on_step_end(self, args: "TrainingArguments", state: "TrainerState", control: "TrainerControl", **kwargs):
        if self.aborted:
            control.should_epoch_stop = True
            control.should_training_stop = True

    @override
    def on_evaluate(self, args: "TrainingArguments", state: "TrainerState", control: "TrainerControl", **kwargs):
        if not self.do_train:
            self._close_thread_pool()

    @override
    def on_predict(self, args: "TrainingArguments", state: "TrainerState", control: "TrainerControl", **kwargs):
        if not self.do_train:
            self._close_thread_pool()

    @override
    def on_log(self, args: "TrainingArguments", state: "TrainerState", control: "TrainerControl", **kwargs):
        if not args.should_save:
            return

        self._timing(cur_steps=state.global_step)
        logs = dict(
            current_steps=self.cur_steps,
            total_steps=self.max_steps,
            loss=state.log_history[-1].get("loss"),
            eval_loss=state.log_history[-1].get("eval_loss"),
            predict_loss=state.log_history[-1].get("predict_loss"),
            reward=state.log_history[-1].get("reward"),
            accuracy=state.log_history[-1].get("rewards/accuracies"),
            lr=state.log_history[-1].get("learning_rate"),
            epoch=state.log_history[-1].get("epoch"),
            percentage=round(self.cur_steps / self.max_steps * 100, 2) if self.max_steps != 0 else 100,
            elapsed_time=self.elapsed_time,
            remaining_time=self.remaining_time,
        )
        if state.num_input_tokens_seen:
            logs["throughput"] = round(state.num_input_tokens_seen / (time.time() - self.start_time), 2)
            logs["total_tokens"] = state.num_input_tokens_seen

        if is_env_enabled("RECORD_VRAM"):
            vram_allocated, vram_reserved = get_peak_memory()
            logs["vram_allocated"] = round(vram_allocated / (1024**3), 2)
            logs["vram_reserved"] = round(vram_reserved / (1024**3), 2)

        logs = {k: v for k, v in logs.items() if v is not None}
        if self.webui_mode and all(key in logs for key in ("loss", "lr", "epoch")):
            log_str = f"'loss': {logs['loss']:.4f}, 'learning_rate': {logs['lr']:2.4e}, 'epoch': {logs['epoch']:.2f}"
            for extra_key in ("reward", "accuracy", "throughput"):
                if logs.get(extra_key):
                    log_str += f", '{extra_key}': {logs[extra_key]:.2f}"

            logger.info_rank0("{" + log_str + "}")

        if self.thread_pool is not None:
            self.thread_pool.submit(self._write_log, args.output_dir, logs)

    @override
    def on_prediction_step(
        self, args: "TrainingArguments", state: "TrainerState", control: "TrainerControl", **kwargs
    ):
        if self.do_train:
            return

        if self.aborted:
            sys.exit(0)

        if not args.should_save:
            return

        eval_dataloader = kwargs.pop("eval_dataloader", None)
        if has_length(eval_dataloader):
            if self.max_steps == 0:
                self._reset(max_steps=len(eval_dataloader))
                self._create_thread_pool(output_dir=args.output_dir)

            self._timing(cur_steps=self.cur_steps + 1)
            if self.cur_steps % 5 == 0 and self.thread_pool is not None:
                logs = dict(
                    current_steps=self.cur_steps,
                    total_steps=self.max_steps,
                    percentage=round(self.cur_steps / self.max_steps * 100, 2) if self.max_steps != 0 else 100,
                    elapsed_time=self.elapsed_time,
                    remaining_time=self.remaining_time,
                )
                self.thread_pool.submit(self._write_log, args.output_dir, logs)


class ReporterCallback(TrainerCallback):
    r"""A callback for reporting training status to external logger."""

    def __init__(
        self,
        model_args: "ModelArguments",
        data_args: "DataArguments",
        finetuning_args: "FinetuningArguments",
        generating_args: "GeneratingArguments",
    ) -> None:
        self.model_args = model_args
        self.data_args = data_args
        self.finetuning_args = finetuning_args
        self.generating_args = generating_args
        os.environ["WANDB_PROJECT"] = os.getenv("WANDB_PROJECT", "llamafactory")

    @override
    def on_train_begin(self, args: "TrainingArguments", state: "TrainerState", control: "TrainerControl", **kwargs):
        if not state.is_world_process_zero:
            return

        if "wandb" in args.report_to:
            import wandb

            wandb.config.update(
                {
                    "model_args": self.model_args.to_dict(),
                    "data_args": self.data_args.to_dict(),
                    "finetuning_args": self.finetuning_args.to_dict(),
                    "generating_args": self.generating_args.to_dict(),
                }
            )

        if self.finetuning_args.use_swanlab:
            import swanlab  # type: ignore

            swanlab.config.update(
                {
                    "model_args": self.model_args.to_dict(),
                    "data_args": self.data_args.to_dict(),
                    "finetuning_args": self.finetuning_args.to_dict(),
                    "generating_args": self.generating_args.to_dict(),
                }
            )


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
        """Freeze base model parameters safely (ZeRO-3 compatible)."""
        unwrapped_model = model.module if hasattr(model, "module") else model

        if not hasattr(unwrapped_model, "base_model"):
            if verbose:
                logger.info_rank0(
                    "[Progressive Unfreezing] Warning: Model doesn't have base_model attribute. "
                    "This callback is designed for ODEModelWrapper/SSMModelWrapper."
                )
            return

        base_model = unwrapped_model.base_model

        for name, param in base_model.named_parameters():
            param.requires_grad = False

        if verbose:
            frozen_count = sum(1 for p in base_model.parameters() if not p.requires_grad)
            total_count = sum(1 for _ in base_model.parameters())
            logger.info_rank0(f"[Progressive Unfreezing] Frozen {frozen_count}/{total_count} base model parameters")

    def _unfreeze_base_model_safe(self, model, verbose: bool = True):
        """Unfreeze base model parameters safely (ZeRO-3 compatible)."""
        unwrapped_model = model.module if hasattr(model, "module") else model

        if not hasattr(unwrapped_model, "base_model"):
            return

        base_model = unwrapped_model.base_model

        for param in base_model.parameters():
            param.requires_grad = True

        if verbose:
            trainable_count = sum(1 for p in base_model.parameters() if p.requires_grad)
            total_count = sum(1 for _ in base_model.parameters())
            logger.info_rank0(f"[Progressive Unfreezing] Unfrozen {trainable_count}/{total_count} base model parameters")

    def _scale_learning_rate(self, optimizer, scale: float, verbose: bool = True):
        """Scale learning rate for all parameter groups."""
        for param_group in optimizer.param_groups:
            old_lr = param_group["lr"]
            param_group["lr"] = old_lr * scale
            if verbose:
                logger.info_rank0(f"[Progressive Unfreezing] Scaled LR: {old_lr:.2e} -> {param_group['lr']:.2e}")

    @override
    def on_train_begin(self, args: "TrainingArguments", state: "TrainerState", control: "TrainerControl", model=None, **kwargs):
        """Freeze base model at training start."""
        if model is not None:
            if self.verbose:
                logger.info_rank0("\n" + "=" * 80)
                logger.info_rank0("[Progressive Unfreezing] Stage 1: Training ODE/SSM only (base model frozen)")
                if self.unfreeze_at_step is not None:
                    logger.info_rank0(f"[Progressive Unfreezing] Will unfreeze at step {self.unfreeze_at_step}")
                else:
                    logger.info_rank0(f"[Progressive Unfreezing] Will unfreeze at epoch {self.unfreeze_at_epoch}")
                logger.info_rank0("=" * 80 + "\n")

            self._freeze_base_model_safe(model, verbose=self.verbose)

        return control

    @override
    def on_step_end(self, args: "TrainingArguments", state: "TrainerState", control: "TrainerControl", model=None, optimizer=None, **kwargs):
        """Check if we should unfreeze at this step."""
        if self.has_unfrozen:
            return control

        if self.unfreeze_at_step is not None and state.global_step >= self.unfreeze_at_step:
            self._perform_unfreezing(model, optimizer, state)

        return control

    @override
    def on_epoch_end(self, args: "TrainingArguments", state: "TrainerState", control: "TrainerControl", model=None, optimizer=None, **kwargs):
        """Check if we should unfreeze at this epoch."""
        if self.has_unfrozen:
            return control

        if self.unfreeze_at_step is None and self.unfreeze_at_epoch is not None:
            if state.epoch >= self.unfreeze_at_epoch:
                self._perform_unfreezing(model, optimizer, state)

        return control

    def _perform_unfreezing(self, model, optimizer, state: "TrainerState"):
        """Perform the unfreezing operation."""
        if self.verbose:
            logger.info_rank0("\n" + "=" * 80)
            logger.info_rank0(f"[Progressive Unfreezing] Stage 2: Unfreezing base model")
            logger.info_rank0(f"[Progressive Unfreezing] Current step: {state.global_step}, epoch: {state.epoch:.2f}")
            logger.info_rank0("=" * 80 + "\n")

        if model is not None:
            self._unfreeze_base_model_safe(model, verbose=self.verbose)

        if optimizer is not None and self.lr_scale_after_unfreeze != 1.0:
            self._scale_learning_rate(optimizer, self.lr_scale_after_unfreeze, verbose=self.verbose)

        self.has_unfrozen = True

        if self.verbose:
            logger.info_rank0("\n[Progressive Unfreezing] ✓ Unfreezing complete. All parameters now trainable.\n")
