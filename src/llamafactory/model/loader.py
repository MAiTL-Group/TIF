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

import os
from typing import TYPE_CHECKING, Any, Optional, TypedDict

import torch
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoModelForImageTextToText,
    AutoModelForSeq2SeqLM,
    AutoModelForTextToWaveform,
    AutoModelForVision2Seq,
    AutoProcessor,
    AutoTokenizer,
)
from trl import AutoModelForCausalLMWithValueHead

from ..extras import logging
from ..extras.misc import count_parameters, skip_check_imports, try_download_model_from_other_hub
from .adapter import init_adapter
from .model_utils.ktransformers import load_kt_pretrained_model
from .model_utils.liger_kernel import apply_liger_kernel
from .model_utils.misc import register_autoclass
from .model_utils.mod import convert_pretrained_model_to_mod, load_mod_pretrained_model
from .model_utils.unsloth import load_unsloth_pretrained_model
from .model_utils.valuehead import load_valuehead_params
from .patcher import patch_config, patch_model, patch_processor, patch_tokenizer, patch_valuehead_model
from .ssm import SSMModelWrapper


if TYPE_CHECKING:
    from transformers import PretrainedConfig, PreTrainedModel, PreTrainedTokenizer, ProcessorMixin

    from ..hparams import FinetuningArguments, ModelArguments


logger = logging.get_logger(__name__)


class TokenizerModule(TypedDict):
    tokenizer: "PreTrainedTokenizer"
    processor: Optional["ProcessorMixin"]


def _has_ode_checkpoint(directory: str) -> bool:
    return os.path.exists(os.path.join(directory, "ode_config.json")) and os.path.exists(
        os.path.join(directory, "ode_controller.pt")
    )


def _get_ode_checkpoint_dir(model_args: "ModelArguments") -> Optional[str]:
    """Resolve an ODE checkpoint directory from explicit path, adapter path, or local model checkpoint."""
    candidate_dirs = []

    if model_args.ode_checkpoint_path:
        if os.path.isdir(model_args.ode_checkpoint_path):
            candidate_dirs.append(model_args.ode_checkpoint_path)
        else:
            candidate_dirs.append(os.path.dirname(model_args.ode_checkpoint_path))

    if model_args.adapter_name_or_path:
        candidate_dirs.append(model_args.adapter_name_or_path[-1])

    if model_args.model_name_or_path and os.path.isdir(model_args.model_name_or_path):
        candidate_dirs.append(model_args.model_name_or_path)

    for candidate_dir in candidate_dirs:
        if candidate_dir and _has_ode_checkpoint(candidate_dir):
            return candidate_dir

    return None


def _get_init_kwargs(model_args: "ModelArguments") -> dict[str, Any]:
    r"""Get arguments to load config/tokenizer/model.

    Note: including inplace operation of model_args.
    """
    skip_check_imports()
    model_args.model_name_or_path = try_download_model_from_other_hub(model_args)
    return {
        "trust_remote_code": model_args.trust_remote_code,
        "cache_dir": model_args.cache_dir,
        "revision": model_args.model_revision,
        "token": model_args.hf_hub_token,
    }


def load_tokenizer(model_args: "ModelArguments") -> "TokenizerModule":
    r"""Load pretrained tokenizer and optionally loads processor.

    Note: including inplace operation of model_args.
    """
    init_kwargs = _get_init_kwargs(model_args)
    try:
        tokenizer = AutoTokenizer.from_pretrained(
            model_args.model_name_or_path,
            use_fast=model_args.use_fast_tokenizer,
            split_special_tokens=model_args.split_special_tokens,
            padding_side="right",
            **init_kwargs,
        )
    except ValueError:  # try another one
        tokenizer = AutoTokenizer.from_pretrained(
            model_args.model_name_or_path,
            use_fast=not model_args.use_fast_tokenizer,
            padding_side="right",
            **init_kwargs,
        )
    except Exception as e:
        raise OSError("Failed to load tokenizer.") from e

    patch_tokenizer(tokenizer, model_args)

    try:
        processor = AutoProcessor.from_pretrained(
            model_args.model_name_or_path,
            use_fast=model_args.use_fast_tokenizer,
            **init_kwargs,
        )
    except ValueError:  # try another one
        processor = AutoProcessor.from_pretrained(
            model_args.model_name_or_path,
            use_fast=not model_args.use_fast_tokenizer,
            **init_kwargs,
        )
    except Exception as e:
        logger.info_rank0(f"Failed to load processor: {e}.")
        processor = None

    # Avoid load tokenizer, see:
    # https://github.com/huggingface/transformers/blob/v4.40.0/src/transformers/models/auto/processing_auto.py#L324
    if processor is not None and "Processor" not in processor.__class__.__name__:
        logger.debug("The loaded processor is not an instance of Processor. Dropping it.")
        processor = None

    if processor is not None:
        patch_processor(processor, tokenizer, model_args)

    return {"tokenizer": tokenizer, "processor": processor}


def load_config(model_args: "ModelArguments") -> "PretrainedConfig":
    r"""Load model config."""
    init_kwargs = _get_init_kwargs(model_args)
    return AutoConfig.from_pretrained(model_args.model_name_or_path, **init_kwargs)


def load_model(
    tokenizer: "PreTrainedTokenizer",
    model_args: "ModelArguments",
    finetuning_args: "FinetuningArguments",
    is_trainable: bool = False,
    add_valuehead: bool = False,
) -> "PreTrainedModel":
    r"""Load pretrained model."""
    init_kwargs = _get_init_kwargs(model_args)
    config = load_config(model_args)
    patch_config(config, tokenizer, model_args, init_kwargs, is_trainable)
    apply_liger_kernel(config, model_args, is_trainable, require_logits=(finetuning_args.stage not in ["pt", "sft"]))

    model = None
    lazy_load = False
    if model_args.use_kt:
        from ktransformers.sft.monkey_patch_torch_module import install_patch

        install_patch()
        model = load_kt_pretrained_model(config, model_args)
    elif model_args.use_unsloth:
        if model_args.adapter_name_or_path is not None:
            lazy_load = True
        elif is_trainable:
            model = load_unsloth_pretrained_model(config, model_args, finetuning_args)

    if model is None and not lazy_load:
        init_kwargs["config"] = config
        init_kwargs["pretrained_model_name_or_path"] = model_args.model_name_or_path

        if model_args.mixture_of_depths == "load":
            model = load_mod_pretrained_model(**init_kwargs)
        else:
            if type(config) in AutoModelForImageTextToText._model_mapping.keys():  # image-text
                load_class = AutoModelForImageTextToText
            elif type(config) in AutoModelForVision2Seq._model_mapping.keys():  # image-text
                load_class = AutoModelForVision2Seq
            elif type(config) in AutoModelForSeq2SeqLM._model_mapping.keys():  # audio-text
                load_class = AutoModelForSeq2SeqLM
            elif type(config) in AutoModelForTextToWaveform._model_mapping.keys():  # audio hack for qwen omni
                load_class = AutoModelForTextToWaveform
            else:
                load_class = AutoModelForCausalLM

            if model_args.train_from_scratch:
                model = load_class.from_config(config, trust_remote_code=model_args.trust_remote_code)
            else:
                model = load_class.from_pretrained(**init_kwargs)
                if getattr(model.config, "model_type", None) in ["qwen2_5_omni", "qwen3_omni_moe"]:
                    model = getattr(model, "thinker")

        if model_args.mixture_of_depths == "convert":
            model = convert_pretrained_model_to_mod(model, config, model_args)

    if not lazy_load:
        patch_model(model, tokenizer, model_args, is_trainable, add_valuehead)
        register_autoclass(config, model, tokenizer)

    model = init_adapter(config, model, model_args, finetuning_args, is_trainable)

    # Apply SSM wrapper if enabled
    if model_args.use_ssm:
        d_model = config.hidden_size

        # Check if loading from saved SSM checkpoint (has ssm_config.json)
        ssm_checkpoint_dir = None
        if model_args.adapter_name_or_path:
            # Check the last adapter path for SSM config
            adapter_path = model_args.adapter_name_or_path[-1]
            ssm_config_path = os.path.join(adapter_path, 'ssm_config.json')
            if os.path.exists(ssm_config_path):
                ssm_checkpoint_dir = adapter_path

        if ssm_checkpoint_dir:
            # Load from saved SSM checkpoint
            model = SSMModelWrapper.from_pretrained(model, ssm_checkpoint_dir)
            logger.info_rank0(f"Loaded SSM model from {ssm_checkpoint_dir}")
        else:
            # Create new SSM wrapper
            model = SSMModelWrapper(
                base_model=model,
                d_model=d_model,
                ssm_state_dim=model_args.ssm_state_dim,
                ssm_low_rank=model_args.ssm_low_rank,
                ssm_use_gate=model_args.ssm_use_gate,
                ssm_max_norm=model_args.ssm_max_norm,
                ssm_init_radius=model_args.ssm_init_radius,
                ssm_parametrization=model_args.ssm_parametrization,
                ssm_lambda_smooth=model_args.ssm_lambda_smooth,
                ssm_lambda_stab=model_args.ssm_lambda_stab,
                ssm_target_radius=model_args.ssm_target_radius,
            )
            logger.info_rank0(f"Applied SSM wrapper with state_dim={model_args.ssm_state_dim}, low_rank={model_args.ssm_low_rank}")

            # Load SSM checkpoint if provided separately
            if model_args.ssm_checkpoint_path:
                model.load_ssm_checkpoint(model_args.ssm_checkpoint_path)
                logger.info_rank0(f"Loaded SSM checkpoint from {model_args.ssm_checkpoint_path}")

        # Move SSM controller to correct device and dtype
        if not is_trainable:
            device = next(model.base_model.parameters()).device
            dtype = model_args.compute_dtype if model_args.compute_dtype else next(model.base_model.parameters()).dtype
            model.ssm_controller = model.ssm_controller.to(device=device, dtype=dtype)
    elif model_args.use_ode:
        from .ode import ODEModelWrapper

        d_model = config.hidden_size

        ode_checkpoint_dir = _get_ode_checkpoint_dir(model_args)
        alpha_0 = model_args.alpha_0

        if ode_checkpoint_dir:
            # Load from saved ODE checkpoint
            import json

            ode_config_path = os.path.join(ode_checkpoint_dir, "ode_config.json")
            with open(ode_config_path, "r") as f:
                ode_config = json.load(f)
            alpha_0 = ode_config.get("alpha_0", 10.0)

            # Use saved config, fall back to model_args if key doesn't exist
            wrapper = ODEModelWrapper(
                base_model=model,
                d_model=d_model,
                state_dim=ode_config.get("state_dim", model_args.ode_state_dim),
                hidden_dim=ode_config.get("hidden_dim", model_args.ode_hidden_dim),
                mlp_depth=ode_config.get("mlp_depth", model_args.ode_mlp_depth),
                gamma=ode_config.get("gamma", model_args.ode_gamma),
                lambda_energy=ode_config.get("lambda_energy", model_args.ode_lambda_energy),
                proj_zero_init=ode_config.get("proj_zero_init", model_args.ode_proj_zero_init),
                solver=ode_config.get("solver", model_args.ode_solver),
                num_steps=ode_config.get("num_steps", model_args.ode_num_steps),
                alpha_0=alpha_0,
                rtol=model_args.ode_rtol,
                atol=model_args.ode_atol,
                freeze_transformer=model_args.ode_freeze_transformer,
                lambda_aux=ode_config.get("lambda_aux", model_args.ode_lambda_aux),
                rho_min_aux=ode_config.get("rho_min_aux", model_args.ode_rho_min_aux),
                rho_max_aux=ode_config.get("rho_max_aux", model_args.ode_rho_max_aux),
                rho_0_aux=ode_config.get("rho_0_aux", model_args.ode_rho_0_aux),
                top_k_entropy=ode_config.get("top_k_entropy", model_args.ode_top_k_entropy),
                lambda_use=ode_config.get("lambda_use", model_args.ode_lambda_use),
            )
            wrapper.load_ode_checkpoint(os.path.join(ode_checkpoint_dir, "ode_controller.pt"))
            model = wrapper
            logger.info_rank0(f"Loaded ODE model from {ode_checkpoint_dir} with config: {ode_config}")
        else:
            model = ODEModelWrapper(
                base_model=model,
                d_model=d_model,
                state_dim=model_args.ode_state_dim,
                hidden_dim=model_args.ode_hidden_dim,
                mlp_depth=model_args.ode_mlp_depth,
                gamma=model_args.ode_gamma,
                lambda_energy=model_args.ode_lambda_energy,
                proj_zero_init=model_args.ode_proj_zero_init,
                solver=model_args.ode_solver,
                num_steps=model_args.ode_num_steps,
                alpha_0=model_args.alpha_0,
                rtol=model_args.ode_rtol,
                atol=model_args.ode_atol,
                freeze_transformer=model_args.ode_freeze_transformer,
                lambda_aux=model_args.ode_lambda_aux,
                rho_min_aux=model_args.ode_rho_min_aux,
                rho_max_aux=model_args.ode_rho_max_aux,
                rho_0_aux=model_args.ode_rho_0_aux,
                top_k_entropy=model_args.ode_top_k_entropy,
                lambda_use=model_args.ode_lambda_use,
            )
            logger.info_rank0(
                f"Applied ODE wrapper with state_dim={model_args.ode_state_dim}, hidden_dim={model_args.ode_hidden_dim}, solver={model_args.ode_solver}"
            )

            if model_args.ode_checkpoint_path:
                ode_checkpoint_path = model_args.ode_checkpoint_path
                if os.path.isdir(ode_checkpoint_path):
                    ode_checkpoint_path = os.path.join(ode_checkpoint_path, "ode_controller.pt")

                model.load_ode_checkpoint(ode_checkpoint_path)
                logger.info_rank0(f"Loaded ODE checkpoint from {ode_checkpoint_path}")

    if add_valuehead:
        model = AutoModelForCausalLMWithValueHead.from_pretrained(model)
        patch_valuehead_model(model)

        if model_args.adapter_name_or_path is not None:
            vhead_path = model_args.adapter_name_or_path[-1]
        else:
            vhead_path = model_args.model_name_or_path

        vhead_params = load_valuehead_params(vhead_path, model_args)
        if vhead_params is not None:
            model.load_state_dict(vhead_params, strict=False)
            logger.info_rank0(f"Loaded valuehead from checkpoint: {vhead_path}")

    if not is_trainable:
        model.requires_grad_(False)
        for param in model.parameters():
            if param.data.dtype == torch.float32 and model_args.compute_dtype != torch.float32:
                param.data = param.data.to(model_args.compute_dtype)

        model.eval()
    else:
        model.train()

    trainable_params, all_param = count_parameters(model)
    if is_trainable:
        param_stats = (
            f"trainable params: {trainable_params:,} || "
            f"all params: {all_param:,} || trainable%: {100 * trainable_params / all_param:.4f}"
        )
    else:
        param_stats = f"all params: {all_param:,}"

    logger.info_rank0(param_stats)

    if model_args.print_param_status and int(os.getenv("LOCAL_RANK", "0")) == 0:
        for name, param in model.named_parameters():
            print(f"name: {name}, dtype: {param.dtype}, device: {param.device}, trainable: {param.requires_grad}")

    return model
