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
SSM + vLLM Integration Engine for LLaMA-Factory.

This engine extends VllmEngine to support SSM (State Space Model) enhanced inference.
It applies a monkey patch to vLLM's compute_logits to inject SSM controller processing.
"""

import json
import os
import torch
from typing import TYPE_CHECKING, Any, Dict, Optional

from ..extras import logging
from ..extras.constants import EngineName
from ..extras.misc import get_device_count
from ..extras.packages import is_vllm_available
from ..model import load_config, load_tokenizer
from ..model.ssm import SSMController
from .vllm_engine import VllmEngine


if is_vllm_available():
    from vllm import AsyncEngineArgs, AsyncLLMEngine
    from vllm.lora.request import LoRARequest
    # Handle different vLLM versions
    try:
        # vLLM <= 0.10
        from vllm.model_executor.sampling_metadata import SamplingMetadata
    except ImportError:
        try:
            # vLLM 0.11+ v1 API
            from vllm.v1.sample.metadata import SamplingMetadata
        except ImportError:
            # Fallback - define placeholder
            SamplingMetadata = None


if TYPE_CHECKING:
    from ..hparams import DataArguments, FinetuningArguments, GeneratingArguments, ModelArguments


logger = logging.get_logger(__name__)


class SSMVLLMWrapper:
    """
    Monkey patch vLLM model to inject SSM controller between hidden states and logits computation.

    Architecture:
        Original:  base_model → hidden_states → logits_processor → logits
        Patched:   base_model → hidden_states → SSM Controller → h̃ → logits_processor → logits
    """

    def __init__(self, vllm_model, ssm_controller):
        """
        Args:
            vllm_model: vLLM's model instance
            ssm_controller: SSMController instance
        """
        self.vllm_model = vllm_model
        self.ssm_controller = ssm_controller

        # SSM state management: one state per sequence
        self.ssm_states: Dict[int, torch.Tensor] = {}

        # Save original method
        self._original_compute_logits = vllm_model.compute_logits.__func__

        # Get final_norm layer (vLLM's compute_logits receives unnormalized hidden states)
        self.final_norm = None
        if hasattr(vllm_model, 'model') and hasattr(vllm_model.model, 'norm'):
            self.final_norm = vllm_model.model.norm
            logger.info_rank0("[SSM-vLLM] Found final_norm layer, will apply before SSM")
        else:
            logger.warning_rank0("[SSM-vLLM] No final_norm found, results may differ from transformers version")

        # Get readout weight for SSM controller
        if hasattr(vllm_model, 'lm_head') and hasattr(vllm_model.lm_head, 'weight'):
            self.readout_weight = vllm_model.lm_head.weight
        elif hasattr(vllm_model, 'model') and hasattr(vllm_model.model, 'embed_tokens'):
            self.readout_weight = vllm_model.model.embed_tokens.weight
        else:
            raise RuntimeError("Cannot find readout weight in vLLM model")

        # Apply monkey patch
        vllm_model.compute_logits = self._patched_compute_logits

        logger.info_rank0(f"[SSM-vLLM] Monkey patch applied successfully")
        logger.info_rank0(f"[SSM-vLLM] Readout weight shape: {self.readout_weight.shape}")

    def _patched_compute_logits(
        self,
        hidden_states: torch.Tensor,
        sampling_metadata: "SamplingMetadata",
    ) -> Optional[torch.Tensor]:
        """
        Patched compute_logits that applies SSM controller before logits computation.

        Args:
            hidden_states: [num_tokens, hidden_dim] - base model hidden states (h_t)
            sampling_metadata: vLLM sampling metadata containing sequence info

        Returns:
            logits: [num_tokens, vocab_size]
        """
        original_dtype = hidden_states.dtype
        device = hidden_states.device

        # Apply final_norm before SSM (vLLM passes unnormalized hidden states)
        if self.final_norm is not None:
            hidden_states = self.final_norm(hidden_states)

        # Extract sequence information from sampling_metadata
        seq_groups = sampling_metadata.seq_groups

        # Process each token through SSM
        h_tilde_list = []
        token_offset = 0

        for seq_group in seq_groups:
            for seq_id, seq_data in seq_group.seq_data.items():
                # Determine number of tokens for this sequence
                if seq_group.query_len is not None:
                    num_tokens = seq_group.query_len
                elif seq_group.is_prompt:
                    num_tokens = seq_data.get_len()
                else:
                    num_tokens = 1

                # Get hidden states for this sequence
                h_seq = hidden_states[token_offset:token_offset + num_tokens]

                # Initialize SSM state if not exists
                if seq_id not in self.ssm_states:
                    self.ssm_states[seq_id] = self.ssm_controller.z0.squeeze(0).to(
                        device=device, dtype=torch.float32
                    )

                z_t = self.ssm_states[seq_id]

                # Apply SSM controller
                if num_tokens == 1:
                    # Single token (decode phase)
                    h_t = h_seq[0]
                    h_tilde_t, z_next = self.ssm_controller.forward_with_state(
                        h_t.unsqueeze(0).float(),
                        z_t.unsqueeze(0),
                        self.readout_weight
                    )
                    h_tilde_list.append(h_tilde_t)
                    self.ssm_states[seq_id] = z_next.squeeze(0)
                else:
                    # Multiple tokens (prefill phase)
                    h_tilde_seq, z_seq = self.ssm_controller.forward(
                        h_seq.unsqueeze(0).float(),
                        self.readout_weight
                    )
                    h_tilde_seq = h_tilde_seq.squeeze(0)
                    h_tilde_list.append(h_tilde_seq)
                    self.ssm_states[seq_id] = z_seq[0, -1, :]

                token_offset += num_tokens

        # Concatenate all enhanced hidden states
        h_tilde_all = torch.cat(h_tilde_list, dim=0)

        # Convert back to original dtype
        if h_tilde_all.dtype != original_dtype:
            h_tilde_all = h_tilde_all.to(dtype=original_dtype)

        # Call original compute_logits with enhanced hidden states
        return self._original_compute_logits(self.vllm_model, h_tilde_all, sampling_metadata)

    def clear_state(self, seq_id: int):
        """Clear SSM state for a finished sequence."""
        if seq_id in self.ssm_states:
            del self.ssm_states[seq_id]

    def clear_all_states(self):
        """Clear all SSM states."""
        self.ssm_states.clear()


class SSMVllmEngine(VllmEngine):
    """
    vLLM Engine with SSM (State Space Model) enhancement.

    This engine extends the standard VllmEngine to support SSM-enhanced inference
    by monkey-patching vLLM's compute_logits method.
    """

    def __init__(
        self,
        model_args: "ModelArguments",
        data_args: "DataArguments",
        finetuning_args: "FinetuningArguments",
        generating_args: "GeneratingArguments",
    ) -> None:
        # Don't call super().__init__() yet, we need to customize the engine creation
        from ..data import get_template_and_fix_tokenizer
        from ..model.model_utils.quantization import QuantizationMethod

        self.name = EngineName.VLLM
        self.model_args = model_args
        config = load_config(model_args)

        if getattr(config, "quantization_config", None):
            quantization_config: dict[str, Any] = getattr(config, "quantization_config", None)
            quant_method = quantization_config.get("quant_method", "")
            if quant_method == QuantizationMethod.GPTQ and model_args.infer_dtype == "auto":
                model_args.infer_dtype = "float16"

        self.can_generate = finetuning_args.stage == "sft"
        tokenizer_module = load_tokenizer(model_args)
        self.tokenizer = tokenizer_module["tokenizer"]
        self.processor = tokenizer_module["processor"]
        self.tokenizer.padding_side = "left"
        self.template = get_template_and_fix_tokenizer(self.tokenizer, data_args)
        self.template.mm_plugin.expand_mm_tokens = False
        self.generating_args = generating_args.to_dict()

        # Build engine args
        engine_args = {
            "model": model_args.model_name_or_path,
            "trust_remote_code": model_args.trust_remote_code,
            "download_dir": model_args.cache_dir,
            "dtype": model_args.infer_dtype,
            "max_model_len": model_args.vllm_maxlen,
            "tensor_parallel_size": get_device_count() or 1,
            "gpu_memory_utilization": model_args.vllm_gpu_util,
            "disable_log_stats": True,
            "enforce_eager": model_args.vllm_enforce_eager,
            "enable_lora": model_args.adapter_name_or_path is not None,
            "max_lora_rank": model_args.vllm_max_lora_rank,
        }

        # Handle vLLM version differences for logging args
        import inspect
        sig = inspect.signature(AsyncEngineArgs.__init__)
        if 'disable_log_requests' in sig.parameters:
            engine_args["disable_log_requests"] = True
        elif 'enable_log_requests' in sig.parameters:
            engine_args["enable_log_requests"] = False

        if self.template.mm_plugin.__class__.__name__ != "BasePlugin":
            engine_args["limit_mm_per_prompt"] = {"image": 4, "video": 2, "audio": 2}

        if isinstance(model_args.vllm_config, dict):
            engine_args.update(model_args.vllm_config)

        # Create vLLM engine
        self.model = AsyncLLMEngine.from_engine_args(AsyncEngineArgs(**engine_args))

        # Setup LoRA request
        if model_args.adapter_name_or_path is not None:
            self.lora_request = LoRARequest("default", 1, model_args.adapter_name_or_path[0])
        else:
            self.lora_request = None

        # Load and apply SSM
        self._apply_ssm_patch(model_args, config)

    def _apply_ssm_patch(self, model_args: "ModelArguments", config) -> None:
        """Load SSM controller and apply monkey patch to vLLM model."""
        # Determine SSM checkpoint path
        ssm_checkpoint_dir = None
        if model_args.adapter_name_or_path:
            adapter_path = model_args.adapter_name_or_path[-1]
            ssm_config_path = os.path.join(adapter_path, 'ssm_config.json')
            if os.path.exists(ssm_config_path):
                ssm_checkpoint_dir = adapter_path

        if ssm_checkpoint_dir is None:
            raise ValueError("SSM config not found. Please provide adapter_name_or_path with ssm_config.json")

        # Load SSM config
        config_path = os.path.join(ssm_checkpoint_dir, 'ssm_config.json')
        with open(config_path, 'r') as f:
            ssm_config = json.load(f)

        logger.info_rank0(f"[SSM-vLLM] Loading SSM config from {config_path}")

        # Create SSM controller
        ssm_controller = SSMController(
            d_model=ssm_config['d_model'],
            m=ssm_config['m'],
            low_rank=ssm_config['low_rank'],
            use_gate=ssm_config['use_gate'],
            parametrization=ssm_config['parametrization'],
        )

        # Load SSM weights
        ssm_weights_path = os.path.join(ssm_checkpoint_dir, 'ssm_controller.pt')
        if os.path.exists(ssm_weights_path):
            state_dict = torch.load(ssm_weights_path, map_location='cpu')
            ssm_controller.load_state_dict(state_dict)
            logger.info_rank0(f"[SSM-vLLM] Loaded SSM weights from {ssm_weights_path}")
        else:
            raise ValueError(f"SSM controller weights not found at {ssm_weights_path}")

        # Get the actual vLLM model and apply patch
        # vLLM's AsyncLLMEngine wraps the model, we need to access it
        # This is done asynchronously when the first request comes in
        self.ssm_controller = ssm_controller
        self.ssm_wrapper = None
        self._ssm_patch_applied = False

        logger.info_rank0(f"[SSM-vLLM] SSM controller initialized (will apply patch on first request)")

    async def _ensure_ssm_patch(self):
        """Ensure SSM patch is applied (called before first generation)."""
        if self._ssm_patch_applied:
            return

        # Get the underlying model from vLLM
        # AsyncLLMEngine.engine.model_executor.driver_worker.model_runner.model
        try:
            engine = self.model.engine
            model_executor = engine.model_executor

            # For single GPU
            if hasattr(model_executor, 'driver_worker'):
                model_runner = model_executor.driver_worker.model_runner
            else:
                # For multi-GPU (tensor parallel)
                model_runner = model_executor.workers[0].model_runner

            vllm_model = model_runner.model

            # Move SSM controller to the same device
            device = next(vllm_model.parameters()).device
            self.ssm_controller = self.ssm_controller.to(device=device)

            # Apply monkey patch
            self.ssm_wrapper = SSMVLLMWrapper(vllm_model, self.ssm_controller)
            self._ssm_patch_applied = True

            logger.info_rank0(f"[SSM-vLLM] Monkey patch applied to vLLM model")

        except Exception as e:
            logger.error_rank0(f"[SSM-vLLM] Failed to apply SSM patch: {e}")
            raise

    async def _generate(self, *args, **kwargs):
        """Override _generate to ensure SSM patch is applied."""
        await self._ensure_ssm_patch()
        return await super()._generate(*args, **kwargs)
