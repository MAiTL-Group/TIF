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

import gc
import json
import math
import os
from typing import Optional

import av
import fire
import yaml
import torch
import torch.nn.functional as F
from tqdm import tqdm
from transformers import Seq2SeqTrainingArguments

from llamafactory.data import get_dataset, get_template_and_fix_tokenizer
from llamafactory.extras.constants import IGNORE_INDEX
from llamafactory.extras.misc import get_device_count
from llamafactory.extras.packages import is_vllm_available
from llamafactory.hparams import get_infer_args
from llamafactory.model import load_tokenizer

# Import math_verify for accuracy calculation
try:
    from math_verify import parse, verify
    MATH_VERIFY_AVAILABLE = True
except ImportError:
    MATH_VERIFY_AVAILABLE = False


def _convert_checkpoint_for_vllm(model_path: str, use_ode: bool = False, use_ssm: bool = False) -> str:
    """
    Convert LLaMA-Factory checkpoint to vLLM-compatible format.

    Handles two types of conversions:
    1. DeepSpeed ZeRO checkpoints -> full model
    2. LLaMA-Factory 'base_model.' prefix -> standard format

    Args:
        model_path: Path to the model checkpoint
        use_ode: Whether ODE controller is used (keep ode_controller.* params if True)
        use_ssm: Whether SSM controller is used (keep ssm_controller.* params if True)

    Returns the path to use (original if no conversion needed, converted otherwise).
    """
    import shutil
    import glob
    import subprocess
    import torch

    # ========== Step 1: Check for DeepSpeed ZeRO checkpoint ==========
    # ZeRO checkpoints have global_step* folders with sharded weights
    global_step_dirs = glob.glob(os.path.join(model_path, 'global_step*'))
    zero_to_fp32_script = os.path.join(model_path, 'zero_to_fp32.py')

    if global_step_dirs and os.path.exists(zero_to_fp32_script):
        print(f"Detected DeepSpeed ZeRO checkpoint at {model_path}")

        # Check if already converted
        converted_path = os.path.join(model_path, 'zero_converted')
        converted_checkpoint = os.path.join(converted_path, 'pytorch_model.bin')

        if os.path.exists(converted_checkpoint):
            print(f"Using existing ZeRO-converted checkpoint at {converted_path}")
            # Continue to vllm_converted step
            return _convert_checkpoint_for_vllm(converted_path, use_ode=use_ode, use_ssm=use_ssm)

        print(f"Converting ZeRO checkpoint to full model...")
        print(f"  This may take 1-2 minutes...")

        os.makedirs(converted_path, exist_ok=True)
        temp_dir = os.path.join(converted_path, 'temp_fp32')

        try:
            # Step 1: Run zero_to_fp32.py to convert sharded weights
            subprocess.run([
                'python', zero_to_fp32_script,
                model_path,
                temp_dir,
                '--max_shard_size', '20GB'
            ], check=True)

            # Step 2: Convert fp32 -> bf16 (keep prefixes for later processing)
            print(f"  Converting fp32 -> bf16...")

            # Check if the model was saved as shards or a single file
            single_file = os.path.join(temp_dir, 'pytorch_model.bin')
            index_file = os.path.join(temp_dir, 'pytorch_model.bin.index.json')

            if os.path.exists(single_file):
                # Load single file
                fp32_model = torch.load(single_file, map_location='cpu', weights_only=False)
            elif os.path.exists(index_file):
                # Load sharded checkpoint
                print(f"  Loading sharded checkpoint...")
                with open(index_file, 'r') as f:
                    index = json.load(f)

                fp32_model = {}
                weight_map = index.get('weight_map', {})
                shard_files = set(weight_map.values())

                for shard_file in tqdm(sorted(shard_files), desc="Loading shards"):
                    shard_path = os.path.join(temp_dir, shard_file)
                    shard_weights = torch.load(shard_path, map_location='cpu', weights_only=False)
                    fp32_model.update(shard_weights)
            else:
                raise FileNotFoundError(f"Could not find checkpoint in {temp_dir}")

            # Only convert dtype, keep all parameters including ode_controller
            # The vllm_converted step will handle prefix removal based on use_ode config
            bf16_model = {k: v.to(torch.bfloat16) if v.dtype == torch.float32 else v
                         for k, v in fp32_model.items()}

            torch.save(bf16_model, converted_checkpoint)

            # Cleanup temp files
            shutil.rmtree(temp_dir)

            # Copy config files
            for config_file in ['config.json', 'generation_config.json', 'ode_config.json',
                              'tokenizer.json', 'tokenizer_config.json', 'special_tokens_map.json',
                              'chat_template.jinja', 'ode_controller.pt']:
                src = os.path.join(model_path, config_file)
                dst = os.path.join(converted_path, config_file)
                if os.path.exists(src):
                    shutil.copy2(src, dst)

            print(f"✅ ZeRO checkpoint converted successfully!")
            print(f"  Now applying vLLM format conversion...")
            # Recursively call to apply vllm_converted logic (remove prefixes)
            return _convert_checkpoint_for_vllm(converted_path, use_ode=use_ode, use_ssm=use_ssm)

        except Exception as e:
            print(f"❌ Error converting ZeRO checkpoint: {e}")
            if os.path.exists(temp_dir):
                shutil.rmtree(temp_dir)
            raise

    # ========== Step 2: Check for base_model prefix conversion ==========
    # Check for pytorch_model.bin or model.safetensors
    bin_path = os.path.join(model_path, 'pytorch_model.bin')
    safetensors_path = os.path.join(model_path, 'model.safetensors')

    checkpoint_path = None
    is_safetensors = False

    if os.path.exists(bin_path):
        checkpoint_path = bin_path
    elif os.path.exists(safetensors_path):
        checkpoint_path = safetensors_path
        is_safetensors = True
    else:
        # No checkpoint found, return original path
        return model_path

    # Check if conversion is needed by loading and checking keys
    if is_safetensors:
        from safetensors.torch import load_file, save_file
        state = load_file(checkpoint_path)
    else:
        state = torch.load(checkpoint_path, map_location='cpu', weights_only=True)

    # Check if any key starts with 'base_model.' or 'ssm_controller.'
    has_base_model_prefix = any(k.startswith('base_model.') for k in state.keys())
    has_ssm_controller = any(k.startswith('ssm_controller.') for k in state.keys())
    needs_conversion = has_base_model_prefix or has_ssm_controller

    if not needs_conversion:
        return model_path

    # Create converted checkpoint directory
    converted_path = os.path.join(model_path, 'vllm_converted')
    os.makedirs(converted_path, exist_ok=True)

    # Check if already converted
    converted_checkpoint = os.path.join(converted_path, 'pytorch_model.bin' if not is_safetensors else 'model.safetensors')
    if os.path.exists(converted_checkpoint):
        print(f"Using existing converted checkpoint at {converted_path}")
        # Copy config files if not present
        for config_file in ['config.json', 'tokenizer.json', 'tokenizer_config.json', 'special_tokens_map.json', 'vocab.json', 'merges.txt']:
            src = os.path.join(model_path, config_file)
            dst = os.path.join(converted_path, config_file)
            if os.path.exists(src) and not os.path.exists(dst):
                shutil.copy2(src, dst)
        return converted_path

    print(f"Converting checkpoint for vLLM compatibility...")
    print(f"  Source: {model_path}")
    print(f"  Target: {converted_path}")

    # Remove 'base_model.' prefix and skip extra wrapper-only keys
    new_state = {}
    for key, value in state.items():
        # Always skip controller parameters - they are loaded separately via monkey patch
        # from ode_controller.pt / ssm_controller.pt files
        if key.startswith("ssm_controller.") or key.startswith("ode_controller."):
            continue
        if key.startswith("_readout_weight") or key.startswith("_final_norm"):
            continue
        new_key = key.replace("base_model.", "")
        new_state[new_key] = value

    # Save converted checkpoint
    if is_safetensors:
        save_file(new_state, converted_checkpoint)
    else:
        torch.save(new_state, converted_checkpoint)

    # Copy config files
    for config_file in ['config.json', 'tokenizer.json', 'tokenizer_config.json', 'special_tokens_map.json', 'vocab.json', 'merges.txt', 'generation_config.json']:
        src = os.path.join(model_path, config_file)
        dst = os.path.join(converted_path, config_file)
        if os.path.exists(src):
            shutil.copy2(src, dst)

    print(f"Checkpoint converted successfully!")
    return converted_path


if is_vllm_available():
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

try:
    from vllm_ssm_patch import patch_vllm_for_ssm
except ImportError:
    patch_vllm_for_ssm = None

try:
    from vllm_ode_patch import patch_vllm_for_ode
except ImportError:
    patch_vllm_for_ode = None

try:
    from vllm_vanilla_patch import patch_vllm_for_vanilla_debug
except ImportError:
    patch_vllm_for_vanilla_debug = None


def _need_video_kwargs(template):
    NEEDED_TEMPLATE = ["qwen3_vl", "glm4v"]
    if any(t in template for t in NEEDED_TEMPLATE):
        return True

    return False


def _is_gpt2_model(model_name_or_path: Optional[str]) -> bool:
    """Best-effort check for GPT-2 family models without touching the network."""
    if model_name_or_path is None:
        return False

    name = model_name_or_path.lower()
    if "gpt2" in name:
        return True

    config_path = os.path.join(model_name_or_path, "config.json")
    if os.path.exists(config_path):
        try:
            with open(config_path, "r") as f:
                cfg = json.load(f)
            model_type = str(cfg.get("model_type", "")).lower()
            if model_type == "gpt2":
                return True
            architectures = cfg.get("architectures", [])
            for arch in architectures:
                if isinstance(arch, str) and "gpt2" in arch.lower():
                    return True
        except Exception:
            pass

    return False


def _extract_boxed(text: str) -> str:
    """
    通过堆栈计数法提取 \boxed{} 内容，支持任意深度嵌套。
    """
    start_marker = "\\boxed{"
    idx = text.rfind(start_marker)
    if idx == -1:
        return None

    idx += len(start_marker)
    balance = 1
    content_start = idx

    while idx < len(text):
        char = text[idx]
        if char == "{":
            balance += 1
        elif char == "}":
            balance -= 1

        if balance == 0:
            return text[content_start:idx]

        idx += 1

    return None


def _answers_equivalent(answer_a: Optional[str], answer_b: Optional[str]) -> bool:
    """Check answer equivalence with math_verify when available."""
    if answer_a is None or answer_b is None:
        return answer_a is None and answer_b is None

    try:
        if MATH_VERIFY_AVAILABLE:
            parsed_a = parse(f"${answer_a}$")
            parsed_b = parse(f"${answer_b}$")
            if parsed_a and parsed_b:
                return verify(parsed_a, parsed_b)
    except Exception:
        pass

    return answer_a.strip() == answer_b.strip()


def _group_prediction_answers(predictions: list) -> list:
    """
    Group sampled predictions by extracted boxed answer equivalence.

    Predictions without a boxed answer are grouped into a shared `None` bucket so
    sampled-answer entropy can still reflect invalid / unextractable outputs.
    """
    groups = []

    for pred in predictions:
        boxed = _extract_boxed(pred)
        found_group = False

        for group in groups:
            if _answers_equivalent(boxed, group["answer"]):
                group["count"] += 1
                found_group = True
                break

        if not found_group:
            groups.append({
                "answer": boxed,
                "count": 1,
            })

    return groups


def _majority_vote(predictions: list) -> str:
    """
    Perform majority voting on multiple predictions using _extract_boxed and math_verify.

    Args:
        predictions: List of prediction strings

    Returns:
        The most common answer after extraction, or None if no valid answer found
    """
    groups = [group for group in _group_prediction_answers(predictions) if group["answer"] is not None]
    if not groups:
        return None

    return max(groups, key=lambda group: group["count"])["answer"]


def _calculate_accuracy(preds: list, labels: list) -> dict:
    """Calculate accuracy using math_verify."""
    total_count = len(preds)
    label_extracted = 0
    pred_extracted = 0
    correct_count = 0

    results = []

    for i, (pred, label) in enumerate(zip(preds, labels)):
        # Extract boxed content
        label_boxed = _extract_boxed(label)
        pred_boxed = _extract_boxed(pred)

        label_ok = label_boxed is not None
        pred_ok = pred_boxed is not None

        if label_ok:
            label_extracted += 1
        if pred_ok:
            pred_extracted += 1

        # Check correctness using math_verify
        is_correct = False
        if label_ok and pred_ok:
            is_correct = _answers_equivalent(label_boxed, pred_boxed)

        if is_correct:
            correct_count += 1

        results.append({
            "index": i,
            "label_boxed": label_boxed,
            "pred_boxed": pred_boxed,
            "is_correct": is_correct
        })

    accuracy = correct_count / total_count if total_count > 0 else 0.0

    return {
        "total_count": total_count,
        "label_extracted_count": label_extracted,
        "pred_extracted_count": pred_extracted,
        "correct_count": correct_count,
        "accuracy": accuracy,
        "label_extraction_rate": label_extracted / total_count if total_count > 0 else 0.0,
        "pred_extraction_rate": pred_extracted / total_count if total_count > 0 else 0.0,
        "details": results
    }


def _calculate_sampling_metrics(all_samples_preds: list, labels: list, num_samples: int) -> dict:
    """
    Summarize multi-sample behavior without affecting the existing majority-vote path.

    - pass@k: at least one sampled answer matches the label
    - sample accuracy: accuracy over all sampled attempts
    - sampled answer entropy: Shannon entropy over grouped sampled answers per problem
    """
    total_count = len(labels)
    pass_count = 0
    sample_correct_count = 0
    sample_total_count = 0
    entropies = []

    for samples, label in zip(all_samples_preds, labels):
        label_boxed = _extract_boxed(label)
        groups = _group_prediction_answers(samples)
        sample_total_count += len(samples)

        if samples:
            probabilities = [group["count"] / len(samples) for group in groups if group["count"] > 0]
            entropy = -sum(p * math.log(p) for p in probabilities if p > 0.0)
        else:
            entropy = 0.0
        entropies.append(entropy)

        correct_for_problem = 0
        if label_boxed is not None:
            for pred in samples:
                pred_boxed = _extract_boxed(pred)
                if pred_boxed is not None and _answers_equivalent(label_boxed, pred_boxed):
                    correct_for_problem += 1

        if correct_for_problem > 0:
            pass_count += 1
        sample_correct_count += correct_for_problem

    pass_at_k = pass_count / total_count if total_count > 0 else 0.0
    sample_accuracy = sample_correct_count / sample_total_count if sample_total_count > 0 else 0.0
    entropy_mean = sum(entropies) / len(entropies) if entropies else 0.0
    entropy_var = (
        sum((entropy - entropy_mean) ** 2 for entropy in entropies) / len(entropies)
        if entropies else 0.0
    )
    max_entropy = math.log(num_samples) if num_samples and num_samples > 1 else 0.0

    return {
        "pass_k": num_samples,
        "pass_at_k_correct_count": pass_count,
        "pass_at_k": pass_at_k,
        "sample_correct_count": sample_correct_count,
        "sample_total_count": sample_total_count,
        "sample_accuracy": sample_accuracy,
        "sampled_answer_entropy_mean": entropy_mean,
        "sampled_answer_entropy_std": math.sqrt(entropy_var),
        "sampled_answer_entropy_mean_normalized": entropy_mean / max_entropy if max_entropy > 0 else 0.0,
        "sampled_answer_entropy_unit": "nats",
    }


def _get_sample_seed(seed: Optional[int], sample_idx: int) -> Optional[int]:
    """
    vLLM uses `SamplingParams.seed` to initialize sampling RNG per request.
    If we reuse the same fixed seed for multiple sampling rounds, we will get identical outputs.
    """
    if seed is None:
        return None

    return int(seed) + int(sample_idx)


def vllm_infer(
    config: str = None,  # YAML config file path
    model_name_or_path: str = None,
    adapter_name_or_path: str = None,
    dataset: str = "alpaca_en_demo",
    dataset_dir: str = "data",
    template: str = "default",
    cutoff_len: int = 2048,
    max_samples: Optional[int] = None,
    vllm_config: str = "{}",
    output_dir: str = None,
    save_name: str = "generated_predictions.jsonl",
    temperature: float = 0.95,
    top_p: float = 0.7,
    top_k: int = 50,
    max_new_tokens: int = 1024,
    repetition_penalty: float = 1.0,
    skip_special_tokens: bool = True,
    default_system: Optional[str] = None,
    enable_thinking: bool = True,
    seed: Optional[int] = None,
    pipeline_parallel_size: int = 1,
    image_max_pixels: int = 768 * 768,
    image_min_pixels: int = 32 * 32,
    video_fps: float = 2.0,
    video_maxlen: int = 128,
    batch_size: int = 1024,
    # SSM parameters
    use_ssm: bool = False,
    ssm_state_dim: int = 128,
    ssm_low_rank: int = 16,
    ssm_use_gate: bool = True,
    ssm_max_norm: float = 10.0,
    # ODE parameters
    use_ode: bool = False,
    ode_state_dim: int = 128,
    ode_hidden_dim: int = 512,
    ode_mlp_depth: int = 2,
    ode_gamma: float = 1.0,
    ode_gate_bias: float = -5.0,  # deprecated, kept for compatibility
    ode_solver: str = "rk4",  # Fixed-step RK4 solver
    ode_num_steps: int = 10,  # Number of steps from t=0 to t=1 (all solvers)
    ode_alpha_mode: str = "normal",  # "normal" | "zero" | "no_entropy"
    ode_prompt_mode: str = "full",  # "full" | "none" | "last" (controls prompt ODE updates)
    ode_debug: bool = False,
    ode_debug_dir: Optional[str] = None,
    # Vanilla debug parameters
    vanilla_debug: bool = False,
    vanilla_debug_dir: Optional[str] = None,
    do_sample: bool = None,
    # Self-consistency parameter
    num_samples: int = 1,  # Number of samples for self-consistency (majority voting)
):
    r"""Perform batch generation using vLLM engine, which supports tensor parallelism.

    Usage:
        # With YAML config
        python vllm_infer.py --config examples/train_ssm/gsm8k/qwen2_baseline_eval.yaml

        # With command line args
        python vllm_infer.py --model_name_or_path meta-llama/Llama-2-7b-hf --template llama --dataset alpaca_en_demo
    """
    ode_patcher = None
    vanilla_patcher = None
    alpha_0 = 10.0  # fixed gating scale (can be overridden by ode_config.json)

    # Load config from YAML if provided
    if config is not None:
        with open(config, 'r') as f:
            yaml_config = yaml.safe_load(f)

        # Override parameters from YAML
        model_name_or_path = yaml_config.get('model_name_or_path', model_name_or_path)
        adapter_name_or_path = yaml_config.get('adapter_name_or_path', adapter_name_or_path)
        dataset = yaml_config.get('eval_dataset', yaml_config.get('dataset', dataset))
        dataset_dir = yaml_config.get('dataset_dir', dataset_dir)
        template = yaml_config.get('template', template)
        cutoff_len = yaml_config.get('cutoff_len', cutoff_len)
        max_samples = yaml_config.get('max_samples', max_samples)
        output_dir = yaml_config.get('output_dir', output_dir)
        max_new_tokens = yaml_config.get('max_new_tokens', max_new_tokens)
        temperature = yaml_config.get('temperature', temperature)
        top_p = yaml_config.get('top_p', top_p)
        top_k = yaml_config.get('top_k', top_k)
        repetition_penalty = yaml_config.get('repetition_penalty', repetition_penalty)

        # SSM parameters
        use_ssm = yaml_config.get('use_ssm', use_ssm)
        ssm_state_dim = yaml_config.get('ssm_state_dim', ssm_state_dim)
        ssm_low_rank = yaml_config.get('ssm_low_rank', ssm_low_rank)
        ssm_use_gate = yaml_config.get('ssm_use_gate', ssm_use_gate)
        ssm_max_norm = yaml_config.get('ssm_max_norm', ssm_max_norm)

        # ODE parameters
        use_ode = yaml_config.get('use_ode', use_ode)
        ode_state_dim = yaml_config.get('ode_state_dim', ode_state_dim)
        ode_hidden_dim = yaml_config.get('ode_hidden_dim', ode_hidden_dim)
        ode_mlp_depth = yaml_config.get('ode_mlp_depth', ode_mlp_depth)
        ode_gamma = yaml_config.get('ode_gamma', ode_gamma)
        ode_gate_bias = yaml_config.get('ode_gate_bias', ode_gate_bias)
        ode_solver = yaml_config.get('ode_solver', ode_solver)
        ode_num_steps = yaml_config.get('ode_num_steps', ode_num_steps)
        ode_alpha_mode = yaml_config.get('ode_alpha_mode', ode_alpha_mode)
        ode_prompt_mode = yaml_config.get('ode_prompt_mode', ode_prompt_mode)
        alpha_0 = yaml_config.get('alpha_0', alpha_0)
        ode_debug = yaml_config.get('ode_debug', ode_debug)
        ode_debug_dir = yaml_config.get('ode_debug_dir', ode_debug_dir)

        # Vanilla debug parameters
        vanilla_debug = yaml_config.get('vanilla_debug', vanilla_debug)
        vanilla_debug_dir = yaml_config.get('vanilla_debug_dir', vanilla_debug_dir)

        # Self-consistency parameter
        num_samples = yaml_config.get('num_samples', num_samples)

        # Seed parameter
        seed = yaml_config.get('seed', seed)

        # do_sample handling
        do_sample_yaml = yaml_config.get('do_sample', None)
        if do_sample_yaml is not None:
            do_sample = do_sample_yaml

    if use_ssm and use_ode:
        raise ValueError("use_ssm and use_ode cannot both be enabled.")

    # Set random seed if provided
    if seed is not None:
        import random
        import numpy as np
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        np.random.seed(seed)
        random.seed(seed)
        print(f"Set random seed to {seed}")

    # Handle do_sample for temperature
    if do_sample is False:
        temperature = 0.0

    # When debug is enabled without max_samples specified, use a reasonable default
    # to avoid excessive debug data storage
    if (use_ode and ode_debug and max_samples is None) or (vanilla_debug and max_samples is None):
        max_samples = 100  # Reasonable default for debug mode

    if model_name_or_path is None:
        raise ValueError("model_name_or_path is required")
    is_gpt2_model = _is_gpt2_model(model_name_or_path)

    # Setup output directory
    if output_dir is not None:
        os.makedirs(output_dir, exist_ok=True)
        save_path = os.path.join(output_dir, save_name)
    else:
        save_path = save_name

    # Prepare ODE debug save path
    ode_debug_path = None
    if use_ode and ode_debug:
        debug_dir = ode_debug_dir or (output_dir if output_dir is not None else os.path.dirname(save_path) or ".")
        os.makedirs(debug_dir, exist_ok=True)
        ode_debug_path = os.path.join(debug_dir, "ode_debug.pt")

    # Prepare vanilla debug save path
    vanilla_debug_path = None
    if vanilla_debug:
        debug_dir = vanilla_debug_dir or (output_dir if output_dir is not None else os.path.dirname(save_path) or ".")
        os.makedirs(debug_dir, exist_ok=True)
        vanilla_debug_path = os.path.join(debug_dir, "vanilla_debug.pt")

    if pipeline_parallel_size > get_device_count():
        raise ValueError("Pipeline parallel size should be smaller than the number of gpus.")

    model_args, data_args, finetuning_args, generating_args = get_infer_args(
        dict(
            model_name_or_path=model_name_or_path,
            adapter_name_or_path=adapter_name_or_path,
            dataset=dataset,
            dataset_dir=dataset_dir,
            template=template,
            cutoff_len=cutoff_len,
            max_samples=max_samples,
            preprocessing_num_workers=16,
            default_system=default_system,
            enable_thinking=enable_thinking,
            vllm_config=vllm_config,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            max_new_tokens=max_new_tokens,
            repetition_penalty=repetition_penalty,
        )
    )

    training_args = Seq2SeqTrainingArguments(output_dir="dummy_dir")
    tokenizer_module = load_tokenizer(model_args)
    tokenizer = tokenizer_module["tokenizer"]
    template_obj = get_template_and_fix_tokenizer(tokenizer, data_args)
    template_obj.mm_plugin.expand_mm_tokens = False  # for vllm generate

    # Check if using SSM
    if use_ssm:
        print("=" * 70)
        print("SSM mode enabled - using vLLM with SSM monkey patch")
        print("=" * 70)
        if patch_vllm_for_ssm is None:
            raise ImportError("vllm_ssm_patch is not available.")
        # For full fine-tuned models (no adapter), convert checkpoint if needed
        vllm_model_path = model_args.model_name_or_path
        if model_args.adapter_name_or_path is None:
            vllm_model_path = _convert_checkpoint_for_vllm(model_args.model_name_or_path, use_ssm=True)

        # Build vLLM engine with LoRA support if needed
        engine_args = {
            "model": vllm_model_path,
            "trust_remote_code": True,
            "dtype": model_args.infer_dtype,
            "max_model_len": cutoff_len + max_new_tokens,
            "tensor_parallel_size": (get_device_count() // pipeline_parallel_size) or 1,
            "pipeline_parallel_size": pipeline_parallel_size,
            "disable_log_stats": True,
            "enable_lora": model_args.adapter_name_or_path is not None,
        }

        if isinstance(model_args.vllm_config, dict):
            engine_args.update(model_args.vllm_config)

        if is_gpt2_model:
            engine_args["dtype"] = "float32"
            model_args.infer_dtype = "float32"
            print("[SSM INFO] Detected GPT-2 model, forcing fp32 for stable entropy/logits.")

        llm = LLM(**engine_args)

        # Get model config for d_model
        model_config = llm.llm_engine.model_config.hf_config
        if hasattr(model_config, 'hidden_size'):
            d_model = model_config.hidden_size
        else:
            d_model = model_config.d_model

        # Find SSM checkpoint and config
        if adapter_name_or_path is not None:
            ssm_dir = adapter_name_or_path
        else:
            ssm_dir = model_args.model_name_or_path

        ssm_checkpoint = os.path.join(ssm_dir, 'ssm_controller.pt')
        ssm_config_path = os.path.join(ssm_dir, 'ssm_config.json')

        if not os.path.exists(ssm_checkpoint):
            raise FileNotFoundError(f"SSM checkpoint not found at {ssm_checkpoint}")

        # Load SSM config if exists (override YAML defaults)
        if os.path.exists(ssm_config_path):
            with open(ssm_config_path, 'r') as f:
                ssm_config = json.load(f)
            print(f"Loaded SSM config from {ssm_config_path}")
            # Support both old key names (m, low_rank, use_gate) and new names (ssm_state_dim, etc.)
            ssm_state_dim = ssm_config.get('ssm_state_dim', ssm_config.get('m', ssm_state_dim))
            ssm_low_rank = ssm_config.get('ssm_low_rank', ssm_config.get('low_rank', ssm_low_rank))
            ssm_use_gate = ssm_config.get('ssm_use_gate', ssm_config.get('use_gate', ssm_use_gate))
            ssm_max_norm = ssm_config.get('ssm_max_norm', ssm_config.get('max_norm', ssm_max_norm))
            print(f"  ssm_state_dim: {ssm_state_dim}, ssm_low_rank: {ssm_low_rank}, ssm_use_gate: {ssm_use_gate}, ssm_max_norm: {ssm_max_norm}")

        # Patch vLLM with SSM
        ssm_patcher = patch_vllm_for_ssm(
            llm=llm,
            d_model=d_model,
            ssm_checkpoint_path=ssm_checkpoint,
            ssm_state_dim=ssm_state_dim,
            ssm_low_rank=ssm_low_rank,
            ssm_use_gate=ssm_use_gate,
            ssm_max_norm=ssm_max_norm,
        )

        # Load dataset
        dataset_module = get_dataset(template_obj, model_args, data_args, training_args, "ppo", **tokenizer_module)
        train_dataset = dataset_module["train_dataset"]

        # Setup sampling params
        sampling_params_kwargs = dict(
            repetition_penalty=generating_args.repetition_penalty or 1.0,
            temperature=generating_args.temperature,
            top_p=generating_args.top_p or 1.0,
            top_k=generating_args.top_k or -1,
            stop_token_ids=template_obj.get_stop_token_ids(tokenizer),
            max_tokens=generating_args.max_new_tokens,
            skip_special_tokens=skip_special_tokens,
        )

        # Setup LoRA request if needed
        if model_args.adapter_name_or_path is not None:
            lora_request = LoRARequest("default", 1, model_args.adapter_name_or_path[0])
        else:
            lora_request = None

        all_prompts, all_preds, all_labels = [], [], []
        all_samples_preds = []  # Store all predictions for each sample (for num_samples > 1)
        all_metas = []  # Store meta data if available

        # Generate with SSM-patched vLLM (batch processing)
        for i in tqdm(range(0, len(train_dataset), batch_size), desc="SSM vLLM Inference"):
            vllm_inputs, prompts, labels, metas = [], [], [], []
            batch = train_dataset[i : min(i + batch_size, len(train_dataset))]

            # Reset SSM states for new batch
            ssm_patcher.reset_states()

            for j in range(len(batch["input_ids"])):
                vllm_inputs.append({"prompt_token_ids": batch["input_ids"][j]})
                prompts.append(tokenizer.decode(batch["input_ids"][j], skip_special_tokens=skip_special_tokens))
                labels.append(
                    tokenizer.decode(
                        list(filter(lambda x: x != IGNORE_INDEX, batch["labels"][j])),
                        skip_special_tokens=skip_special_tokens,
                    )
                )
                # Extract meta data if available
                if "meta" in batch and batch["meta"][j] is not None:
                    metas.append(batch["meta"][j])
                else:
                    metas.append(None)

            # Generate num_samples times for self-consistency
            batch_samples = [[] for _ in range(len(vllm_inputs))]  # Store all samples for each input
            for sample_idx in range(num_samples):
                # Reset SSM states for each sampling round
                if sample_idx > 0:
                    ssm_patcher.reset_states()

                sampling_params = SamplingParams(**sampling_params_kwargs, seed=_get_sample_seed(seed, sample_idx))
                results = llm.generate(vllm_inputs, sampling_params, lora_request=lora_request)
                preds = [result.outputs[0].text for result in results]

                # Store predictions for each input
                for input_idx, pred in enumerate(preds):
                    batch_samples[input_idx].append(pred)

            # Perform majority voting if num_samples > 1
            if num_samples > 1:
                final_preds = []
                for samples in batch_samples:
                    voted_answer = _majority_vote(samples)
                    # Use voted answer if available, otherwise use first sample
                    if voted_answer is not None:
                        # Reconstruct prediction with voted answer
                        final_preds.append(f"\\boxed{{{voted_answer}}}")
                    else:
                        final_preds.append(samples[0])
            else:
                final_preds = [samples[0] for samples in batch_samples]

            all_prompts.extend(prompts)
            all_preds.extend(final_preds)
            all_labels.extend(labels)
            all_samples_preds.extend(batch_samples)
            all_metas.extend(metas)
            gc.collect()

    elif use_ode:
        print("=" * 70)
        print("ODE mode enabled - using vLLM with ODE monkey patch")
        print("=" * 70)
        if ode_debug:
            debug_max = max_samples if max_samples else 100
            print(f"ODE debug enabled: limiting evaluation to {debug_max} samples and recording internal traces.")

        if patch_vllm_for_ode is None:
            raise ImportError("vllm_ode_patch is not available.")

        vllm_model_path = model_args.model_name_or_path
        if model_args.adapter_name_or_path is None:
            vllm_model_path = _convert_checkpoint_for_vllm(model_args.model_name_or_path, use_ode=True)

        engine_args = {
            "model": vllm_model_path,
            "trust_remote_code": True,
            "dtype": model_args.infer_dtype,
            "max_model_len": cutoff_len + max_new_tokens,
            "tensor_parallel_size": (get_device_count() // pipeline_parallel_size) or 1,
            "pipeline_parallel_size": pipeline_parallel_size,
            "disable_log_stats": True,
            "enable_lora": model_args.adapter_name_or_path is not None,
        }
        if isinstance(model_args.vllm_config, dict):
            engine_args.update(model_args.vllm_config)

        if is_gpt2_model:
            engine_args["dtype"] = "float32"
            model_args.infer_dtype = "float32"
            print("[ODE INFO] Detected GPT-2 model, forcing fp32 to avoid log-prob/entropy NaNs.")

        llm = LLM(**engine_args)

        model_config = llm.llm_engine.model_config.hf_config
        d_model = getattr(model_config, "hidden_size", getattr(model_config, "d_model", None))

        if adapter_name_or_path is not None:
            ode_dir = adapter_name_or_path
        else:
            # Use the original model path (before vllm conversion) to find ode_controller.pt
            ode_dir = model_args.model_name_or_path

        ode_checkpoint = os.path.join(ode_dir, "ode_controller.pt")
        ode_config_path = os.path.join(ode_dir, "ode_config.json")
        if not os.path.exists(ode_checkpoint):
            raise FileNotFoundError(f"ODE checkpoint not found at {ode_checkpoint}")

        if os.path.exists(ode_config_path):
            with open(ode_config_path, "r") as f:
                ode_config = json.load(f)
            ode_state_dim = ode_config.get("state_dim", ode_config.get("ode_state_dim", ode_state_dim))
            ode_hidden_dim = ode_config.get("hidden_dim", ode_hidden_dim)
            ode_mlp_depth = ode_config.get("mlp_depth", ode_mlp_depth)
            ode_gamma = ode_config.get("gamma", ode_gamma)
            ode_solver = ode_config.get("solver", ode_solver)
            # Load num_steps (for RK4)
            ode_num_steps = ode_config.get("num_steps", ode_num_steps)
            # Load fixed gating parameter (new format)
            alpha_0 = ode_config.get("alpha_0", 10.0)
            print(f"Loaded ODE config from {ode_config_path}")
            print(f"  state_dim: {ode_state_dim}, hidden_dim: {ode_hidden_dim}, mlp_depth: {ode_mlp_depth}")
            print(f"  gamma: {ode_gamma}, solver: {ode_solver}, num_steps: {ode_num_steps}")
            print(f"  alpha_0 (fixed gating): {alpha_0}")
        print(f"  alpha_mode: {ode_alpha_mode}")

        ode_patcher = patch_vllm_for_ode(
            llm=llm,
            d_model=d_model,
            ode_checkpoint_path=ode_checkpoint,
            state_dim=ode_state_dim,
            hidden_dim=ode_hidden_dim,
            mlp_depth=ode_mlp_depth,
            gamma=ode_gamma,
            solver=ode_solver,
            num_steps=ode_num_steps,
            alpha_0=alpha_0,
            alpha_mode=ode_alpha_mode,
            prompt_mode=ode_prompt_mode,
            debug=ode_debug,
            debug_save_path=ode_debug_path,
            debug_max_sequences=max_samples if max_samples else 100,
        )

        dataset_module = get_dataset(template_obj, model_args, data_args, training_args, "ppo", **tokenizer_module)
        train_dataset = dataset_module["train_dataset"]

        sampling_params_kwargs = dict(
            repetition_penalty=generating_args.repetition_penalty or 1.0,
            temperature=generating_args.temperature,
            top_p=generating_args.top_p or 1.0,
            top_k=generating_args.top_k or -1,
            stop_token_ids=template_obj.get_stop_token_ids(tokenizer),
            max_tokens=generating_args.max_new_tokens,
            skip_special_tokens=skip_special_tokens,
        )
        lora_request = LoRARequest("default", 1, model_args.adapter_name_or_path[0]) if model_args.adapter_name_or_path is not None else None

        all_prompts, all_preds, all_labels = [], [], []
        all_samples_preds = []
        all_metas = []  # Store meta data if available

        for i in tqdm(range(0, len(train_dataset), batch_size), desc="ODE vLLM Inference"):
            vllm_inputs, prompts, labels, metas = [], [], [], []
            batch = train_dataset[i : min(i + batch_size, len(train_dataset))]

            ode_patcher.reset_states()

            for j in range(len(batch["input_ids"])):
                vllm_inputs.append({"prompt_token_ids": batch["input_ids"][j]})
                prompts.append(tokenizer.decode(batch["input_ids"][j], skip_special_tokens=skip_special_tokens))
                labels.append(
                    tokenizer.decode(
                        list(filter(lambda x: x != IGNORE_INDEX, batch["labels"][j])),
                        skip_special_tokens=skip_special_tokens,
                    )
                )
                # Extract meta data if available
                if "meta" in batch and batch["meta"][j] is not None:
                    metas.append(batch["meta"][j])
                else:
                    metas.append(None)

            batch_samples = [[] for _ in range(len(vllm_inputs))]
            for sample_idx in range(num_samples):
                if sample_idx > 0:
                    ode_patcher.reset_states()
                sampling_params = SamplingParams(**sampling_params_kwargs, seed=_get_sample_seed(seed, sample_idx))
                results = llm.generate(vllm_inputs, sampling_params, lora_request=lora_request)
                preds = [result.outputs[0].text for result in results]

                # Save generated text to debug records (for first sample only)
                if ode_debug and sample_idx == 0:
                    for input_idx, result in enumerate(results):
                        # Use request_id as seq_id (vLLM assigns sequential IDs)
                        try:
                            seq_id = int(result.request_id)
                            ode_patcher.set_generated_text(seq_id, result.outputs[0].text)
                            # Also store token ids/tokens for aligned visualization
                            if hasattr(result.outputs[0], "token_ids") and result.outputs[0].token_ids is not None:
                                ode_patcher.set_generated_tokens(seq_id, result.outputs[0].token_ids, tokenizer)
                        except:
                            pass  # Skip if request_id is not convertible

                for input_idx, pred in enumerate(preds):
                    batch_samples[input_idx].append(pred)

            if num_samples > 1:
                final_preds = []
                for samples in batch_samples:
                    voted_answer = _majority_vote(samples)
                    if voted_answer is not None:
                        final_preds.append(f"\\boxed{{{voted_answer}}}")
                    else:
                        final_preds.append(samples[0])
            else:
                final_preds = [samples[0] for samples in batch_samples]

            all_prompts.extend(prompts)
            all_preds.extend(final_preds)
            all_labels.extend(labels)
            all_samples_preds.extend(batch_samples)
            all_metas.extend(metas)
            gc.collect()

    else:
        # Standard vLLM inference
        # For full fine-tuned models (no adapter), convert checkpoint if needed
        vllm_model_path = model_args.model_name_or_path
        if model_args.adapter_name_or_path is None:
            vllm_model_path = _convert_checkpoint_for_vllm(model_args.model_name_or_path)

        engine_args = {
            "model": vllm_model_path,
            "trust_remote_code": True,
            "dtype": model_args.infer_dtype,
            "max_model_len": cutoff_len + max_new_tokens,
            "tensor_parallel_size": (get_device_count() // pipeline_parallel_size) or 1,
            "pipeline_parallel_size": pipeline_parallel_size,
            "disable_log_stats": True,
            "enable_lora": model_args.adapter_name_or_path is not None,
        }
        if template_obj.mm_plugin.__class__.__name__ != "BasePlugin":
            engine_args["limit_mm_per_prompt"] = {"image": 4, "video": 2, "audio": 2}

        if isinstance(model_args.vllm_config, dict):
            engine_args.update(model_args.vllm_config)

        if is_gpt2_model:
            engine_args["dtype"] = "float32"
            model_args.infer_dtype = "float32"
            print("[vLLM INFO] Detected GPT-2 model, forcing fp32 for generation.")

        llm = LLM(**engine_args)

        # Patch for vanilla debug if enabled
        if vanilla_debug:
            if patch_vllm_for_vanilla_debug is None:
                raise ImportError("vllm_vanilla_patch.py is required for vanilla_debug. Please ensure it's in the same directory.")
            print("=" * 70)
            print("Vanilla debug mode enabled - recording hidden states")
            print("=" * 70)
            vanilla_patcher = patch_vllm_for_vanilla_debug(
                llm=llm,
                debug=vanilla_debug,
                debug_save_path=vanilla_debug_path,
                debug_max_sequences=max_samples if max_samples else 100,
                debug_precision="float16",
            )

        # load datasets
        dataset_module = get_dataset(template_obj, model_args, data_args, training_args, "ppo", **tokenizer_module)
        train_dataset = dataset_module["train_dataset"]

        sampling_params_kwargs = dict(
            repetition_penalty=generating_args.repetition_penalty or 1.0,
            temperature=generating_args.temperature,
            top_p=generating_args.top_p or 1.0,
            top_k=generating_args.top_k or -1,
            stop_token_ids=template_obj.get_stop_token_ids(tokenizer),
            max_tokens=generating_args.max_new_tokens,
            skip_special_tokens=skip_special_tokens,
        )
        if model_args.adapter_name_or_path is not None:
            lora_request = LoRARequest("default", 1, model_args.adapter_name_or_path[0])
        else:
            lora_request = None

        # Store all results in these lists
        all_prompts, all_preds, all_labels = [], [], []
        all_samples_preds = []  # Store all predictions for each sample (for num_samples > 1)
        all_metas = []  # Store meta data if available
        need_video_kwargs = _need_video_kwargs(template)

        # Add batch process to avoid the issue of too many files opened
        for i in tqdm(range(0, len(train_dataset), batch_size), desc="Processing batched inference"):
            vllm_inputs, prompts, labels, metas = [], [], [], []
            batch = train_dataset[i : min(i + batch_size, len(train_dataset))]

            for j in range(len(batch["input_ids"])):
                if batch["images"][j] is not None:
                    image = batch["images"][j]
                    multi_modal_data = {
                        "image": template_obj.mm_plugin._regularize_images(
                            image, image_max_pixels=image_max_pixels, image_min_pixels=image_min_pixels
                        )["images"]
                    }
                elif batch["videos"][j] is not None:
                    video_metadata, video_metadata_kwargs = None, None
                    video = batch["videos"][j]
                    multi_modal_data = {
                        "video": template_obj.mm_plugin._regularize_videos(
                            video,
                            image_max_pixels=image_max_pixels,
                            image_min_pixels=image_min_pixels,
                            video_fps=video_fps,
                            video_maxlen=video_maxlen,
                        )["videos"]
                    }
                    if need_video_kwargs:
                        container = av.open(video[0], "r")
                        video_stream = next(stream for stream in container.streams if stream.type == "video")
                        sampling_indices = template_obj.mm_plugin._get_video_sample_indices(
                            video_stream, video_fps, video_maxlen
                        )
                        total_frames = video_stream.frames
                        video_metadata_kwargs = {
                            "fps": getattr(tokenizer_module["processor"], "video_fps", 24.0),
                            "do_sample_frames": False,
                            "total_num_frames": total_frames,
                        }
                        video_metadata = dict(
                            fps=video_fps,
                            frames_indices=sampling_indices,
                            total_num_frames=total_frames,
                            video_backend="opencv",
                        )
                        multi_modal_data["video"] = (multi_modal_data["video"], video_metadata)
                elif batch["audios"][j] is not None:
                    audio = batch["audios"][j]
                    audio_data = template_obj.mm_plugin._regularize_audios(
                        audio,
                        sampling_rate=16000,
                    )
                    multi_modal_data = {"audio": zip(audio_data["audios"], audio_data["sampling_rates"])}
                else:
                    multi_modal_data = None

                vllm_input_data = {"prompt_token_ids": batch["input_ids"][j], "multi_modal_data": multi_modal_data}
                if "video_metadata_kwargs" in locals() and video_metadata_kwargs is not None:
                    vllm_input_data["mm_processor_kwargs"] = video_metadata_kwargs

                vllm_inputs.append(vllm_input_data)
                prompts.append(tokenizer.decode(batch["input_ids"][j], skip_special_tokens=skip_special_tokens))
                labels.append(
                    tokenizer.decode(
                        list(filter(lambda x: x != IGNORE_INDEX, batch["labels"][j])),
                        skip_special_tokens=skip_special_tokens,
                    )
                )
                # Extract meta data if available
                if "meta" in batch and batch["meta"][j] is not None:
                    metas.append(batch["meta"][j])
                else:
                    metas.append(None)

            # Generate num_samples times for self-consistency
            batch_samples = [[] for _ in range(len(vllm_inputs))]  # Store all samples for each input
            for sample_idx in range(num_samples):
                sampling_params = SamplingParams(**sampling_params_kwargs, seed=_get_sample_seed(seed, sample_idx))
                results = llm.generate(vllm_inputs, sampling_params, lora_request=lora_request)
                preds = [result.outputs[0].text for result in results]

                # Save generated text to debug records (for first sample only)
                if vanilla_debug and sample_idx == 0:
                    for input_idx, result in enumerate(results):
                        try:
                            seq_id = int(result.request_id)
                            vanilla_patcher.set_generated_text(seq_id, result.outputs[0].text)
                        except:
                            pass

                # Store predictions for each input
                for input_idx, pred in enumerate(preds):
                    batch_samples[input_idx].append(pred)

            # Perform majority voting if num_samples > 1
            if num_samples > 1:
                final_preds = []
                for samples in batch_samples:
                    voted_answer = _majority_vote(samples)
                    # Use voted answer if available, otherwise use first sample
                    if voted_answer is not None:
                        # Reconstruct prediction with voted answer
                        final_preds.append(f"\\boxed{{{voted_answer}}}")
                    else:
                        final_preds.append(samples[0])
            else:
                final_preds = [samples[0] for samples in batch_samples]

            # Accumulate results
            all_prompts.extend(prompts)
            all_preds.extend(final_preds)
            all_labels.extend(labels)
            all_samples_preds.extend(batch_samples)
            all_metas.extend(metas)
            gc.collect()

    if ode_patcher is not None and ode_debug:
        ode_patcher.save_debug()

    if vanilla_patcher is not None and vanilla_debug:
        vanilla_patcher.save_debug()

    # Write all results (including all samples if num_samples > 1)
    with open(save_path, "w", encoding="utf-8") as f:
        for idx, (text, pred, label, samples, meta) in enumerate(zip(all_prompts, all_preds, all_labels, all_samples_preds, all_metas)):
            result_entry = {
                "prompt": text,
                "predict": pred,
                "label": label
            }
            # Add meta data if available
            if meta is not None:
                result_entry["meta"] = meta
            # Add all samples if num_samples > 1
            if num_samples > 1:
                result_entry["all_samples"] = samples
                result_entry["num_samples"] = num_samples
            f.write(json.dumps(result_entry, ensure_ascii=False) + "\n")

    print("*" * 70)
    print(f"{len(all_prompts)} total generated results have been saved at {save_path}.")
    if num_samples > 1:
        print(f"Self-consistency enabled: {num_samples} samples per input with majority voting")
    print("*" * 70)

    # Calculate and save accuracy
    accuracy_results = _calculate_accuracy(all_preds, all_labels)
    sampling_metrics = _calculate_sampling_metrics(all_samples_preds, all_labels, num_samples)

    # Save accuracy results
    if output_dir is not None:
        accuracy_path = os.path.join(output_dir, "predict_results.json")
        details_path = os.path.join(output_dir, "accuracy_details.jsonl")
    else:
        accuracy_path = "predict_results.json"
        details_path = "accuracy_details.jsonl"

    # Save summary with sampling parameters
    summary = {k: v for k, v in accuracy_results.items() if k != "details"}
    summary.update(sampling_metrics)
    # Add sampling parameters to summary
    summary["sampling_parameters"] = {
        "temperature": temperature,
        "top_p": top_p,
        "top_k": top_k,
        "max_new_tokens": max_new_tokens,
        "repetition_penalty": repetition_penalty,
        "num_samples": num_samples,
        "do_sample": do_sample if do_sample is not None else (temperature > 0),
        "seed": seed,
    }
    with open(accuracy_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    # Save details
    with open(details_path, "w", encoding="utf-8") as f:
        for detail in accuracy_results["details"]:
            f.write(json.dumps(detail, ensure_ascii=False) + "\n")

    print(f"\nAccuracy: {accuracy_results['accuracy']:.4f} ({accuracy_results['correct_count']}/{accuracy_results['total_count']})")
    print(
        f"Pass@{sampling_metrics['pass_k']}: "
        f"{sampling_metrics['pass_at_k']:.4f} "
        f"({sampling_metrics['pass_at_k_correct_count']}/{accuracy_results['total_count']})"
    )
    print(
        f"Sample accuracy: {sampling_metrics['sample_accuracy']:.4f} "
        f"({sampling_metrics['sample_correct_count']}/{sampling_metrics['sample_total_count']})"
    )
    print(
        f"Sampled answer entropy (mean): {sampling_metrics['sampled_answer_entropy_mean']:.4f} "
        f"(normalized {sampling_metrics['sampled_answer_entropy_mean_normalized']:.4f})"
    )
    print(f"Label extraction rate: {accuracy_results['label_extracted_count']}/{accuracy_results['total_count']}")
    print(f"Pred extraction rate: {accuracy_results['pred_extracted_count']}/{accuracy_results['total_count']}")
    if num_samples > 1:
        print(f"Self-consistency samples: {num_samples}")
    print(f"Results saved to {accuracy_path}")


if __name__ == "__main__":
    fire.Fire(vllm_infer)
