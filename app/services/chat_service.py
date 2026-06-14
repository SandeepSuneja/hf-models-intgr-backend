import os
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

# Full Qwen3-14B in 4-bit (~10 GB VRAM) fits RTX 4070 12 GB; BF16 needs ~30 GB.
_DEFAULT_MODEL = "Qwen/Qwen3-14B"
_MODEL_NAME = os.environ.get("CHAT_MODEL", _DEFAULT_MODEL)
_HF_TOKEN = os.environ.get("HF_TOKEN") or None
_MAX_NEW_TOKENS = int(os.environ.get("CHAT_MAX_NEW_TOKENS", "2048"))
_LOAD_IN_4BIT = os.environ.get("CHAT_LOAD_IN_4BIT", "true").lower() in ("1", "true", "yes")
_CPU_OFFLOAD = os.environ.get("CHAT_CPU_OFFLOAD", "false").lower() in ("1", "true", "yes")
_GPU_MEMORY_GIB = os.environ.get("CHAT_GPU_MEMORY_GIB", "10.5")

# Qwen3 thinking block ends with this token id (see model README).
_THINKING_END_TOKEN_ID = 151668

_tokenizer: AutoTokenizer | None = None
_model: AutoModelForCausalLM | None = None


def _resolve_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _is_awq_model() -> bool:
    return "AWQ" in _MODEL_NAME.upper()


def _prepare_gpu_for_chat() -> None:
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()


def _model_input_device(model: AutoModelForCausalLM) -> torch.device:
    if hasattr(model, "device") and model.device.type != "meta":
        return model.device
    return next(model.parameters()).device


def get_hardware_info() -> dict[str, Any]:
    """Report GPU/CPU status and whether the configured chat model can run."""
    device = _resolve_device()
    info: dict[str, Any] = {
        "chat_model": _MODEL_NAME,
        "load_in_4bit": _LOAD_IN_4BIT and not _is_awq_model(),
        "cpu_offload": _CPU_OFFLOAD,
        "gpu_memory_budget_gib": _GPU_MEMORY_GIB,
        "model_loaded": _model is not None,
        "device": device,
        "pytorch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "recommended_model": "Qwen/Qwen3-14B",
        "recommended_quantization": "4-bit (CHAT_LOAD_IN_4BIT=true) or Qwen/Qwen3-14B-AWQ",
        "notes": [],
    }

    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        total_gb = round(props.total_memory / (1024**3), 2)
        allocated_gb = round(torch.cuda.memory_allocated(0) / (1024**3), 2)
        info["gpu"] = {
            "name": torch.cuda.get_device_name(0),
            "vram_total_gb": total_gb,
            "vram_allocated_gb": allocated_gb,
            "cuda_version": torch.version.cuda,
        }
        if total_gb < 14 and not _LOAD_IN_4BIT and not _is_awq_model():
            info["notes"].append(
                f"GPU has {total_gb} GB VRAM. Enable 4-bit (CHAT_LOAD_IN_4BIT=true) or use Qwen/Qwen3-14B-AWQ."
            )
    else:
        info["notes"].append(
            "PyTorch CUDA is not available. Install the CUDA build of torch to use your RTX 4070. "
            "CPU inference with 14B is very slow and may exceed 32 GB RAM."
        )

    return info


def _load_model() -> tuple[AutoTokenizer, AutoModelForCausalLM]:
    global _tokenizer, _model
    if _tokenizer is not None and _model is not None:
        return _tokenizer, _model

    device = _resolve_device()
    load_kwargs: dict[str, Any] = {"token": _HF_TOKEN}

    if _is_awq_model():
        # Pre-quantized AWQ checkpoint (~10 GB VRAM). Requires autoawq on some transformers versions.
        load_kwargs["torch_dtype"] = "auto"
        load_kwargs["device_map"] = "auto" if device != "cpu" else "cpu"
    elif _LOAD_IN_4BIT and device == "cuda":
        _prepare_gpu_for_chat()
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
            llm_int8_enable_fp32_cpu_offload=_CPU_OFFLOAD,
        )
        load_kwargs["quantization_config"] = bnb_config
        if _CPU_OFFLOAD:
            load_kwargs["device_map"] = "auto"
            load_kwargs["max_memory"] = {
                0: f"{_GPU_MEMORY_GIB}GiB",
                "cpu": "24GiB",
            }
        else:
            # Keep the full quantized model on GPU 0 (required when CPU offload is disabled).
            load_kwargs["device_map"] = {"": 0}
    elif device == "cuda":
        load_kwargs["torch_dtype"] = torch.float16
        load_kwargs["device_map"] = "auto"
    else:
        load_kwargs["torch_dtype"] = torch.float32
        load_kwargs["device_map"] = "cpu"

    _tokenizer = AutoTokenizer.from_pretrained(_MODEL_NAME, token=_HF_TOKEN)
    _model = AutoModelForCausalLM.from_pretrained(_MODEL_NAME, **load_kwargs)
    _model.eval()
    return _tokenizer, _model


def _split_thinking(output_ids: list[int]) -> tuple[str | None, str]:
    try:
        index = len(output_ids) - output_ids[::-1].index(_THINKING_END_TOKEN_ID)
    except ValueError:
        return None, _tokenizer.decode(output_ids, skip_special_tokens=True).strip()

    thinking = _tokenizer.decode(output_ids[:index], skip_special_tokens=True).strip()
    content = _tokenizer.decode(output_ids[index:], skip_special_tokens=True).strip()
    return thinking or None, content


def chat(
    messages: list[dict[str, str]],
    *,
    max_new_tokens: int | None = None,
    enable_thinking: bool = False,
    temperature: float | None = None,
    top_p: float | None = None,
) -> dict[str, Any]:
    """
    Run a multi-turn chat completion (ChatGPT-style).

    ``messages`` is a list of ``{"role": "user"|"assistant"|"system", "content": "..."}``.
    """
    if not messages:
        raise ValueError("messages must contain at least one message.")

    tokenizer, model = _load_model()
    max_tokens = max_new_tokens if max_new_tokens is not None else _MAX_NEW_TOKENS

    if enable_thinking:
        temp = temperature if temperature is not None else 0.6
        top_p_val = top_p if top_p is not None else 0.95
    else:
        temp = temperature if temperature is not None else 0.7
        top_p_val = top_p if top_p is not None else 0.8

    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=enable_thinking,
    )
    model_inputs = tokenizer([text], return_tensors="pt").to(_model_input_device(model))

    with torch.inference_mode():
        generated_ids = model.generate(
            **model_inputs,
            max_new_tokens=max_tokens,
            do_sample=True,
            temperature=temp,
            top_p=top_p_val,
            top_k=20,
        )

    new_token_ids = generated_ids[0][len(model_inputs.input_ids[0]) :].tolist()
    thinking, content = _split_thinking(new_token_ids)

    assistant_message: dict[str, str] = {"role": "assistant", "content": content}
    if thinking:
        assistant_message["thinking"] = thinking

    return {
        "message": assistant_message,
        "model": _MODEL_NAME,
        "usage": {
            "prompt_tokens": len(model_inputs.input_ids[0]),
            "completion_tokens": len(new_token_ids),
        },
    }
