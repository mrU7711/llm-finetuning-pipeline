"""Quantization configuration for efficient training."""

import torch


def create_bnb_config(load_in_4bit=True, compute_dtype="float16", quant_type="nf4"):
    """Create BitsAndBytes quantization config."""
    try:
        from transformers import BitsAndBytesConfig
        dtype = torch.float16 if compute_dtype == "float16" else torch.bfloat16
        return BitsAndBytesConfig(
            load_in_4bit=load_in_4bit,
            bnb_4bit_compute_dtype=dtype,
            bnb_4bit_quant_type=quant_type,
            bnb_4bit_use_double_quant=True,
        )
    except ImportError:
        print("bitsandbytes not available, skipping quantization")
        return None
