"""Model and tokenizer loading utilities."""

from transformers import AutoModelForCausalLM, AutoTokenizer


def load_tokenizer(model_name):
    """Load tokenizer with padding token."""
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def load_model(model_name, quantization_config=None):
    """Load pretrained causal LM model."""
    kwargs = {"trust_remote_code": True}
    if quantization_config:
        kwargs["quantization_config"] = quantization_config
    model = AutoModelForCausalLM.from_pretrained(model_name, **kwargs)
    return model
