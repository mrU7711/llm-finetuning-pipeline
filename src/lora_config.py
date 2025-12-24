"""LoRA adapter configuration."""

from peft import LoraConfig, TaskType, get_peft_model


def create_lora_config(r=16, alpha=32, dropout=0.05, target_modules=None):
    """Create LoRA configuration."""
    if target_modules is None:
        target_modules = ["q_proj", "v_proj"]
    return LoraConfig(
        r=r, lora_alpha=alpha, lora_dropout=dropout,
        target_modules=target_modules,
        task_type=TaskType.CAUSAL_LM, bias="none",
    )


def apply_lora(model, lora_config):
    """Apply LoRA adapters to the model."""
    model = get_peft_model(model, lora_config)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"Trainable: {trainable:,} / {total:,} ({100*trainable/total:.2f}%)")
    return model
