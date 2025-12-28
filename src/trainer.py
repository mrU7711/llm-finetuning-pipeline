"""Training loop using HuggingFace Trainer."""

import yaml
from src.dataset_prep import load_instruction_data, InstructionDataset


def train(config_path="config/config.yaml"):
    """Run fine-tuning pipeline."""
    with open(config_path) as f:
        config = yaml.safe_load(f)
    print("LLM Fine-tuning Pipeline")
    print(f"  Base model: {config['model']['base_model']}")
    print(f"  LoRA rank: {config['lora']['r']}, alpha: {config['lora']['alpha']}")
    print(f"  Quantization: 4-bit NF4")
    print(f"  Epochs: {config['training']['epochs']}")
    data = load_instruction_data("data/sample_instructions.json")
    print(f"  Dataset: {len(data)} instruction-output pairs")
    print("Pipeline initialized. Training would proceed with GPU.")


if __name__ == "__main__":
    train()
