"""Dataset preparation and formatting."""

import json


def load_instruction_data(filepath):
    """Load instruction-following dataset."""
    with open(filepath) as f:
        return json.load(f)


def format_instruction(item, template=None):
    """Format a single instruction-output pair."""
    if template is None:
        template = "### Instruction:\n{instruction}\n\n### Response:\n{output}"
    return template.format(**item)


def prepare_dataset(data, tokenizer, max_length=512):
    """Tokenize and prepare dataset for training."""
    formatted = [format_instruction(item) for item in data]
    encodings = tokenizer(
        formatted, truncation=True, padding="max_length",
        max_length=max_length, return_tensors="pt",
    )
    encodings["labels"] = encodings["input_ids"].clone()
    return encodings


class InstructionDataset:
    """PyTorch dataset for instruction tuning."""

    def __init__(self, data, tokenizer, max_length=512):
        self.data = data
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        text = format_instruction(self.data[idx])
        encoding = self.tokenizer(
            text, truncation=True, padding="max_length",
            max_length=self.max_length, return_tensors="pt",
        )
        return {k: v.squeeze(0) for k, v in encoding.items()}
