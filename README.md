# LLM Fine-tuning Pipeline

A pipeline for fine-tuning large language models using LoRA (Low-Rank Adaptation) and 4-bit quantization for efficient training on consumer hardware.

## Project Structure

```
llm-finetuning-pipeline/
├── src/
│   ├── model_loader.py      # Model and tokenizer loading
│   ├── lora_config.py       # LoRA adapter configuration
│   ├── quantization.py      # 4-bit quantization setup
│   ├── dataset_prep.py      # Dataset formatting and tokenization
│   ├── trainer.py           # Training loop with HuggingFace Trainer
│   ├── inference.py         # Generation and inference
│   └── evaluate.py          # Perplexity and BLEU evaluation
├── tests/
│   ├── test_dataset.py
│   └── test_lora.py
├── config/config.yaml
├── data/sample_instructions.json
├── requirements.txt
└── README.md
```

## Installation

```bash
git clone https://github.com/mrU7711/llm-finetuning-pipeline.git
cd llm-finetuning-pipeline
pip install -r requirements.txt
```

## Usage

```bash
python -m src.trainer --config config/config.yaml
```

## Features

- LoRA (Low-Rank Adaptation) for parameter-efficient fine-tuning
- 4-bit NF4 quantization via bitsandbytes
- Custom instruction-following dataset formatting
- HuggingFace Trainer integration
- Perplexity evaluation

## License

MIT License
