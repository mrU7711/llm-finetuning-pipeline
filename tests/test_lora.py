"""Tests for LoRA config."""

import pytest
from src.lora_config import create_lora_config


class TestLoRA:
    def test_config_creation(self):
        config = create_lora_config(r=8, alpha=16)
        assert config.r == 8
        assert config.lora_alpha == 16

    def test_default_targets(self):
        config = create_lora_config()
        assert "q_proj" in config.target_modules
        assert "v_proj" in config.target_modules
