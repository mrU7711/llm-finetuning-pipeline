"""Tests for dataset preparation."""

import pytest
from src.dataset_prep import load_instruction_data, format_instruction


class TestDatasetPrep:
    def test_load_data(self):
        data = load_instruction_data("data/sample_instructions.json")
        assert len(data) == 5
        assert "instruction" in data[0]

    def test_format(self):
        item = {"instruction": "Hello", "output": "World"}
        text = format_instruction(item)
        assert "Hello" in text
        assert "World" in text
