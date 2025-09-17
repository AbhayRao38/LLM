# Fast CSE Model Training Configuration

This directory contains the final model configuration from the latest training session.

## Model Specifications

- **Model Type:** SimpleGPT
- **Parameters:** 19,053,568 (19.05M)
- **Architecture:** 6 layers, 512 hidden dimensions, 8 attention heads
- **Vocabulary:** 34 character-level tokens
- **Training:** 1 epoch on 79.6MB CS corpus
- **Performance:** 3.34 perplexity

## Files

- `config.json` - Model architecture and training metadata
- `vocab.json` - Character-level vocabulary (34 tokens)
- `model.pt` - Model weights (excluded from git due to 72MB size)

## Usage

This model can be loaded and used with the evaluation scripts in the `src/` directory.

## Training Details

- **Date:** September 17, 2025
- **Corpus:** cse_corpus_robust.txt (79.6MB)
- **Training Loss:** 1.441
- **Validation Loss:** 1.207
- **Hardware:** RTX 4060 Laptop GPU