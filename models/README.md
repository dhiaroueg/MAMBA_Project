# models/

This directory stores MAMBA model checkpoints.

After training, you will find:
- `mamba_best/`          — Best checkpoint by validation loss
- `mamba_epoch01/`       — Checkpoint after epoch 1
- `mamba_epoch02/`       — etc.

Each checkpoint directory contains:
- `mamba_weights.pt`     — Full model state dict
- `config.json`          — Tokenizer configuration
- `vocab.json`           — Vocabulary
- `merges.txt`           — BPE merge rules
