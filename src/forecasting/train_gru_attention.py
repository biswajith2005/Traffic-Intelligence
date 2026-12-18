"""Fit fresh attention weights with the ordinary GRU training protocol."""
import torch

from .gru_attention_model import AttentionConfig, AttentionGRU, CHECKPOINT, OUTPUT
from .train_gru import train


if __name__ == "__main__":
    torch.backends.cuda.enable_cudnn_sdp(False)
    train(AttentionGRU, AttentionConfig(), CHECKPOINT, OUTPUT, max_epochs=12, cpu_threads=1)
