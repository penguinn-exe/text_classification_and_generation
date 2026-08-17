"""
Tests for GPT-2 Predictor on Wikitext-2 module.
"""
import pytest
import torch
import numpy as np
from src.gpt2_wikitext import (
    align_tokens_for_causal_lm,
    shift_logits_and_labels
)
from src.utils.metrics import compute_perplexity, compute_top_k_accuracy


def test_align_tokens_for_causal_lm():
    # Sequence length 6
    input_ids = torch.tensor([[101, 2005, 1037, 2742, 1012, 50256]])
    inputs, targets, mask = align_tokens_for_causal_lm(input_ids, pad_token_id=50256)
    
    assert inputs.shape == (1, 5)
    assert targets.shape == (1, 5)
    # Check input drops last token (50256)
    assert torch.equal(inputs[0], torch.tensor([101, 2005, 1037, 2742, 1012]))
    # Check target shifts left (drops initial token 101)
    assert torch.equal(targets[0], torch.tensor([2005, 1037, 2742, 1012, 50256]))
    # Check mask sets pad token target to 0.0
    assert torch.equal(mask[0], torch.tensor([1.0, 1.0, 1.0, 1.0, 0.0]))


def test_compute_perplexity():
    loss = 2.302585  # ln(10)
    ppl = compute_perplexity(loss)
    assert np.isclose(ppl, 10.0, atol=1e-3)


def test_compute_top_k_accuracy():
    # 2 tokens, vocabulary size 5
    logits = np.array([
        [0.1, 0.2, 0.8, 0.5, 0.3], # top-1 index is 2
        [0.9, 0.1, 0.2, 0.3, 0.4]  # top-1 index is 0
    ])
    targets = np.array([2, 4]) # Token 1 target = 2 (correct), Token 2 target = 4 (top-2, index 4 is 2nd highest logits)
    
    accs = compute_top_k_accuracy(logits, targets, ks=[1, 2])
    assert accs["top_1_accuracy"] == 0.5
    assert accs["top_2_accuracy"] == 1.0
