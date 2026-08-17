"""
Token Alignment utilities for GPT-2 Autoregressive Causal Language Modeling.
Optimizes label alignment, position alignment, and loss masking across tokenized sequences.
"""
from typing import Tuple, Dict, Any
import torch


def align_tokens_for_causal_lm(
    input_ids: torch.Tensor,
    labels: torch.Tensor = None,
    pad_token_id: int = 50256
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Optimizes token alignment for GPT-2 causal language prediction:
    - Shifts logits right by 1 position (dropping the final token prediction)
    - Shifts targets left by 1 position (dropping the initial input token)
    - Generates attention mask for valid non-padded tokens
    
    Args:
        input_ids: Tensor of shape (batch_size, sequence_length)
        labels: Tensor of shape (batch_size, sequence_length) or None (uses input_ids)
        pad_token_id: Token ID used for padding
        
    Returns:
        inputs: Input token tensor of shape (batch_size, sequence_length - 1)
        targets: Target token tensor of shape (batch_size, sequence_length - 1)
        mask: Valid loss evaluation mask of shape (batch_size, sequence_length - 1)
    """
    if labels is None:
        labels = input_ids.clone()
        
    # Input tokens exclude the last token: [0 ... T-2]
    inputs = input_ids[:, :-1].contiguous()
    
    # Target tokens shift by +1 position: [1 ... T-1]
    targets = labels[:, 1:].contiguous()
    
    # Create evaluation mask (1 for valid target tokens, 0 for pad/ignored tokens)
    mask = (targets != pad_token_id) & (targets != -100)
    mask = mask.to(torch.float32)
    
    return inputs, targets, mask


def shift_logits_and_labels(
    logits: torch.Tensor,
    labels: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Shifts output prediction logits and target labels for loss & accuracy alignment.
    
    Args:
        logits: Tensor of shape (batch_size, sequence_length, vocab_size)
        labels: Tensor of shape (batch_size, sequence_length)
        
    Returns:
        shift_logits: Tensor of shape (batch_size * (seq_len - 1), vocab_size)
        shift_labels: Tensor of shape (batch_size * (seq_len - 1),)
    """
    # Shift logits: drop last time-step
    shift_logits = logits[:, :-1, :].contiguous().view(-1, logits.size(-1))
    
    # Shift labels: drop first time-step
    shift_labels = labels[:, 1:].contiguous().view(-1)
    
    return shift_logits, shift_labels
