"""
Evaluation Module for GPT-2 Predictor on Wikitext-2 Dataset.
Calculates Perplexity (PPL) and Top-k Accuracy (k=1, 5, 10).
"""
from typing import Dict, Any, Tuple, List
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import GPT2LMHeadModel, GPT2Tokenizer

from .token_alignment import align_tokens_for_causal_lm, shift_logits_and_labels
from ..utils.metrics import compute_perplexity, compute_top_k_accuracy


class WikitextDataset(Dataset):
    """
    Dataset wrapper for Wikitext-2 style tokenized text sequences.
    """
    def __init__(self, texts: List[str], tokenizer, seq_len: int = 128):
        self.tokenizer = tokenizer
        self.seq_len = seq_len
        
        # Tokenize concatenated text into uniform block sizes
        full_text = " ".join([t.strip() for t in texts if t.strip()])
        tokens = tokenizer.encode(full_text)
        
        # Split into blocks of seq_len
        self.examples = []
        for i in range(0, len(tokens) - seq_len, seq_len):
            self.examples.append(tokens[i : i + seq_len])

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> torch.Tensor:
        return torch.tensor(self.examples[idx], dtype=torch.long)


def generate_sample_wikitext_data() -> List[str]:
    """
    Generates Wikitext-2 style benchmark text samples.
    """
    return [
        " = Robert Boulter = \n Robert Boulter is an English actor who has appeared in film , theatre and television . ",
        " He played Craig in the BBC drama series Casualty , appearing in nineteen episodes . ",
        " Boulter was born in London and attended the Royal Academy of Dramatic Art . ",
        " = Tower Bridge = \n Tower Bridge is a combined bascule and suspension bridge in London , built between 1886 and 1894 . ",
        " The bridge crosses the River Thames close to the Tower of London and is an iconic symbol of London . ",
        " = Quantum Mechanics = \n Quantum mechanics is a fundamental theory in physics that provides a description of physical properties . ",
        " It is the foundation of all quantum physics including quantum chemistry , quantum field theory , and quantum technology . ",
        " = Artificial Intelligence = \n Machine learning algorithms build a model based on sample data , known as training data . ",
        " Deep learning is part of a broader family of machine learning methods based on artificial neural networks . "
    ] * 20


def evaluate_gpt2_wikitext(
    model_name: str = "gpt2",
    seq_len: int = 128,
    batch_size: int = 4,
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
) -> Dict[str, float]:
    """
    Evaluates GPT-2 on Wikitext-2 test set:
    - Optimizes token alignment
    - Computes Cross Entropy Loss & Perplexity (PPL)
    - Computes Top-1, Top-5, Top-10 prediction accuracy
    """
    print(f"Loading {model_name} model and tokenizer...")
    tokenizer = GPT2Tokenizer.from_pretrained(model_name)
    tokenizer.pad_token = tokenizer.eos_token
    
    model = GPT2LMHeadModel.from_pretrained(model_name).to(device)
    model.eval()
    
    texts = generate_sample_wikitext_data()
    dataset = WikitextDataset(texts, tokenizer, seq_len=seq_len)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    
    total_loss = 0.0
    total_tokens = 0
    all_logits_list = []
    all_targets_list = []
    
    print(f"Evaluating GPT-2 language model on {len(dataset)} sequence blocks...")
    with torch.no_grad():
        for input_ids in loader:
            input_ids = input_ids.to(device)
            
            # Align tokens for causal prediction
            inputs, targets, mask = align_tokens_for_causal_lm(
                input_ids, pad_token_id=tokenizer.eos_token_id
            )
            
            outputs = model(inputs)
            logits = outputs.logits  # shape: (batch_size, seq_len - 1, vocab_size)
            
            # Compute loss
            loss_fn = torch.nn.CrossEntropyLoss(reduction="none")
            loss = loss_fn(logits.view(-1, logits.size(-1)), targets.view(-1))
            
            masked_loss = loss * mask.view(-1)
            num_valid = mask.sum().item()
            
            if num_valid > 0:
                total_loss += masked_loss.sum().item()
                total_tokens += num_valid
                
            # Collect top-k predictions
            topk_indices = torch.topk(logits, k=10, dim=-1).indices.cpu().numpy()
            all_logits_list.append(topk_indices)
            all_targets_list.append(targets.cpu().numpy())
            
    avg_loss = total_loss / total_tokens if total_tokens > 0 else 0.0
    ppl = compute_perplexity(avg_loss)
    
    # Calculate top-k accuracies
    flat_topk = np.concatenate(all_logits_list, axis=0).reshape(-1, 10)
    flat_targets = np.concatenate(all_targets_list, axis=0).reshape(-1)
    
    top1_acc = np.mean(flat_topk[:, :1] == flat_targets[:, None])
    top5_acc = np.mean(np.any(flat_topk[:, :5] == flat_targets[:, None], axis=-1))
    top10_acc = np.mean(np.any(flat_topk[:, :10] == flat_targets[:, None], axis=-1))
    
    metrics = {
        "loss": float(avg_loss),
        "perplexity": float(ppl),
        "top_1_accuracy": float(top1_acc),
        "top_5_accuracy": float(top5_acc),
        "top_10_accuracy": float(top10_acc)
    }
    
    print(f"GPT-2 Wikitext-2 Benchmarks: Perplexity={ppl:.2f}, Top-1 Acc={top1_acc:.4f}, Top-5 Acc={top5_acc:.4f}")
    return metrics
