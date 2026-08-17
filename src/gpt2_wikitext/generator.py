"""
GPT-2 Text Generation Interface.
"""
from typing import List
import torch
from transformers import GPT2LMHeadModel, GPT2Tokenizer


class GPT2TextGenerator:
    """
    GPT-2 Text Predictor & Generator with top-k, top-p sampling.
    """
    def __init__(self, model_name: str = "gpt2", device: str = "cuda" if torch.cuda.is_available() else "cpu"):
        self.device = device
        self.tokenizer = GPT2Tokenizer.from_pretrained(model_name)
        self.model = GPT2LMHeadModel.from_pretrained(model_name).to(device)
        self.model.eval()

    def generate(
        self,
        prompt: str,
        max_length: int = 50,
        num_return_sequences: int = 1,
        temperature: float = 0.7,
        top_k: int = 50,
        top_p: float = 0.95
    ) -> List[str]:
        """
        Generates text completions given a text prompt.
        """
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_length=max_length,
                num_return_sequences=num_return_sequences,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                do_sample=True,
                pad_token_id=self.tokenizer.eos_token_id
            )
            
        generated_texts = []
        for seq in outputs:
            text = self.tokenizer.decode(seq, skip_special_tokens=True)
            generated_texts.append(text)
            
        return generated_texts
