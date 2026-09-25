import torch


class TIGERCollator:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def __call__(self, batch):
        encoded = [self.tokenizer.tokenize(example) for example in batch]
        return {
            key: torch.stack([row[key] for row in encoded], dim=0).contiguous()
            for key in encoded[0]
        }
