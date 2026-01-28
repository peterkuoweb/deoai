import torch

class CharTokenizer:
    def __init__(self):
        self.stoi = {}
        self.itos = {}
        self.vocab_size = 0

    def train(self, text):
        """Builds vocabulary from text."""
        chars = sorted(list(set(text)))
        self.vocab_size = len(chars)
        self.stoi = {ch: i for i, ch in enumerate(chars)}
        self.itos = {i: ch for i, ch in enumerate(chars)}
        print(f"Tokenizer trained. Vocab size: {self.vocab_size}")
        print(f"Vocabulary: {''.join(chars)}")

    def encode(self, text):
        """Converts a string to a list of integers. Ignores unknown characters."""
        return [self.stoi[c] for c in text if c in self.stoi]

    def decode(self, indices):
        """Converts a list of integers (or tensor) to a string."""
        if isinstance(indices, torch.Tensor):
            indices = indices.tolist()
        return ''.join([self.itos[i] for i in indices])

    def save_vocab(self, filepath):
        """Saves vocabulary to a file."""
        import json
        with open(filepath, 'w') as f:
            json.dump({'stoi': self.stoi, 'itos': self.itos}, f)

    def load_vocab(self, filepath):
        """Loads vocabulary from a file."""
        import json
        with open(filepath, 'r') as f:
            data = json.load(f)
            self.stoi = data['stoi']
            # Keys in JSON are always strings, convert back to int for itos
            self.itos = {int(k): v for k, v in data['itos'].items()}
            self.vocab_size = len(self.stoi)
