import torch
import unittest
from deo_ai.src.model import DeoGPT

class TestDeoGPT(unittest.TestCase):
    def test_forward_pass(self):
        vocab_size = 100
        batch_size = 2
        block_size = 8
        model = DeoGPT(vocab_size=vocab_size, n_embd=32, n_head=2, n_layer=2, block_size=block_size)

        # Create dummy input
        idx = torch.randint(0, vocab_size, (batch_size, block_size))

        # Forward pass
        logits, loss = model(idx)

        self.assertEqual(logits.shape, (batch_size, block_size, vocab_size))
        self.assertIsNone(loss)

    def test_forward_pass_with_targets(self):
        vocab_size = 100
        batch_size = 2
        block_size = 8
        model = DeoGPT(vocab_size=vocab_size, n_embd=32, n_head=2, n_layer=2, block_size=block_size)

        idx = torch.randint(0, vocab_size, (batch_size, block_size))
        targets = torch.randint(0, vocab_size, (batch_size, block_size))

        logits, loss = model(idx, targets)

        # When targets are present, logits are flattened to (B*T, C)
        self.assertEqual(logits.shape, (batch_size * block_size, vocab_size))
        self.assertIsNotNone(loss)

if __name__ == '__main__':
    unittest.main()
