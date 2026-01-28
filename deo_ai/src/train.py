import torch
import os
from deo_ai.src.model import DeoGPT
from deo_ai.src.tokenizer import CharTokenizer
from deo_ai.src import config

device = 'cuda' if torch.cuda.is_available() else 'cpu'

torch.manual_seed(1337)

# Load Data
with open('deo_ai/data/input.txt', 'r', encoding='utf-8') as f:
    text = f.read()

# Prepare Tokenizer
tokenizer = CharTokenizer()
tokenizer.train(text)
vocab_size = tokenizer.vocab_size

# Save Tokenizer Vocabulary
os.makedirs('deo_ai/out', exist_ok=True)
tokenizer.save_vocab('deo_ai/out/vocab.json')

# Encode Data
data = torch.tensor(tokenizer.encode(text), dtype=torch.long)
n = int(0.9 * len(data))
train_data = data[:n]
val_data = data[n:]

# Data Loader
def get_batch(split):
    data_source = train_data if split == 'train' else val_data
    ix = torch.randint(len(data_source) - config.BLOCK_SIZE, (config.BATCH_SIZE,))
    x = torch.stack([data_source[i:i+config.BLOCK_SIZE] for i in ix])
    y = torch.stack([data_source[i+1:i+config.BLOCK_SIZE+1] for i in ix])
    x, y = x.to(device), y.to(device)
    return x, y

# Estimate Loss
@torch.no_grad()
def estimate_loss(model):
    out = {}
    model.eval()
    for split in ['train', 'val']:
        losses = torch.zeros(config.EVAL_ITERS)
        for k in range(config.EVAL_ITERS):
            X, Y = get_batch(split)
            logits, loss = model(X, Y)
            losses[k] = loss.item()
        out[split] = losses.mean()
    model.train()
    return out

# Instantiate Model
print(f"Initializing DeoGPT on {device}...")
model = DeoGPT(vocab_size, config.N_EMBD, config.N_HEAD, config.N_LAYER, config.BLOCK_SIZE, config.DROPOUT)
m = model.to(device)

# Optimizer
optimizer = torch.optim.AdamW(model.parameters(), lr=config.LEARNING_RATE)

# Training Loop
print("Starting training...")
for iter in range(config.MAX_ITERS):

    # Evaluate occasionally
    if iter % config.EVAL_INTERVAL == 0 or iter == config.MAX_ITERS - 1:
        losses = estimate_loss(model)
        print(f"step {iter}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}")

    # Sample batch
    xb, yb = get_batch('train')

    # Forward pass
    logits, loss = model(xb, yb)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()

# Save Model
print("Training complete. Saving model...")
torch.save(model.state_dict(), 'deo_model.pth')
print("Model saved to deo_model.pth")
