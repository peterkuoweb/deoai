import torch
import os
from deo_ai.src.model import DeoGPT
from deo_ai.src.tokenizer import CharTokenizer
from deo_ai.src import config

device = 'cuda' if torch.cuda.is_available() else 'cpu'

def load_model(model_path='deo_model.pth', vocab_path='deo_ai/out/vocab.json'):
    if not os.path.exists(model_path) or not os.path.exists(vocab_path):
        raise FileNotFoundError("Model or vocab file not found. Please run train.py first.")

    # Load Tokenizer
    tokenizer = CharTokenizer()
    tokenizer.load_vocab(vocab_path)
    vocab_size = tokenizer.vocab_size

    # Load Model
    model = DeoGPT(vocab_size, config.N_EMBD, config.N_HEAD, config.N_LAYER, config.BLOCK_SIZE, config.DROPOUT)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()

    return model, tokenizer

def generate_text(model, tokenizer, prompt, max_new_tokens=100):
    # Encode prompt
    encoded = tokenizer.encode(prompt)
    if not encoded:
        return ""

    idx = torch.tensor(encoded, dtype=torch.long, device=device).unsqueeze(0) # (1, T)

    # Generate
    generated_idx = model.generate(idx, max_new_tokens)

    # Decode
    return tokenizer.decode(generated_idx[0])

if __name__ == "__main__":
    try:
        print("Loading Deo AI...")
        model, tokenizer = load_model()

        prompt = "def"
        print(f"\nPrompt: {prompt}")
        output = generate_text(model, tokenizer, prompt, max_new_tokens=200)
        print(f"Deo Generated:\n{output}")

        prompt_creative = "Alice"
        print(f"\nPrompt: {prompt_creative}")
        output = generate_text(model, tokenizer, prompt_creative, max_new_tokens=200)
        print(f"Deo Generated:\n{output}")
    except FileNotFoundError as e:
        print(e)
