# Deo AI

Deo is a Transformer-based Language Model trained from scratch to demonstrate the fundamentals of Generative AI. It is designed to understand both creative text and Python code.

## Project Structure

- `deo_ai/data/`: Contains the training data (`input.txt`).
- `deo_ai/src/`: Source code.
  - `app.py`: Flask Web Application.
  - `model.py`: The Transformer architecture (DeoGPT).
  - `tokenizer.py`: Character-level tokenizer.
  - `train.py`: Training loop.
  - `generate.py`: Inference script.
  - `templates/`: HTML templates for the web interface.

## How to Run

### Prerequisites
```bash
pip install torch numpy flask
```

### 1. Train the Model
You must train the model first to generate the weights (`deo_model.pth`):
```bash
PYTHONPATH=. python3 deo_ai/src/train.py
```

### 2. Run the Web Interface
Start the Flask web server to chat with Deo in a browser:
```bash
PYTHONPATH=. python3 deo_ai/src/app.py
```
Open your browser and navigate to `http://127.0.0.1:5000`.

### 3. CLI Chat
Alternatively, to see Deo generate text in the terminal:
```bash
PYTHONPATH=. python3 deo_ai/src/generate.py
```

## Architecture
Deo uses a Multi-Head Self-Attention mechanism (GPT style) to predict the next character in a sequence.
- **Embeddings**: Token and Positional embeddings.
- **Blocks**: Series of Transformer blocks with LayerNorm, Multi-Head Attention, and FeedForward layers.
- **Heads**: 4 attention heads to capture different relationships in the data.

## Future Improvements
To make Deo "better than other AIs", you would need to:
1. **Scale Up**: Increase `n_layer` (e.g. to 12-96), `n_head`, and `n_embd`.
2. **More Data**: Train on terabytes of internet text and code.
3. **Tokenizer**: Switch to Byte-Pair Encoding (BPE) or Tiktoken.
