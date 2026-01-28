from flask import Flask, render_template, request, jsonify
from deo_ai.src.generate import load_model, generate_text
import torch

app = Flask(__name__)

# Load model globally
print("Loading Deo AI Model...")
model, tokenizer = load_model()
print("Model loaded.")

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/chat', methods=['POST'])
def chat():
    data = request.json
    prompt = data.get('prompt', '')

    if not prompt:
        return jsonify({'response': 'Please say something.'})

    # Simple prompt engineering to guide the model (heuristic)
    # The model was trained on "User: ... \nDeo: ..." format.
    formatted_prompt = f"User: {prompt}\nDeo:"

    response_text = generate_text(model, tokenizer, formatted_prompt, max_new_tokens=150)

    # Post-processing: Try to extract just the Deo part if it continues generating "User:"
    # We only want the text after "Deo:" and before the next "User:"
    # Since generate_text returns the full string including prompt, we slice it.

    # Wait, generate_text implementation in generate.py returns:
    # return tokenizer.decode(generated_idx[0])
    # It returns the WHOLE sequence (prompt + generation).

    # Let's adjust logic to strip the prompt if needed, or handle it here.
    # Actually, let's fix generate_text behavior or strip here.

    if response_text.startswith(formatted_prompt):
        response_text = response_text[len(formatted_prompt):]

    # Stop at next "User:"
    if "User:" in response_text:
        response_text = response_text.split("User:")[0]

    return jsonify({'response': response_text.strip()})

if __name__ == '__main__':
    app.run(debug=True, port=5000)
