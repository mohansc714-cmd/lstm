from flask import Flask, render_template, request, jsonify
import tensorflow as tf
import numpy as np
import pickle
from tensorflow.keras.preprocessing.sequence import pad_sequences
import os

app = Flask(__name__)

# Global variables for model and tokenizer
model = None
tokenizer = None
max_sequence_len = None

def load_resources():
    global model, tokenizer, max_sequence_len
    try:
        model = tf.keras.models.load_model('resume_lstm_model.h5')
        with open('tokenizer.pickle', 'rb') as handle:
            tokenizer = pickle.load(handle)
        with open('metadata.pickle', 'rb') as handle:
            metadata = pickle.load(handle)
            max_sequence_len = metadata['max_sequence_len']
        print("Resources loaded successfully.")
    except Exception as e:
        print(f"Error loading resources: {e}")

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if model is None:
        load_resources()
        
    data = request.get_json()
    seed_text = data.get('seed_text', '')
    next_words = data.get('next_words', 1)
    
    if not seed_text:
        return jsonify({'suggestion': ''})

    for _ in range(next_words):
        token_list = tokenizer.texts_to_sequences([seed_text])[0]
        token_list = pad_sequences([token_list], maxlen=max_sequence_len-1, padding='pre')
        predicted = model.predict(token_list, verbose=0)
        predicted_index = np.argmax(predicted, axis=-1)[0]
        
        output_word = ""
        for word, index in tokenizer.word_index.items():
            if index == predicted_index:
                output_word = word
                break
        seed_text += " " + output_word
        
    suggestion = seed_text.split()[-1] if seed_text else ""
    return jsonify({'suggestion': suggestion, 'full_text': seed_text})

if __name__ == '__main__':
    load_resources()
    app.run(debug=True, port=5000)
