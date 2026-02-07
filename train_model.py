import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense, Bidirectional, Dropout
import numpy as np
import pickle

def build_model(total_words, max_sequence_len):
    model = Sequential([
        Embedding(total_words, 100, input_length=max_sequence_len-1),
        Bidirectional(LSTM(150, return_sequences=True)),
        Dropout(0.2),
        LSTM(100),
        Dense(total_words/2, activation='relu'),
        Dense(total_words, activation='softmax')
    ])
    
    model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy'])
    return model

if __name__ == "__main__":
    print("Loading prepared data...")
    xs = np.load('xs.npy')
    ys = np.load('ys.npy')
    
    with open('metadata.pickle', 'rb') as handle:
        metadata = pickle.load(handle)
        
    total_words = metadata['total_words']
    max_sequence_len = metadata['max_sequence_len']
    
    # Slice data for faster training in this environment if needed
    #xs = xs[:10000]
    #ys = ys[:10000]
    
    print(f"Total words: {total_words}")
    print(f"Max sequence len: {max_sequence_len}")
    
    print("Building model...")
    model = build_model(total_words, max_sequence_len)
    model.summary()
    
    print("Starting training...")
    # Using small number of epochs for demonstration/speed
    history = model.fit(xs, ys, epochs=10, batch_size=64, verbose=1)
    
    print("Saving model...")
    model.save('resume_lstm_model.h5')
    print("Model saved as resume_lstm_model.h5")
