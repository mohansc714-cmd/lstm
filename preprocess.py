import pandas as pd
import numpy as np
import re
from bs4 import BeautifulSoup
import pickle
import tensorflow as tf
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

def clean_text(text):
    # Remove HTML tags
    text = BeautifulSoup(text, "lxml").get_text()
    # Remove special characters and numbers
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    # Convert to lowercase
    text = text.lower()
    # Remove multiple spaces
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def prepare_data(csv_path, max_words=2000, max_sequence_len=20):
    print("Loading data...")
    df = pd.read_csv(csv_path)
    
    # Use a smaller subset for memory efficiency
    resumes = df['Resume_str'].astype(str).tolist()[:200]
    
    print("Cleaning text...")
    cleaned_resumes = [clean_text(r) for r in resumes]
    
    print("Tokenizing...")
    tokenizer = Tokenizer(num_words=max_words, oov_token='<OOV>')
    tokenizer.fit_on_texts(cleaned_resumes)
    
    total_words = min(len(tokenizer.word_index) + 1, max_words)
    
    input_sequences = []
    for line in cleaned_resumes:
        token_list = tokenizer.texts_to_sequences([line])[0]
        # Sliding window for sequences
        for i in range(1, len(token_list)):
            n_gram_sequence = token_list[max(0, i - max_sequence_len):i+1]
            input_sequences.append(n_gram_sequence)
            
    # Limit sequences to 20k
    if len(input_sequences) > 20000:
        input_sequences = input_sequences[:20000]
            
    print(f"Total sequences generated: {len(input_sequences)}")
    
    max_len = max([len(x) for x in input_sequences])
    input_sequences = np.array(pad_sequences(input_sequences, maxlen=max_len, padding='pre'))
    
    # Create predictors and label
    xs, labels = input_sequences[:,:-1], input_sequences[:,-1]
    # Ensure labels are within range
    labels = np.array([l if l < total_words else 0 for l in labels])
    ys = tf.keras.utils.to_categorical(labels, num_classes=total_words)
    
    # Save tokenizer
    with open('tokenizer.pickle', 'wb') as handle:
        pickle.dump(tokenizer, handle, protocol=pickle.HIGHEST_PROTOCOL)
        
    return xs, ys, total_words, max_len, tokenizer

if __name__ == "__main__":
    xs, ys, total_words, max_sequence_len, tokenizer = prepare_data('dataset/Resume/Resume.csv')
    print("Data preparation complete.")
    print(f"XS shape: {xs.shape}")
    print(f"YS shape: {ys.shape}")
    print(f"Total words: {total_words}")
    print(f"Max sequence length: {max_sequence_len}")
    
    # Save the prepared data for training
    np.save('xs.npy', xs)
    np.save('ys.npy', ys)
    with open('metadata.pickle', 'wb') as handle:
        pickle.dump({'total_words': total_words, 'max_sequence_len': max_sequence_len}, handle)
