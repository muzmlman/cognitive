import pandas as pd
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, Bidirectional, LSTM, Dense

# Load dataset
df = pd.read_csv("sqli_dataset.csv")
df.columns = ["text", "label"]

# Tokenization
tokenizer = Tokenizer(num_words=5000, oov_token="<OOV>")
tokenizer.fit_on_texts(df["text"])
sequences = tokenizer.texts_to_sequences(df["text"])
X = pad_sequences(sequences, maxlen=100)
y = df["label"]

# Model
model = Sequential([
    Embedding(5000, 128, input_length=100),
    Bidirectional(LSTM(64)),
    Dense(1, activation='sigmoid')
])

model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)

# Training
history = model.fit(
    X, y,
    epochs=20,
    batch_size=64,
    validation_split=0.2
)
