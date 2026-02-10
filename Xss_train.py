from tensorflow.keras.callbacks import EarlyStopping

# Load merged XSS datasets
df1 = pd.read_csv("xss_kaggle.csv")
data = pd.concat(df1)

# Tokenization
tokenizer = Tokenizer(num_words=6000, oov_token="<OOV>")
tokenizer.fit_on_texts(data["payload"])
X = pad_sequences(
    tokenizer.texts_to_sequences(data["payload"]),
    maxlen=120
)
y = data["label"]

# Model
model = Sequential([
    Embedding(6000, 128, input_length=120),
    Bidirectional(LSTM(64)),
    Dense(1, activation="sigmoid")
])

model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

early_stop = EarlyStopping(patience=2, restore_best_weights=True)

model.fit(
    X, y,
    epochs=10,
    validation_split=0.2,
    callbacks=[early_stop]
)
