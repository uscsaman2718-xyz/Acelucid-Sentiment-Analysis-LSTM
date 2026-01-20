import tensorflow as tf
from tensorflow.keras.datasets import imdb
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense, Dropout

# 1. Dataset: Use IMDb dataset [cite: 44]
max_features = 10000  # Number of words to consider as features
maxlen = 200         # Cut texts after this number of words
(x_train, y_train), (x_test, y_test) = imdb.load_data(num_words=max_features)

# Preprocess: Pad sequences to ensure uniform input size [cite: 47]
x_train = pad_sequences(x_train, maxlen=maxlen)
x_test = pad_sequences(x_test, maxlen=maxlen)

# 2. Model: Build LSTM with Embedding [cite: 48]
model = Sequential([
    Embedding(max_features, 128, input_length=maxlen), # Embedding layer [cite: 48]
    LSTM(64, dropout=0.2, recurrent_dropout=0.2),      # LSTM layer [cite: 48]
    Dense(1, activation='sigmoid')                     # Binary sentiment output [cite: 49]
])

model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

# 3. Training & Evaluation [cite: 49]
print("Training the LSTM model...")
model.fit(x_train, y_train, epochs=3, batch_size=32, validation_data=(x_test, y_test))

# Save the trained model [cite: 58]
model.save('sentiment_model.h5')
print("Model saved as sentiment_model.h5")
