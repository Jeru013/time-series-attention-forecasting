import pandas as pd
from tensorflow.keras.callbacks import EarlyStopping

from preprocessing import preprocess
from model import build_model

# Load dataset
df = pd.read_csv("time_series.csv")

# Preprocess data
X_train, y_train, X_val, y_val, X_test, y_test, scaler = preprocess(df)

# Build model
model = build_model(input_shape=X_train.shape[1:])

# Early stopping to avoid overfitting
early_stop = EarlyStopping(
    monitor="val_loss",
    patience=5,
    restore_best_weights=True
)

# Train model
history = model.fit(
    X_train,
    y_train,
    validation_data=(X_val, y_val),
    epochs=50,
    batch_size=32,
    callbacks=[early_stop],
    verbose=1
)

# Save trained model
model.save("attention_model.h5")
