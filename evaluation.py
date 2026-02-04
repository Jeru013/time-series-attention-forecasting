import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, mean_absolute_error

from preprocessing import preprocess
from model import build_model

df = pd.read_csv("time_series.csv")

X_train, y_train, X_val, y_val, X_test, y_test, scaler = preprocess(df)

model = build_model(input_shape=X_train.shape[1:])
model.load_weights("attention_model.h5")

preds = model.predict(X_test).flatten()

rmse = mean_squared_error(y_test, preds) ** 0.5
mae = mean_absolute_error(y_test, preds)

print("Deep Learning RMSE:", rmse)
print("Deep Learning MAE:", mae)

plt.figure(figsize=(10, 4))
plt.plot(y_test[:200], label="Actual")
plt.plot(preds[:200], label="Predicted")
plt.title("Deep Learning Forecast vs Actual")
plt.legend()
plt.tight_layout()
plt.show()
