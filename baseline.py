import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX
from sklearn.metrics import mean_squared_error, mean_absolute_error

df = pd.read_csv("time_series.csv")

split = int(0.85 * len(df))
train = df["target"][:split]
test = df["target"][split:]

model = SARIMAX(train, order=(1, 1, 1))
results = model.fit(disp=False)

preds = results.forecast(steps=len(test))

rmse = mean_squared_error(test, preds) ** 0.5
mae = mean_absolute_error(test, preds)

print("SARIMAX RMSE:", rmse)
print("SARIMAX MAE:", mae)
