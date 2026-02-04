Advanced Multivariate Time Series Forecasting using Deep Learning with Attention

This project implements an end-to-end multivariate time series forecasting pipeline.A synthetic dataset with five correlated features and one target variable is generated.
Data is normalized and converted into fixed-length sequences for supervised learning.
A deep learning model using LSTM with an Attention mechanism is trained to capture long-term temporal dependencies. Early stopping is applied to avoid overfitting.
Model performance is evaluated using RMSE and MAE and compared against a traditional
SARIMAX statistical baseline. The deep learning model significantly outperforms the
baseline, demonstrating the effectiveness of attention-based sequence modeling.

The project is modular, reproducible, and suitable for real-world forecasting scenarios.