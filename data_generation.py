import numpy as np
import pandas as pd

np.random.seed(42)

def generate_data(n_steps=6000):
    time = np.arange(n_steps)

    seasonal = np.sin(2 * np.pi * time / 50)
    trend = time * 0.0005
    noise = np.random.normal(0, 0.3, n_steps)

    feature_1 = seasonal
    feature_2 = np.roll(seasonal, 3)
    feature_3 = trend + np.random.normal(0, 0.05, n_steps)
    feature_4 = np.cumsum(np.random.normal(0, 0.02, n_steps))
    feature_5 = np.random.normal(0, 1, n_steps)

    target = (
        0.4 * feature_1 +
        0.3 * feature_2 +
        0.2 * feature_3 +
        0.1 * feature_4 +
        noise
    )

    data = pd.DataFrame({
        "f1": feature_1,
        "f2": feature_2,
        "f3": feature_3,
        "f4": feature_4,
        "f5": feature_5,
        "target": target
    })

    return data

if __name__ == "__main__":
    df = generate_data()
    df.to_csv("time_series.csv", index=False)
