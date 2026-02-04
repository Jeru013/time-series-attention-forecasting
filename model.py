import tensorflow as tf
from tensorflow.keras.layers import LSTM, Dense, Attention, Input
from tensorflow.keras.models import Model

def build_model(input_shape):
    inputs = Input(shape=input_shape)

    lstm_out = LSTM(
        64,
        return_sequences=True,
        activation="tanh"
    )(inputs)

    attention_out = Attention()([lstm_out, lstm_out])

    dense_1 = Dense(32, activation="relu")(attention_out[:, -1, :])
    output = Dense(1)(dense_1)

    model = Model(inputs=inputs, outputs=output)

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss="mse"
    )

    return model
