"""
Prediction-layer models: LSTM, BiLSTM, GRU.

Plain recurrent stacks match the architecture diagram. Optional CNN +
attention follows Vishwas-yadav/workload_prediction.
"""

from __future__ import annotations

import tensorflow as tf
from tensorflow.keras import backend as K
from tensorflow.keras.layers import (
    GRU,
    LSTM,
    Activation,
    Bidirectional,
    Conv1D,
    Dense,
    Dropout,
    Flatten,
    Input,
    Lambda,
    MaxPooling1D,
    Permute,
    RepeatVector,
    multiply,
)
from tensorflow.keras.models import Model, Sequential


def _attention_block(seq_out, units: int):
    attention = Dense(1, activation="relu")(seq_out)
    attention = Flatten()(attention)
    attention = Activation("softmax")(attention)
    attention = RepeatVector(units)(attention)
    attention = Permute([2, 1])(attention)
    representation = multiply([seq_out, attention])
    return Lambda(lambda xin: K.sum(xin, axis=1))(representation)


def build_lstm(input_shape, output_dim: int, units: int = 64, dropout: float = 0.2) -> Sequential:
    model = Sequential(
        [
            Input(shape=input_shape),
            LSTM(units, return_sequences=True),
            Dropout(dropout),
            LSTM(units),
            Dropout(dropout),
            Dense(units // 2, activation="relu"),
            Dense(output_dim),
        ],
        name="lstm_predictor",
    )
    return model


def build_bilstm(input_shape, output_dim: int, units: int = 64, dropout: float = 0.2) -> Sequential:
    model = Sequential(
        [
            Input(shape=input_shape),
            Bidirectional(LSTM(units, return_sequences=True)),
            Dropout(dropout),
            Bidirectional(LSTM(units)),
            Dropout(dropout),
            Dense(units // 2, activation="relu"),
            Dense(output_dim),
        ],
        name="bilstm_predictor",
    )
    return model


def build_gru(input_shape, output_dim: int, units: int = 64, dropout: float = 0.2) -> Sequential:
    model = Sequential(
        [
            Input(shape=input_shape),
            GRU(units, return_sequences=True),
            Dropout(dropout),
            GRU(units),
            Dropout(dropout),
            Dense(units // 2, activation="relu"),
            Dense(output_dim),
        ],
        name="gru_predictor",
    )
    return model


def build_attention_model(
    input_shape,
    output_dim: int,
    cell: str,
    units: int = 50,
    dropout: float = 0.2,
    cnn_filters: int = 64,
    cnn_kernel: int = 3,
) -> Model:
    inputs = Input(shape=input_shape)
    cnn_out = Conv1D(filters=cnn_filters, kernel_size=cnn_kernel, activation="relu")(inputs)
    cnn_out = MaxPooling1D(pool_size=2)(cnn_out)
    cnn_out = Dropout(dropout)(cnn_out)

    if cell == "lstm":
        seq_out = LSTM(units, return_sequences=True)(cnn_out)
        att_units = units
    elif cell == "bilstm":
        seq_out = Bidirectional(LSTM(units, return_sequences=True))(cnn_out)
        att_units = 2 * units
    elif cell == "gru":
        seq_out = GRU(units, return_sequences=True)(cnn_out)
        att_units = units
    else:
        raise ValueError(f"Unknown cell: {cell}")

    representation = _attention_block(seq_out, att_units)
    output = Dense(output_dim)(representation)
    return Model(inputs, output, name=f"{cell}_cnn_attention")


def build_model(
    name: str,
    input_shape,
    output_dim: int,
    units: int = 64,
    dropout: float = 0.2,
    use_attention: bool = False,
    cnn_filters: int = 64,
    cnn_kernel: int = 3,
) -> Model:
    name = name.lower()
    if use_attention:
        return build_attention_model(
            input_shape,
            output_dim,
            cell=name,
            units=units,
            dropout=dropout,
            cnn_filters=cnn_filters,
            cnn_kernel=cnn_kernel,
        )
    builders = {"lstm": build_lstm, "bilstm": build_bilstm, "gru": build_gru}
    if name not in builders:
        raise ValueError("model must be one of: lstm, bilstm, gru")
    return builders[name](input_shape, output_dim, units=units, dropout=dropout)


def compile_model(model: Model, learning_rate: float = 1e-3) -> Model:
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="mse",
        metrics=["mae", "mse"],
    )
    return model
