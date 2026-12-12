import keras
from keras import layers
import tensorflow as tf
import numpy as np

def build_modern_lenet():
    inputs = layers.Input(shape=(32, 32, 1), name="Input")

    x = layers.Conv2D(6, 5, activation="relu", name="C1")(inputs)
    x = layers.AveragePooling2D(2, strides=2, name="S2")(x)
    x = layers.Conv2D(16, 5, activation="relu", name="C3")(x)
    x = layers.AveragePooling2D(2, strides=2, name="S4")(x)
    x = layers.Conv2D(120, 5, activation="relu", name="C5")(x)
    x = layers.Flatten(name="Flatten")(x)
    x = layers.Dense(84, activation="relu", name="F6")(x)

    outputs = layers.Dense(10, name="F7")(x)

    return keras.Model(inputs=inputs, outputs=outputs, name="Modern_LeNet5")