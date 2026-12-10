import keras
from keras import layers
import tensorflow as tf
import numpy as np
from source.modules.prototypes import prototypes


# 활성화함수 정의
def scaled_tanh(x):
    return 1.7159 * tf.math.tanh(2/3*x)


# subsampling layer 구현
class Subsampling(layers.Layer):
    def __init__(self, activation, **kwargs):
        super().__init__(**kwargs)
        self.activation = keras.activations.get(activation)

    def build(self, input_shape):
        channels = input_shape[-1]

        self.w = self.add_weight(
            shape=(channels,),
            initializer="ones",
            trainable=True
        )

        self.b = self.add_weight(
            shape=(channels,),
            initializer="zeros",
            trainable=True
        )

    def call(self, x):
        x = tf.nn.avg_pool2d(x, ksize=2, strides=2, padding="VALID") * 4

        x = x * self.w + self.b
        return scaled_tanh(x)


# S2-C3 간 부분연결을 위한 PartialConv2D 구현
class PartialConv2D(layers.Layer):
    def __init__(self, activation, **kwargs):
        super().__init__(**kwargs)  

        self.connections = [
            [0, 1, 2],
            [1, 2, 3],
            [2, 3, 4],
            [3, 4, 5],
            [0, 4, 5],
            [0, 1, 5],
            [0, 1, 2, 3],
            [1, 2, 3, 4],
            [2, 3, 4, 5],
            [0, 3, 4, 5],
            [0, 1, 4, 5],
            [0, 1, 2, 5],
            [0, 1, 3, 4],
            [1, 2, 4, 5],
            [0, 2, 3, 5],
            [0, 1, 2, 3, 4, 5]
        ]

        # 출력 채널별 Conv2D 생성
        self.convs = [
            layers.Conv2D(filters=1, kernel_size=5, activation=activation) for _ in self.connections
        ]

    def call(self, x):
        outputs = []

        for channels, conv in zip(self.connections, self.convs):
            selected = tf.gather(x, channels, axis=-1)
            out = conv(selected)
            outputs.append(out)

        return tf.concat(outputs, axis=-1)


# RBF layer 구현
class RBF(layers.Layer):
    def __init__(self, prototypes, **kwargs):
        super().__init__(**kwargs)
        self.prototypes = tf.constant(prototypes, dtype=tf.float32)

    def call(self, x):
        x = tf.expand_dims(x, axis=1)
        return -tf.reduce_sum((x - self.prototypes)**2, axis=-1)


# 모델 생성
def build_original_lenet():
    inputs = layers.Input(shape=(32, 32, 1), name="Input")
    x = layers.Conv2D(filters=6, kernel_size=5, strides=1, padding="valid", activation=scaled_tanh, name="C1")(inputs)
    x = Subsampling(activation=scaled_tanh, name="S2")(x)
    x = PartialConv2D(activation=scaled_tanh, name="C3")(x)
    x = Subsampling(activation=scaled_tanh, name="S4")(x)
    x = layers.Conv2D(filters=120, kernel_size=5, strides=1, padding="valid", activation=scaled_tanh, name="C5")(x)
    x = layers.Flatten()(x)
    x = layers.Dense(84, activation=scaled_tanh, name="F6")(x)
    outputs = RBF(prototypes, name="F7")(x)

    model = keras.Model(inputs=inputs, outputs=outputs, name="Original_LeNet-5")
    return model
