import keras
from keras import layers
from source.modules.original_lenet import scaled_tanh, Subsampling, PartialConv2D, RBF
from source.modules.prototypes import prototypes


def build_ablation_lenet(
    use_relu=False,
    use_maxpool=False,
    use_full=False,
    use_dense=False
):
    activation = "relu" if use_relu else scaled_tanh

    inputs = layers.Input(shape=(32, 32, 1), name="Input")

    # C1
    x = layers.Conv2D(6, 5, activation=activation, name="C1")(inputs)

    # S2
    if use_maxpool:
        x = layers.MaxPooling2D(2, strides=2, name="S2")(x)
    else:
        x = Subsampling(activation=activation, name="S2")(x)

    # C3
    if use_full:
        x = layers.Conv2D(16, 5, activation=activation, name="C3")(x)
    else:
        x = PartialConv2D(activation=activation, name="C3")(x)

    # S4
    if use_maxpool:
        x = layers.MaxPooling2D(2, strides=2, name="S4")(x)
    else:
        x = Subsampling(activation=activation, name="S4")(x)

    # C5
    x = layers.Conv2D(120, 5, activation=activation, name="C5")(x)
    x = layers.Flatten(name="Flatten")(x)

    # F6
    x = layers.Dense(84, activation=activation, name="F6")(x)

    # F7
    if use_dense:
        outputs = layers.Dense(10, name="F7")(x)
    else:
        outputs = RBF(prototypes, name="F7")(x)

    return keras.Model(inputs=inputs, outputs=outputs)