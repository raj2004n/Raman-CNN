from keras.models import Model
from keras.layers import Input, Dense, Conv1D, Flatten, LeakyReLU, MaxPool1D, Dropout, BatchNormalization, Softmax, Activation, Reshape
from keras.initializers import RandomNormal
import numpy as np
from keras import optimizers

from src.config import CNN_CONFIG, CnnConfig

def CNN_Model(num_classes, input_size, cfg=None):
    """Builds and compiles the convolutional model.

    Args:
        num_classes (int): Number of output classes, so the width of the final dense layer.
        input_size (int): Number of points on the standardised wavenumber axis.
        cfg (CnnConfig, optional): The architecture and optimiser settings. Defaults to
            ``CNN_CONFIG``, the architecture in ``configs/train.yaml``, which is what this
            model was built with before the settings became arguments.

    Returns:
        The compiled Keras model.
    """
    if cfg is None:
        cfg = CNN_CONFIG

    inputs = Input(shape=(input_size,1))
    initializer = RandomNormal(mean=0.0, stddev=np.sqrt(cfg.initializer_variance))

    opt = optimizers.Adam(
    learning_rate=cfg.learning_rate,
    beta_1=cfg.beta_1,
    beta_2=cfg.beta_2,
    epsilon=cfg.epsilon
    )

    # one convolutional block per entry of the four per-block sequences, in order
    x = inputs
    for filters, kernel_size, strides, padding in zip(
        cfg.conv_filters, cfg.conv_kernel_sizes, cfg.strides, cfg.paddings
    ):
        x = Conv1D(
            filters=filters,
            kernel_size=kernel_size,
            strides=strides,
            padding=padding,
            kernel_initializer=initializer,
            use_bias=cfg.bias,
        )(x)
        x = BatchNormalization()(x)
        x = LeakyReLU()(x)
        x = MaxPool1D(cfg.pool_size, cfg.pool_size)(x)

    x = Flatten()(x)

    x = Dense(units=cfg.dense_units, activation='tanh', kernel_initializer=initializer, use_bias=cfg.bias)(x)
    x = BatchNormalization()(x)
    x = Dropout(rate = cfg.dropout)(x)

    x = Dense(units=num_classes, kernel_initializer=initializer, use_bias=cfg.bias)(x)
    x = BatchNormalization()(x)
    outputs = Softmax(dtype='float32')(x)

    model = Model(inputs=inputs, outputs=outputs, name="Raman_CNN")

    model.compile(optimizer=opt, loss='categorical_crossentropy', metrics=['accuracy'])

    return model


def CNN_Model_Liu(num_classes, input_size, cfg=None):
    """Builds and compiles the model as Liu et al. draw it in Fig. 1 of their 2017 paper.

    Args:
        num_classes (int): Number of output classes, so the width of the final dense layer.
        input_size (int): Number of points on the standardised wavenumber axis.
        cfg (CnnConfig, optional): The architecture and optimiser settings. Defaults to
            ``CNN_CONFIG``, which both models are built from. Its ``negative_slope`` is
            the paper's alpha, which the paper leaves without a value.

    Returns:
        The compiled Keras model.
    """
    if cfg is None:
        cfg = CNN_CONFIG

    inputs = Input(shape=(input_size,1))
    initializer = RandomNormal(mean=0.0, stddev=np.sqrt(cfg.initializer_variance))

    opt = optimizers.Adam(
    learning_rate=cfg.learning_rate,
    beta_1=cfg.beta_1,
    beta_2=cfg.beta_2,
    epsilon=cfg.epsilon
    )

    x = inputs
    for filters, kernel_size, strides, padding in zip(
        cfg.conv_filters, cfg.conv_kernel_sizes, cfg.strides, cfg.paddings
    ):
        x = Conv1D(
            filters=filters,
            kernel_size=kernel_size,
            strides=strides,
            padding=padding,
            kernel_initializer=initializer,
            use_bias=cfg.bias,
        )(x)
        x = LeakyReLU(negative_slope=cfg.negative_slope)(x)
        x = MaxPool1D(cfg.pool_size, cfg.pool_size)(x)

    x = Flatten()(x)

    # each dense layer is normalised before its non-linearity, so the tanh reads a centred
    # input of unit scale rather than whatever spread the kernel left behind
    x = Dense(units=cfg.dense_units, kernel_initializer=initializer, use_bias=cfg.bias)(x)
    x = Activation("tanh")(x)

    # reshape to enable pooling
    x = Reshape((cfg.dense_units, 1))(x)
    x = MaxPool1D(cfg.pool_size, cfg.pool_size)(x)

    x = Flatten()(x)
    x = Dropout(rate=cfg.dropout)(x)

    x = Dense(units=num_classes, kernel_initializer=initializer, use_bias=cfg.bias)(x)
    outputs = Softmax(dtype='float32')(x)

    model = Model(inputs=inputs, outputs=outputs, name="Raman_CNN_Liu")

    model.compile(optimizer=opt, loss='categorical_crossentropy', metrics=['accuracy'])

    return model


#: The architectures a run can be built from, under the names the training config and the
#: command line use. Both builders take the same two arguments and read the same ``CnnConfig``,
#: so the name is all that differs at the call site. They differ in the dense head: the earlier
#: one applies its tanh inside the dense layer, before the normalisation, and leaves the dense
#: vector unpooled, where ``liu`` normalises first and pools the vector as the figure draws it.
MODELS = {"liu": CNN_Model_Liu, "legacy": CNN_Model}
