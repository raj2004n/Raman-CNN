from keras.models import Model
from keras.layers import Input, Dense, Conv1D, Flatten, LeakyReLU, MaxPool1D, Dropout, Softmax, Activation, Reshape
from keras.initializers import RandomNormal
import numpy as np
from keras import optimizers

from src.config import CNN_CONFIG, CnnConfig


def build_cnn(num_classes, input_size, cfg=None):
    """Build and compile the paper's convolutional model.

    The paper takes Liu et al.'s chain and states one modification to it, the removal of the
    Batch Normalization layers, so each convolutional block runs conv, LeakyReLU, pool, and the
    wide dense layer's tanh reads the flatten directly. The figure then pools that 2048-wide
    vector, which a dense layer has no axis for: it is given a trailing axis of one and pooled
    as a 1-D map, then flattened back before the dropout.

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
        x = LeakyReLU(negative_slope=cfg.negative_slope)(x)
        x = MaxPool1D(cfg.pool_size, cfg.pool_size)(x)

    x = Flatten()(x)

    x = Dense(units=cfg.dense_units, kernel_initializer=initializer, use_bias=cfg.bias)(x)
    x = Activation("tanh")(x)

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
#: command line use. One builder is left: the paper's, under the name of Liu et al., whose chain
#: it is. The mapping stays because a run records the architecture it was built from, and runs
#: recorded before the earlier builder was retired still have to be readable.
MODELS = {"liu": build_cnn}
