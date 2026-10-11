"""The convolutional model is built from a config, whose shipped values are the paper's.

The settings used to be literals in the middle of the model builder, so a caller could not
change the architecture and nothing recorded what a trained model had actually been built
with. They come from ``CnnConfig`` now, with the shipped values in ``configs/train.yaml``.
The layer list and the parameter count below are the model as it is built now, which is what
makes a change to it reviewable: the record has to move with the maths.

``build_cnn`` is the only builder left. It follows the paper, which adopts Liu et al.'s
network with one stated change, the removal of its Batch Normalization layers, so the model
carries none of them: each convolutional block runs conv, LeakyReLU and pool, and the wide
dense layer's tanh is followed by a pool rather than by a normalisation.
"""

from __future__ import annotations

from dataclasses import replace

import pytest

from src.config import CNN_CONFIG
from src.cnn import runs
from src.cnn.model import build_cnn

NUM_CLASSES = 3
INPUT_SIZE = 2000

# Recorded from the model as it is built now: the three convolutional blocks at the paper's
# kernels and filter counts, then a flatten, the wide dense layer with a tanh on it, a pool
# over that layer's output, the dropout, and the classifier. Only the layer type and the
# shape are pinned, not the name: Keras numbers a name from a count that runs across every
# model the process has built, so the names a model gets depend on how many were built
# before it.
EXPECTED_LAYERS = [
    ("InputLayer", (None, 2000, 1)),
    ("Conv1D", (None, 1980, 16)),
    ("LeakyReLU", (None, 1980, 16)),
    ("MaxPooling1D", (None, 990, 16)),
    ("Conv1D", (None, 980, 32)),
    ("LeakyReLU", (None, 980, 32)),
    ("MaxPooling1D", (None, 490, 32)),
    ("Conv1D", (None, 486, 64)),
    ("LeakyReLU", (None, 486, 64)),
    ("MaxPooling1D", (None, 243, 64)),
    ("Flatten", (None, 15552)),
    ("Dense", (None, 2048)),
    ("Activation", (None, 2048)),
    ("Reshape", (None, 2048, 1)),
    ("MaxPooling1D", (None, 1024, 1)),
    ("Flatten", (None, 1024)),
    ("Dropout", (None, 1024)),
    ("Dense", (None, 3)),
    ("Softmax", (None, 3)),
]

# 16320 in the three convolutions, 31852544 in the wide dense layer over the flattened
# 243-by-64 map, and 3075 in the output layer over the pooled 1024-wide vector, each term
# counting its bias
EXPECTED_PARAMS = 31871939


def _signature(model):
    return [(layer.name, type(layer).__name__, tuple(layer.output.shape)) for layer in model.layers]


def _conv_shapes(model):
    """The output shape of each convolutional layer, in order."""
    return [tuple(layer.output.shape) for layer in model.layers if type(layer).__name__ == "Conv1D"]


def _conv_blocks(model):
    """Each convolutional layer as its kernel size, filter count and output shape."""
    return [
        (layer.kernel.shape[0], layer.filters, tuple(layer.output.shape))
        for layer in model.layers
        if type(layer).__name__ == "Conv1D"
    ]


def test_the_architecture_is_the_recorded_one():
    """Every layer, in order, with its shape and the parameter count and the model's name."""
    model = build_cnn(NUM_CLASSES, INPUT_SIZE)

    assert [(kind, shape) for _, kind, shape in _signature(model)] == EXPECTED_LAYERS
    assert model.count_params() == EXPECTED_PARAMS
    assert model.name == "Raman_CNN_Liu"


def test_the_default_optimiser_is_unchanged():
    """The Adam settings were literals too, including an epsilon that is easy to fat-finger."""
    model = build_cnn(NUM_CLASSES, INPUT_SIZE)

    assert model.optimizer.learning_rate.numpy() == pytest.approx(0.001)
    assert model.optimizer.beta_1 == pytest.approx(0.9)
    assert model.optimizer.beta_2 == pytest.approx(0.999)
    assert model.optimizer.epsilon == pytest.approx(1e-08)
    assert model.loss == "categorical_crossentropy"


def test_the_convolutional_blocks_are_the_papers():
    """Filters 16, 32 and 64 at kernels 21, 11 and 5, which is what the paper's figure draws."""
    model = build_cnn(NUM_CLASSES, INPUT_SIZE)

    assert _conv_blocks(model) == [
        (21, 16, (None, 1980, 16)),
        (11, 32, (None, 980, 32)),
        (5, 64, (None, 486, 64)),
    ]


def test_the_config_drives_the_architecture():
    """A different filter list has to reach the built model, or the config is decoration."""
    wider = replace(CNN_CONFIG, conv_filters=(32, 64, 128))
    model = build_cnn(NUM_CLASSES, INPUT_SIZE, cfg=wider)

    shapes = [shape for name, kind, shape in _signature(model) if kind == "Conv1D"]
    assert shapes == [(None, 1980, 32), (None, 980, 64), (None, 486, 128)]
    assert model.count_params() != EXPECTED_PARAMS


def test_the_config_drives_the_conv_stride():
    """A stride of two steps the first kernel twice as far, so that block's output halves."""
    stepped = replace(CNN_CONFIG, strides=(2, 1, 1))

    assert _conv_shapes(build_cnn(NUM_CLASSES, INPUT_SIZE, cfg=stepped))[0] == (None, 990, 16)


def test_the_config_drives_the_conv_padding():
    """``same`` pads the ends, so each block keeps the length its input had."""
    padded = replace(CNN_CONFIG, paddings=("same", "same", "same"))

    assert _conv_shapes(build_cnn(NUM_CLASSES, INPUT_SIZE, cfg=padded)) == [
        (None, 2000, 16),
        (None, 1000, 32),
        (None, 500, 64),
    ]


def test_the_config_drops_the_bias_terms():
    """A run with no bias loses one term per unit: ``filters`` per convolution, then the two dense."""
    bias_terms = 16 + 32 + 64 + 2048 + NUM_CLASSES

    model = build_cnn(NUM_CLASSES, INPUT_SIZE, cfg=replace(CNN_CONFIG, bias=False))

    assert model.count_params() == EXPECTED_PARAMS - bias_terms


def test_the_per_block_settings_have_to_be_the_same_length():
    """``zip`` stops at the shortest list, so a short one would build fewer blocks than recorded."""
    with pytest.raises(ValueError, match="strides=2"):
        replace(CNN_CONFIG, strides=(1, 1))


def test_the_config_drives_the_optimiser():
    """The Adam settings reach the compiled model rather than the defaults being used."""
    tuned = replace(CNN_CONFIG, learning_rate=0.01, beta_1=0.8, beta_2=0.99, epsilon=1e-06)
    model = build_cnn(NUM_CLASSES, INPUT_SIZE, cfg=tuned)

    assert model.optimizer.learning_rate.numpy() == pytest.approx(0.01)
    assert model.optimizer.beta_1 == pytest.approx(0.8)
    assert model.optimizer.beta_2 == pytest.approx(0.99)
    assert model.optimizer.epsilon == pytest.approx(1e-06)


def test_the_class_count_sets_the_head_width():
    """``num_classes`` still decides the output width, which the caller derives from the data."""
    model = build_cnn(7, INPUT_SIZE)

    assert tuple(model.layers[-1].output.shape) == (None, 7)
    assert tuple(model.layers[-2].output.shape) == (None, 7)


def test_the_model_carries_no_batch_normalisation():
    """The paper adopts the network with one stated change, 'the removal of Batch Normalization
    layers'. Five of them would sit in the chain it is drawn from, on the three convolutional
    blocks, the wide dense layer and the output layer.
    """
    model = build_cnn(NUM_CLASSES, INPUT_SIZE)

    kinds = [type(layer).__name__ for layer in model.layers]

    assert "BatchNormalization" not in kinds

    # the wide dense layer keeps its tanh, and the output layer ends on the classifier alone
    assert [kind for kind in kinds if kind == "Activation"] == ["Activation"]
    assert kinds[-2:] == ["Dense", "Softmax"]


def test_the_head_pools_the_wide_dense_layer():
    """The figure pools the 2048-wide vector, and the output layer reads the halved one."""
    model = build_cnn(NUM_CLASSES, INPUT_SIZE)

    pooled = [shape for _, kind, shape in _signature(model) if kind == "MaxPooling1D"]
    assert pooled == [(None, 990, 16), (None, 490, 32), (None, 243, 64), (None, 1024, 1)]

    output_layer = model.layers[-2]
    assert tuple(output_layer.kernel.shape) == (1024, NUM_CLASSES)


def test_the_leaky_relu_uses_the_papers_slope():
    """Eq. 1 writes the slope as alpha and gives it no value; 0.01 is what the paper cites for it."""
    model = build_cnn(NUM_CLASSES, INPUT_SIZE)

    slopes = [layer.negative_slope for layer in model.layers if type(layer).__name__ == "LeakyReLU"]
    assert slopes == [0.01, 0.01, 0.01]

    steeper = build_cnn(NUM_CLASSES, INPUT_SIZE, cfg=replace(CNN_CONFIG, negative_slope=0.1))
    assert {layer.negative_slope for layer in steeper.layers if type(layer).__name__ == "LeakyReLU"} == {0.1}


def test_the_recorded_architecture_is_the_layer_list_this_file_pins():
    """``model_architecture`` reads off the built model what the expected list already states."""
    model = build_cnn(NUM_CLASSES, INPUT_SIZE)

    architecture = runs.model_architecture(model)

    assert architecture["model"] == "Raman_CNN_Liu"
    assert architecture["total_params"] == EXPECTED_PARAMS
    assert [
        (layer["class"], tuple(layer["output_shape"])) for layer in architecture["layers"]
    ] == EXPECTED_LAYERS

    # each layer carries its own count, and a layer with no weights counts zero rather than
    # being left out: the input layer is the first row and the first convolution is the second
    assert [layer["params"] for layer in architecture["layers"][:2]] == [0, 21 * 16 + 16]
