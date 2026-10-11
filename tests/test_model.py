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

The shapes are read off the record a run writes, which is traced from a built model rather
than declared, so these assertions are about the network that was built as well as about the
network that was described.
"""

from __future__ import annotations

from dataclasses import replace

import pytest
import torch
from torch import nn

from src.config import CNN_CONFIG
from src.cnn import runs
from src.cnn.model import build_cnn, build_optimizer

NUM_CLASSES = 3
INPUT_SIZE = 2000

# Recorded from the model as it is built now: the three convolutional blocks at the paper's
# kernels and filter counts, then a flatten, the wide dense layer with a tanh on it, a pool
# over that layer's output, the dropout, and the classifier. Only the layer type and the shape
# are pinned, not the name: a name is the layer's path in the chain, which says where the layer
# sits rather than what it is, and the type and shape say that already.
#
# Three rows differ from the list this project pinned before the network was rebuilt. There is
# no row for the input, which was a layer in the framework this replaced and is an array here,
# and no row for the softmax, which is applied where a probability is asked for rather than
# being part of the network that is trained. The third is a matter of which axis is which: the
# convolutional rows are written points last, (16, 1980) rather than (1980, 16), because that is
# the shape the layers read and produce, and the transpose back to points last happens once, on
# the way into the head. The pool over the wide dense layer reads (1, 2048) for a related
# reason: a torch pool takes the larger of each pair along the last axis, so the wide vector
# goes on that axis and the length of one goes in front of it.
EXPECTED_LAYERS = [
    ("Conv1d", (None, 16, 1980)),
    ("LeakyReLU", (None, 16, 1980)),
    ("MaxPool1d", (None, 16, 990)),
    ("Conv1d", (None, 32, 980)),
    ("LeakyReLU", (None, 32, 980)),
    ("MaxPool1d", (None, 32, 490)),
    ("Conv1d", (None, 64, 486)),
    ("LeakyReLU", (None, 64, 486)),
    ("MaxPool1d", (None, 64, 243)),
    ("Flatten", (None, 15552)),
    ("Linear", (None, 2048)),
    ("Tanh", (None, 2048)),
    ("Unflatten", (None, 1, 2048)),
    ("MaxPool1d", (None, 1, 1024)),
    ("Flatten", (None, 1024)),
    ("Dropout", (None, 1024)),
    ("Linear", (None, 3)),
]

# 16320 in the three convolutions, 31852544 in the wide dense layer over the flattened
# 243-by-64 map, and 3075 in the output layer over the pooled 1024-wide vector, each term
# counting its bias
EXPECTED_PARAMS = 31871939


def _layers(model):
    """The model's layers as a run records them, which is one traced row per layer."""
    return runs.model_architecture(model)["layers"]


def _signature(model):
    return [(layer["class"], tuple(layer["output_shape"])) for layer in _layers(model)]


def _convolutions(model):
    return [layer for layer in model.modules() if isinstance(layer, nn.Conv1d)]


def _conv_shapes(model):
    """The output shape of each convolutional layer, in order."""
    return [tuple(row["output_shape"]) for row in _layers(model) if row["class"] == "Conv1d"]


def _conv_blocks(model):
    """Each convolutional layer as its kernel size, filter count and output shape."""
    return [
        (layer.kernel_size[0], layer.out_channels, shape)
        for layer, shape in zip(_convolutions(model), _conv_shapes(model))
    ]


def test_the_architecture_is_the_recorded_one():
    """Every layer, in order, with its shape and the parameter count and the model's name."""
    model = build_cnn(NUM_CLASSES, INPUT_SIZE)

    assert _signature(model) == EXPECTED_LAYERS
    assert sum(parameter.numel() for parameter in model.parameters()) == EXPECTED_PARAMS
    assert model.name == "Raman_CNN_Liu"


def test_the_default_optimiser_is_unchanged():
    """The Adam settings were literals too, including an epsilon that is easy to fat-finger."""
    model = build_cnn(NUM_CLASSES, INPUT_SIZE)

    settings = build_optimizer(model).param_groups[0]

    assert settings["lr"] == pytest.approx(0.001)
    assert tuple(settings["betas"]) == pytest.approx((0.9, 0.999))
    assert settings["eps"] == pytest.approx(1e-08)


def test_the_model_returns_logits_and_asks_for_a_probability():
    """The loss takes the raw output, so the softmax sits where a probability is wanted.

    A softmax on the way out of the model would be applied again by the loss that trains it,
    which flattens the gradient and is the reason the two are kept apart. A caller wanting
    probabilities asks for them, and asking does not leave the model training.
    """
    model = build_cnn(NUM_CLASSES, INPUT_SIZE)
    spectra = torch.zeros(2, INPUT_SIZE, 1)

    logits = model(spectra)
    probabilities = model.predict_proba(spectra)

    assert logits.shape == (2, NUM_CLASSES)
    assert not torch.allclose(logits.sum(dim=1), torch.ones(2))
    assert probabilities.sum(axis=1) == pytest.approx([1.0, 1.0])
    assert model.training is True


def test_the_convolutional_blocks_are_the_papers():
    """Filters 16, 32 and 64 at kernels 21, 11 and 5, which is what the paper's figure draws."""
    model = build_cnn(NUM_CLASSES, INPUT_SIZE)

    assert _conv_blocks(model) == [
        (21, 16, (None, 16, 1980)),
        (11, 32, (None, 32, 980)),
        (5, 64, (None, 64, 486)),
    ]


def test_the_config_drives_the_architecture():
    """A different filter list has to reach the built model, or the config is decoration."""
    wider = replace(CNN_CONFIG, conv_filters=(32, 64, 128))
    model = build_cnn(NUM_CLASSES, INPUT_SIZE, cfg=wider)

    assert _conv_shapes(model) == [(None, 32, 1980), (None, 64, 980), (None, 128, 486)]
    assert sum(parameter.numel() for parameter in model.parameters()) != EXPECTED_PARAMS


def test_the_config_drives_the_conv_stride():
    """A stride of two steps the first kernel twice as far, so that block's output halves."""
    stepped = replace(CNN_CONFIG, strides=(2, 1, 1))

    assert _conv_shapes(build_cnn(NUM_CLASSES, INPUT_SIZE, cfg=stepped))[0] == (None, 16, 990)


def test_the_config_drives_the_conv_padding():
    """``same`` pads the ends, so each block keeps the length its input had."""
    padded = replace(CNN_CONFIG, paddings=("same", "same", "same"))

    assert _conv_shapes(build_cnn(NUM_CLASSES, INPUT_SIZE, cfg=padded)) == [
        (None, 16, 2000),
        (None, 32, 1000),
        (None, 64, 500),
    ]


def test_the_config_drops_the_bias_terms():
    """A run with no bias loses one term per unit: ``filters`` per convolution, then the two dense."""
    bias_terms = 16 + 32 + 64 + 2048 + NUM_CLASSES

    model = build_cnn(NUM_CLASSES, INPUT_SIZE, cfg=replace(CNN_CONFIG, bias=False))

    assert sum(parameter.numel() for parameter in model.parameters()) == EXPECTED_PARAMS - bias_terms


def test_the_per_block_settings_have_to_be_the_same_length():
    """``zip`` stops at the shortest list, so a short one would build fewer blocks than recorded."""
    with pytest.raises(ValueError, match="strides=2"):
        replace(CNN_CONFIG, strides=(1, 1))


def test_the_config_drives_the_optimiser():
    """The Adam settings reach the optimiser rather than the defaults being used."""
    model = build_cnn(NUM_CLASSES, INPUT_SIZE)
    tuned = replace(CNN_CONFIG, learning_rate=0.01, beta_1=0.8, beta_2=0.99, epsilon=1e-06)

    settings = build_optimizer(model, tuned).param_groups[0]

    assert settings["lr"] == pytest.approx(0.01)
    assert tuple(settings["betas"]) == pytest.approx((0.8, 0.99))
    assert settings["eps"] == pytest.approx(1e-06)


def test_the_optimiser_reads_the_parameters_of_the_model_it_is_given():
    """Two models are two sets of parameters, and an optimiser that stepped both would train one."""
    first = build_cnn(NUM_CLASSES, INPUT_SIZE)
    second = build_cnn(NUM_CLASSES, INPUT_SIZE)

    stepped = {id(parameter) for group in build_optimizer(first).param_groups for parameter in group["params"]}

    assert stepped == {id(parameter) for parameter in first.parameters()}
    assert stepped.isdisjoint({id(parameter) for parameter in second.parameters()})


def test_the_class_count_sets_the_head_width():
    """``num_classes`` still decides the output width, which the caller derives from the data."""
    model = build_cnn(7, INPUT_SIZE)

    assert _signature(model)[-1] == ("Linear", (None, 7))
    assert model.head[-1].out_features == 7


def test_the_model_carries_no_batch_normalisation():
    """The paper adopts the network with one stated change, 'the removal of Batch Normalization
    layers'. Five of them would sit in the chain it is drawn from, on the three convolutional
    blocks, the wide dense layer and the output layer.
    """
    model = build_cnn(NUM_CLASSES, INPUT_SIZE)

    kinds = [layer["class"] for layer in _layers(model)]

    assert "BatchNormalization" not in kinds

    # the wide dense layer keeps its tanh, and the chain ends on the classifier alone
    assert kinds.count("Tanh") == 1
    assert kinds[-1] == "Linear"


def test_the_head_pools_the_wide_dense_layer():
    """The figure pools the 2048-wide vector, and the output layer reads the halved one."""
    model = build_cnn(NUM_CLASSES, INPUT_SIZE)

    pooled = [shape for kind, shape in _signature(model) if kind == "MaxPool1d"]
    assert pooled == [(None, 16, 990), (None, 32, 490), (None, 64, 243), (None, 1, 1024)]

    assert model.head[-1].in_features == 1024


def test_the_leaky_relu_uses_the_papers_slope():
    """Eq. 1 writes the slope as alpha and gives it no value; 0.01 is what the paper cites for it."""
    model = build_cnn(NUM_CLASSES, INPUT_SIZE)

    slopes = [layer.negative_slope for layer in model.modules() if isinstance(layer, nn.LeakyReLU)]
    assert slopes == [0.01, 0.01, 0.01]

    steeper = build_cnn(NUM_CLASSES, INPUT_SIZE, cfg=replace(CNN_CONFIG, negative_slope=0.1))
    assert {
        layer.negative_slope for layer in steeper.modules() if isinstance(layer, nn.LeakyReLU)
    } == {0.1}


def test_the_recorded_architecture_is_the_layer_list_this_file_pins():
    """``model_architecture`` traces the built model into the rows the expected list states."""
    model = build_cnn(NUM_CLASSES, INPUT_SIZE)

    architecture = runs.model_architecture(model)

    assert architecture["model"] == "Raman_CNN_Liu"
    assert architecture["total_params"] == EXPECTED_PARAMS
    assert [
        (layer["class"], tuple(layer["output_shape"])) for layer in architecture["layers"]
    ] == EXPECTED_LAYERS

    # each layer carries its own count, and a layer with no weights counts zero rather than
    # being left out: the first convolution is the first row and the wide dense layer the eleventh
    assert [layer["params"] for layer in architecture["layers"]] == [
        21 * 16 + 16,
        0,
        0,
        11 * 16 * 32 + 32,
        0,
        0,
        5 * 32 * 64 + 64,
        0,
        0,
        0,
        15552 * 2048 + 2048,
        0,
        0,
        0,
        0,
        0,
        1024 * NUM_CLASSES + NUM_CLASSES,
    ]
