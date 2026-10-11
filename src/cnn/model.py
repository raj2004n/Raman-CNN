"""The paper's convolutional model, built in PyTorch.

The paper adopts Liu et al.'s chain and states one modification to it, the removal of the
Batch Normalization layers, so each convolutional block runs conv, LeakyReLU, pool, and the
wide dense layer's tanh reads the flatten directly. The figure then pools that 2048-wide
vector, which a dense layer has no axis for: it is given a trailing axis of one and pooled
as a 1-D map, then flattened back before the dropout.

The chain is the same list of layers whichever framework builds it, so the parameter count
is what says a port has not changed the network: 31871939 for three blocks at the paper's
kernels and filter counts on a 2000-point axis, of which 31852544 sit in the wide dense
layer.
"""

from __future__ import annotations

import math

import torch
from torch import nn

from src.config import CNN_CONFIG, CnnConfig

#: The name a run records for this network. It is a label rather than a class name, and it is
#: the string every run has recorded, so a record written before the model was rebuilt in
#: another framework and one written after it name the same network.
NETWORK_NAME = "Raman_CNN_Liu"


def _padding_pair(spec, kernel_size, stride, length):
    """How many points are padded onto each end of the axis, from the setting the config carries.

    The config follows the framework this replaced, where padding is named ``"valid"``,
    ``"same"`` or a point count. ``"valid"`` takes nothing off either end and a count is taken
    as given, the same number at both. ``"same"`` leaves the block the length its input had: at
    a kernel that steps one point at a time that is half a kernel on each end, and at a wider
    stride it is what the length this block reads works out to, which can want one more point
    at the far end than at the near one.

    Args:
        spec (str | int): The setting, as ``CnnConfig.paddings`` carries it.
        kernel_size (int): The block's kernel.
        stride (int): The block's stride.
        length (int): The points the block reads before it pads.

    Returns:
        tuple[int, int]: The points padded before the first and after the last.

    Raises:
        ValueError: The setting is neither of the two names nor a point count.
    """
    if not isinstance(spec, str):
        return int(spec), int(spec)
    if spec == "valid":
        return 0, 0
    if spec != "same":
        raise ValueError(f"padding {spec!r} is neither 'valid', 'same' nor a number of points")
    total = max((math.ceil(length / stride) - 1) * stride + kernel_size - length, 0)
    return total // 2, total - total // 2


def _output_length(length, kernel_size, stride, total_padding):
    """How many points a convolution leaves along the axis, given the points padded onto it."""
    return (length + total_padding - kernel_size) // stride + 1


class RamanCnnLiu(nn.Module):
    """The paper's network: three convolutional blocks, a wide dense layer, and a classifier.

    The blocks are built in the order ``conv_kernel_sizes``, ``conv_filters``, ``strides`` and
    ``paddings`` give them, each reading the block before it, and the widths the two dense
    layers read are worked out from the input length and those settings rather than written
    down, so a run that changes one of them builds a model that fits.

    ``forward`` takes one spectrum to a row and one point to a column, which is the layout the
    project standardises spectra into and the layout the input length a run records describes.
    A convolution wants its channels first, so the transposition happens here rather than at
    every call site.

    Attributes:
        input_size (int): The number of points on the axis this model was built for. A run
            records it beside the model, and a model loaded from a run is rebuilt with it.
        num_classes (int): The width of the output layer.
    """

    def __init__(self, num_classes, input_size, cfg: CnnConfig | None = None):
        """Builds the network and draws its initial weights.

        Args:
            num_classes (int): Number of output classes, so the width of the final dense layer.
            input_size (int): Number of points on the standardised wavenumber axis.
            cfg (CnnConfig, optional): The architecture and optimiser settings. Defaults to
                ``CNN_CONFIG``, the architecture in ``configs/train.yaml``.
        """
        super().__init__()
        if cfg is None:
            cfg = CNN_CONFIG

        self.name = NETWORK_NAME
        self.input_size = int(input_size)
        self.num_classes = int(num_classes)

        # One convolutional block per entry of the four per-block sequences, in order. The
        # length the next block reads is carried along, since a padded or strided block does
        # not leave the width it was given, and a block that pads the same onto both ends
        # needs no layer of its own: a convolution's padding does exactly that.
        blocks = []
        length = self.input_size
        channels = 1
        for filters, kernel_size, stride, padding in zip(
            cfg.conv_filters, cfg.conv_kernel_sizes, cfg.strides, cfg.paddings
        ):
            left, right = _padding_pair(padding, kernel_size, stride, length)
            if left == right:
                blocks.append(nn.Conv1d(channels, filters, kernel_size, stride, left, bias=cfg.bias))
            else:
                blocks.append(nn.ConstantPad1d((left, right), 0.0))
                blocks.append(nn.Conv1d(channels, filters, kernel_size, stride, 0, bias=cfg.bias))
            blocks.append(nn.LeakyReLU(cfg.negative_slope))
            blocks.append(nn.MaxPool1d(cfg.pool_size, cfg.pool_size))
            length = _output_length(length, kernel_size, stride, left + right) // cfg.pool_size
            channels = filters

        self.blocks = nn.Sequential(*blocks)
        # The pool over the wide dense layer's output is why the vector is given an axis at all:
        # a dense layer has none to pool along. The axis it is pooled along is the last one, and
        # the wide vector goes there with a length of one in front of it, so that the pair of
        # values the pool takes the larger of are the same pair the build this replaced took.
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(length * channels, cfg.dense_units, bias=cfg.bias),
            nn.Tanh(),
            nn.Unflatten(1, (1, cfg.dense_units)),
            nn.MaxPool1d(cfg.pool_size, cfg.pool_size),
            nn.Flatten(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.dense_units // cfg.pool_size, self.num_classes, bias=cfg.bias),
        )

        _draw_weights(self, cfg)

    def forward(self, spectra):
        """Runs a batch of spectra through the network and returns one row of logits each.

        The logits are the classifier's raw output. What a caller wants is usually a class, and
        the loss that trains them takes them as they are, so the softmax is left to whoever
        needs a probability rather than applied on the way out of every call.

        The map is turned back to one point to a column before it is flattened, so the wide dense
        layer reads the points of the map in the same order the build this replaced read them.
        That is what lets the two be compared weight for weight, which is how the port was
        checked. Flattening torch's channels-first map directly would read the same points in a
        different order and train an equally good but differently wired network.
        """
        return self.head(self.blocks(spectra.transpose(1, 2)).transpose(1, 2))

    def predict_proba(self, spectra):
        """The class probabilities for a batch of spectra, as a numpy array of one row each.

        The model is switched to evaluation and the gradients are switched off, so a caller
        cannot forget either: dropout stays on during training alone, and nothing here builds a
        graph. The softmax is monotone, so the classes come out in the order of the logits.
        """
        was_training = self.training
        self.eval()
        with torch.no_grad():
            probabilities = torch.softmax(self(spectra), dim=1)
        self.train(was_training)
        return probabilities.cpu().numpy()


def _draw_weights(model, cfg):
    """Gives every weighted layer its starting weights.

    The framework this replaced drew each layer's weights from a normal distribution whose
    standard deviation is the square root of ``initializer_variance``, and started every bias
    at zero. The pass runs after the layers exist and visits them in the order they were added,
    so the sequence of draws follows the layer sequence rather than the order the parameters
    happen to be registered in, and it is what makes the seed a run sets govern the weights.
    """
    deviation = math.sqrt(cfg.initializer_variance)
    for layer in model.modules():
        if isinstance(layer, (nn.Conv1d, nn.Linear)):
            nn.init.normal_(layer.weight, mean=0.0, std=deviation)
            if layer.bias is not None:
                nn.init.zeros_(layer.bias)


def build_cnn(num_classes, input_size, cfg=None):
    """Builds the network a run trains. See ``RamanCnnLiu`` for the architecture itself."""
    return RamanCnnLiu(num_classes, input_size, cfg)


def build_optimizer(model, cfg=None):
    """The Adam optimiser a run trains a model with, from the settings beside the architecture.

    The optimiser settings were part of the model under the framework this replaced, which
    compiled them into it. PyTorch keeps the two apart, and they belong together: the learning
    rate and the architecture are tuned against each other, and both travel in ``CnnConfig``.

    Args:
        model (RamanCnnLiu): The model whose parameters are trained.
        cfg (CnnConfig, optional): The settings. Defaults to ``CNN_CONFIG``.

    Returns:
        torch.optim.Adam: The optimiser, reading the parameters of ``model``.
    """
    if cfg is None:
        cfg = CNN_CONFIG
    return torch.optim.Adam(
        model.parameters(),
        lr=cfg.learning_rate,
        betas=(cfg.beta_1, cfg.beta_2),
        eps=cfg.epsilon,
    )


def resolve_device():
    """The device a run trains on, resolved once per call rather than at import.

    A machine whose driver cannot be reached still has torch, so asking for a GPU fails by
    being slow rather than by raising: the step time on a processor is some thirty times the
    step time on a card, and a run that is merely slow looks healthy from the outside. The
    answer is logged where it is asked for so that it can be read rather than assumed.

    Resolving this at import time would be worse than useless for anything that imports the
    package to read a record rather than to train: the web layer deliberately lists runs
    without loading a model, and a driver probe is not something listing runs should do.
    """
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


#: The architectures a run can be built from, under the names the training config and the
#: command line use. One builder is left: the paper's, under the name of Liu et al., whose chain
#: it is. The mapping stays because a run records the architecture it was built from, and runs
#: recorded before the earlier builder was retired still have to be readable.
MODELS = {"liu": build_cnn}
