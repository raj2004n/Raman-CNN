"""The paper's network, with its builder, optimiser and device helper."""

from __future__ import annotations

import math

import torch
from torch import nn

from src.config import CNN_CONFIG, CnnConfig

#: The name a run records for this network.
NETWORK_NAME = "Raman_CNN_Liu"


def _padding_pair(spec, kernel_size, stride, length):
    """The points padded before and after a block's input.

    Args:
        spec (str | int): The setting, as CnnConfig.paddings carries it: "valid" to pad nothing,
            "same" to hold the block's input length, or a point count, used at both ends.
        kernel_size (int): The block's kernel.
        stride (int): The block's stride.
        length (int): The points the block reads before it pads.

    Returns:
        tuple[int, int]: The points padded before the first and after the last.

    Raises:
        ValueError: The setting is neither "valid", "same" nor a point count.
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
    """The paper's network: the three blocks, the wide dense layer and the classifier.

    Attributes:
        input_size (int): The points on the axis this model was built for.
        num_classes (int): The width of the output layer.
    """

    def __init__(self, num_classes, input_size, cfg: CnnConfig | None = None):
        """Builds the network and draws its initial weights.

        Args:
            num_classes (int): Number of output classes, so the width of the final dense layer.
            input_size (int): Number of points on the standardised wavenumber axis.
            cfg (CnnConfig, optional): The architecture and optimiser settings. Defaults to
                CNN_CONFIG, the architecture in configs/train.yaml.
        """
        super().__init__()
        if cfg is None:
            cfg = CNN_CONFIG

        self.name = NETWORK_NAME
        self.input_size = int(input_size)
        self.num_classes = int(num_classes)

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
        """Runs a batch of spectra through the network.

        Args:
            spectra (torch.Tensor): Spectra shaped (batch, points, 1).

        Returns:
            torch.Tensor: One row of class logits per spectrum, shaped (batch, num_classes).
        """
        return self.head(self.blocks(spectra.transpose(1, 2)).transpose(1, 2))

    def predict_proba(self, spectra):
        """The class probabilities for a batch of spectra, one row each.

        Args:
            spectra (torch.Tensor): Spectra shaped (batch, points, 1).

        Returns:
            numpy.ndarray: One row of class probabilities per spectrum.
        """
        was_training = self.training
        self.eval()
        with torch.no_grad():
            probabilities = torch.softmax(self(spectra), dim=1)
        self.train(was_training)
        return probabilities.cpu().numpy()


def _draw_weights(model, cfg):
    """Draws every weighted layer's initial weights.

    Args:
        model (RamanCnnLiu): The model whose weights are drawn.
        cfg (CnnConfig): The settings the draw reads.
    """
    deviation = math.sqrt(cfg.initializer_variance)
    for layer in model.modules():
        if isinstance(layer, (nn.Conv1d, nn.Linear)):
            nn.init.normal_(layer.weight, mean=0.0, std=deviation)
            if layer.bias is not None:
                nn.init.zeros_(layer.bias)


def build_cnn(num_classes, input_size, cfg=None):
    """Builds the network a run trains.

    Args:
        num_classes (int): Number of output classes.
        input_size (int): Number of points on the standardised wavenumber axis.
        cfg (CnnConfig, optional): The settings. Defaults to CNN_CONFIG.

    Returns:
        RamanCnnLiu: The network, with its initial weights drawn.
    """
    return RamanCnnLiu(num_classes, input_size, cfg)


def build_optimizer(model, cfg=None):
    """The Adam optimiser a run trains a model with.

    Args:
        model (RamanCnnLiu): The model whose parameters are trained.
        cfg (CnnConfig, optional): The settings. Defaults to CNN_CONFIG.

    Returns:
        torch.optim.Adam: The optimiser, reading the parameters of model.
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
    """The device a run trains on, resolved on each call.

    Returns:
        torch.device: CUDA when it is available, the processor otherwise.
    """
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


#: The architectures a run can be built from, under the names the training config and the command
#: line use.
MODELS = {"liu": build_cnn}
