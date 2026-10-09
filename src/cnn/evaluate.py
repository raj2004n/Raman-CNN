"""The training curves, and the score the run was measured at.

``show_results`` plots the history a fit returned and logs the two numbers beside it. The
numbers are handed in rather than measured here: the training flow already evaluates the
model on the held-out spectra to write the score into the run's record, and measuring it a
second time here would mean the figure and the record could disagree about the same run.
"""

from __future__ import annotations

import logging

import matplotlib.pyplot as plt

logger = logging.getLogger(__name__)


def _curve(axis, history, training_key, validation_key, title, ylabel):
    """Draws one training curve, with the matching validation curve when the fit made one.

    A run trains for a fixed number of epochs with no held-out set to stop on, so the
    history usually holds training curves only; a fit that was given validation data
    still gets its second curve drawn.
    """
    axis.plot(history.history[training_key], label='training')
    if validation_key in history.history:
        axis.plot(history.history[validation_key], label='validation')
    axis.set_title(title)
    axis.set_xlabel('Epoch')
    axis.set_ylabel(ylabel)
    axis.legend(loc='best')


def show_results(history, metrics, save_path):
    """Writes the accuracy and loss curves to ``save_path`` and shows them.

    Args:
        history: What ``model.fit`` returned, whose ``history`` mapping holds one entry
            per epoch for 'accuracy' and 'loss', and for 'val_accuracy' and 'val_loss'
            only when the fit was given validation data.
        metrics (dict): The scores the run was measured at, keyed 'test_loss' and
            'test_accuracy'. These are the numbers the run's record carries.
        save_path: Where to write the figure.
    """
    logger.info("Test loss: %s", metrics["test_loss"])
    logger.info("Test accuracy: %s", metrics["test_accuracy"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    _curve(ax1, history, 'accuracy', 'val_accuracy', 'Model Accuracy', 'Accuracy')
    _curve(ax2, history, 'loss', 'val_loss', 'Model Loss', 'Loss')

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()
