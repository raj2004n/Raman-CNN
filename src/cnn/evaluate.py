"""The training curves, the score the run was measured at, and what it scored per class.

``show_results`` plots the history a fit returned and logs the two numbers beside it. The
numbers are handed in rather than measured here: the training flow already evaluates the
model on the held-out spectra to write the score into the run's record, and measuring it a
second time here would mean the figure and the record could disagree about the same run.

The same module holds the two things a fit is measured with rather than scored by:
``EpochTimer``, which records how long each epoch took, and ``class_scores``, which breaks
a single accuracy down into the classes it was averaged over.
"""

from __future__ import annotations

import logging
import time

import keras
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix

logger = logging.getLogger(__name__)


class EpochTimer(keras.callbacks.Callback):
    """Records how long each epoch took.

    Keras reports what an epoch scored but not how long it ran, and two runs that differ
    in size or in tier are only comparable with that time beside their numbers. The run is
    attached to a fit and read off once it returns.
    """

    def __init__(self):
        super().__init__()
        self.epoch_seconds = []
        self._started = None

    def on_epoch_begin(self, epoch, logs=None):
        self._started = time.monotonic()

    def on_epoch_end(self, epoch, logs=None):
        if self._started is not None:
            self.epoch_seconds.append(time.monotonic() - self._started)


def class_scores(true_labels, predicted_labels, classes):
    """Per-class scores and the confusion matrix over the held-out spectra.

    A single accuracy over many classes does not say which classes carry it, so the report
    is kept class by class and the misplacements are kept as a matrix. The classes are
    passed in rather than read off the two label sets, so a class the model never predicted
    still appears with a zero row instead of being left out of the report.

    Args:
        true_labels (Sequence[str]): The held-out labels, as the archive names them.
        predicted_labels (Sequence[str]): The model's answers for the same spectra.
        classes (Sequence[str]): Every class the model was trained on, in label order.

    Returns:
        dict: ``per_class`` keyed by label, each with ``precision``, ``recall``,
        ``f1_score`` and ``support``; ``macro`` averaging those over the classes;
        ``labels`` in the order used; and ``confusion_matrix``, whose rows are the true
        class and columns the predicted one.
    """
    labels = [str(label) for label in classes]
    report = classification_report(
        true_labels, predicted_labels, labels=labels, output_dict=True, zero_division=0
    )
    per_class = {
        label: {
            "precision": float(report[label]["precision"]),
            "recall": float(report[label]["recall"]),
            "f1_score": float(report[label]["f1-score"]),
            "support": int(report[label]["support"]),
        }
        for label in labels
    }
    matrix = confusion_matrix(true_labels, predicted_labels, labels=labels)
    return {
        "per_class": per_class,
        "macro": {
            "precision": float(report["macro avg"]["precision"]),
            "recall": float(report["macro avg"]["recall"]),
            "f1_score": float(report["macro avg"]["f1-score"]),
            "support": int(report["macro avg"]["support"]),
        },
        "labels": labels,
        "confusion_matrix": [[int(count) for count in row] for row in matrix],
    }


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
