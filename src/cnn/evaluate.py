"""The training curves, the score the run was measured at, and what it scored per class.

``show_results`` plots the history a fit returned and logs the two numbers beside it. The
numbers are handed in rather than measured here: the training flow already evaluates the
model on the held-out spectra to write the score into the run's record, and measuring it a
second time here would mean the figure and the record could disagree about the same run.

The same module holds what a fit is driven and measured by rather than scored by:
``EpochTimer``, which records how long each epoch took, ``held_out_callbacks``, which reads
the validation loss to schedule the learning rate and to stop the fit, and ``class_scores``,
which breaks a single accuracy down into the classes it was averaged over.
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


def held_out_callbacks(cfg):
    """The paper's two monitors on the validation loss.

    The paper reduces the learning rate by a factor of 0.7 after three consecutive epochs
    with no improvement in the validation loss, and stops the fit after five, so the fit ends
    itself rather than running ``epochs`` out. Both monitors read ``val_loss``, which exists
    only once the fit has been handed validation data, so a run with no spectrum to watch gets
    neither and runs its epoch cap in full.

    The stop keeps the weights of the best epoch rather than the last. The paper says the fit
    is terminated and not what is kept, and the epochs past the best one are the ones the
    patience was spent on, so keeping them would be keeping the overfitting the stop exists to
    avoid.

    Args:
        cfg (TrainConfig): The run's settings, read for the factor, the two patiences and the
            smallest fall in the loss that counts as an improvement.

    Returns:
        list: The two callbacks, in the order the fit is given them.
    """
    return [
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=cfg.lr_drop_factor,
            patience=cfg.lr_patience,
            min_delta=cfg.min_delta,
            verbose=0,
        ),
        keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=cfg.early_stop_patience,
            min_delta=cfg.min_delta,
            restore_best_weights=True,
            verbose=0,
        ),
    ]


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

    A run whose classes are all single spectra has nothing to watch, so its history holds
    training curves only; every other fit is handed a validation slice and gets both, which
    is what the two monitors were reading when they scheduled the rate and stopped the fit.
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
