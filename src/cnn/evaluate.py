"""The training curves, the score the run was measured at, and what it scored per class.

``show_results`` plots the histories the folds' fits returned, with the mean over the folds
drawn over them, and logs the numbers beside it. The numbers are handed in rather than measured
here: the training flow already evaluates each model on the spectra its fold held out, and
measuring it again here would mean the figure and the record could disagree about the same run.

The same module holds what a fit is driven and measured by rather than scored by: ``Plateau``,
which reads the validation loss to schedule the learning rate, ``EarlyStop``, which reads it to
end the fit and keeps the weights of the epoch it liked best, and ``class_scores``, which breaks
a single accuracy down into the classes it was averaged over. ``held_out_report`` and
``fold_summary`` hold the rest of what a run reports about its held-out spectra: how often the
true class was among the top three, and how far the model's best guess stood ahead of its
second.
"""

from __future__ import annotations

import logging

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix

logger = logging.getLogger(__name__)


class Plateau:
    """The paper's learning rate schedule: drop the rate after a run of flat epochs.

    The paper reduces the learning rate by a factor of 0.7 after three consecutive epochs with
    no improvement in the validation loss. An epoch improves on the best when the loss falls by
    more than ``min_delta`` below it, and any fall, however small, becomes the new best: what
    has to happen three times over to earn a drop is a run of epochs that did nothing, not a run
    of epochs that did not do much. An epoch at the same loss as the best is therefore not an
    improvement, and three of them are enough.

    A drop takes effect on the epoch after the one that earned it, which is where the fit reads
    the rate again.

    Attributes:
        best (float | None): The lowest validation loss seen, or None before the first epoch.
        wait (int): How many consecutive epochs have failed to improve on it.
        drops (int): How many times the rate has been dropped. A run that never dropped it
            trained at one rate throughout, which is worth being able to tell from the record.
    """

    def __init__(self, optimizer, cfg):
        """Args:
            optimizer: The optimiser whose learning rate is read and written in place.
            cfg (TrainConfig): The run's settings, read for the factor, the patience and
                ``min_delta``.
        """
        self.optimizer = optimizer
        self.factor = cfg.lr_drop_factor
        self.patience = cfg.lr_patience
        self.min_delta = cfg.min_delta
        self.best = None
        self.wait = 0
        self.drops = 0

    def step(self, loss):
        """Reads one epoch's validation loss, and drops the rate once the run has earned it."""
        if self.best is None or loss - self.min_delta < self.best:
            self.best = loss
            self.wait = 0
            return
        self.wait += 1
        if self.wait >= self.patience:
            self.wait = 0
            self.drops += 1
            for group in self.optimizer.param_groups:
                group["lr"] *= self.factor


class EarlyStop:
    """The paper's stop on the validation loss, which keeps the weights of the best epoch.

    The paper stops the fit after five consecutive epochs with no improvement in the validation
    loss. The epochs past the best one are the ones the patience was spent on, so the weights
    the run keeps are those of the best epoch and not of the last: keeping the last would be
    keeping the overfitting the stop exists to avoid. The best weights are restored whether the
    fit stopped early or ran its epoch cap out, so the model a run saves is the one the run's
    score was measured at either way.

    The first epoch always improves, since there is nothing before it to beat, so a fit that
    watches a loss always has a best epoch to fall back on.

    The weights are held on the processor. A second copy of a model on the card is memory the
    fit has better uses for, and the copy is only read back once.

    Attributes:
        best (float | None): The lowest validation loss seen, or None before the first epoch.
        best_epoch (int): The epoch that loss belongs to, counted from zero.
        wait (int): How many consecutive epochs have failed to improve on it.
    """

    def __init__(self, patience, min_delta=0.0):
        """Args:
            patience (int): How many consecutive epochs without an improvement to allow.
            min_delta (float): The fall in the loss that counts as an improvement.
        """
        self.patience = patience
        self.min_delta = min_delta
        self.best = None
        self.best_epoch = 0
        self.best_weights = None
        self.wait = 0

    def step(self, loss, model, epoch):
        """Reads one epoch's validation loss and keeps the model if this is the best so far.

        Args:
            loss (float): The epoch's validation loss.
            model: The model as it stands at the end of that epoch.
            epoch (int): The epoch's number, counted from zero.

        Returns:
            bool: Whether the fit has been given as many flat epochs as it is allowed, and
            should end here.
        """
        self.wait += 1
        if self.best is None or loss - self.min_delta < self.best:
            self.best = loss
            self.best_epoch = epoch
            self.best_weights = {
                name: value.detach().to("cpu").clone()
                for name, value in model.state_dict().items()
            }
            self.wait = 0
            return False
        return self.wait >= self.patience

    def restore(self, model):
        """Puts the best epoch's weights back into the model, if a fit kept any."""
        if self.best_weights is not None:
            model.load_state_dict(self.best_weights)


def ranked_hits(probabilities, true_indices, k):
    """How many spectra have their true class among the k the model ranked highest.

    A top-1 score asks only whether the best guess was right, so a model that puts the
    right mineral second every time scores nothing by it and is a different model from one
    that scatters its errors across the classes. Counting the true class anywhere in the
    first k is what tells those two apart, and the paper reports it beside its top-1
    accuracy for exactly that reason.

    Args:
        probabilities (np.ndarray): The class probabilities, one row per spectrum.
        true_indices (np.ndarray): The true class of each spectrum, in label order.
        k (int): How many of the highest-probability classes to count.

    Returns:
        int: The number of spectra the true class was ranked within the first k of.
    """
    probabilities = np.asarray(probabilities)
    true_indices = np.asarray(true_indices)
    # Sorted ascending and read from the end, so the k highest come first without a full
    # descending sort of the whole row.
    ranked = np.argsort(probabilities, axis=1)[:, ::-1][:, :k]
    return int((ranked == true_indices[:, np.newaxis]).any(axis=1).sum())


def confidence_gap(probabilities):
    """The mean margin between each spectrum's best guess and its second best.

    The confidence gap is the top-1 softmax probability minus the top-2 one, taken per
    spectrum and averaged over the set. It measures decision certainty where accuracy
    measures decisions: a model that can tell its classes apart puts one clearly ahead of
    the rest and sits near one, and one that cannot sits near zero however often it happens
    to guess right.

    A run with a single class has no second class to take a margin against, and reports a
    gap of zero.
    """
    probabilities = np.asarray(probabilities)
    if probabilities.shape[1] < 2:
        return 0.0
    ordered = np.sort(probabilities, axis=1)
    return float((ordered[:, -1] - ordered[:, -2]).mean())


def held_out_report(probabilities, true_indices):
    """Top-1, Top-3 and the confidence gap over one set of scored spectra.

    Args:
        probabilities (np.ndarray): The class probabilities, one row per spectrum.
        true_indices (np.ndarray): The true class of each spectrum, in label order.

    Returns:
        dict: ``n`` spectra scored, ``top1`` and ``top3`` as the fractions of them whose true
        class was the best guess or among the three best, and ``confidence_gap`` as their mean.
        A set with no spectra scores zero throughout, which is the only value there is to
        report about nothing.
    """
    probabilities = np.asarray(probabilities)
    true_indices = np.asarray(true_indices)
    scored = len(true_indices)
    if not scored:
        return {"n": 0, "top1": 0.0, "top3": 0.0, "confidence_gap": 0.0}
    return {
        "n": int(scored),
        "top1": ranked_hits(probabilities, true_indices, 1) / scored,
        "top3": ranked_hits(probabilities, true_indices, 3) / scored,
        "confidence_gap": confidence_gap(probabilities),
    }


def fold_summary(reports):
    """The mean and the spread over the folds of what each fold scored.

    A run reports its held-out score as the mean over the folds with the spread beside it,
    because the folds differ only in which spectra they held out and the run has to say how
    much they differed. Every number a run reports about its held-out spectra follows that
    convention, so a shift's row and the run's own report are read the same way and the
    unmoved row of a sweep repeats the numbers above it.

    Args:
        reports (Sequence[dict]): One ``held_out_report`` per fold.

    Returns:
        dict: ``n`` spectra over all the folds, and ``top1``, ``top3`` and ``confidence_gap``
        with a ``_std`` beside each, as the mean and the population standard deviation over
        the folds. An empty list scores zero throughout, which does not divide by its length.
    """
    if not reports:
        empty = {"n": 0, "top1": 0.0, "top3": 0.0, "confidence_gap": 0.0}
        return {**empty, "top1_std": 0.0, "top3_std": 0.0, "confidence_gap_std": 0.0}

    summary = {"n": int(sum(report["n"] for report in reports))}
    for key in ("top1", "top3", "confidence_gap"):
        values = np.array([report[key] for report in reports], dtype=float)
        summary[key] = float(values.mean())
        summary[f"{key}_std"] = float(values.std())
    return summary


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


def _mean_curve(curves):
    """The mean of several epoch series, one point per epoch.

    The folds stop on their own validation losses, so they do not all run the same number of
    epochs. Each epoch's mean is taken over the folds that reached it, so the line is the mean
    of what was actually run rather than of a gap filled in with a guess.
    """
    longest = max(len(values) for values in curves)
    return [
        float(np.mean([values[epoch] for values in curves if epoch < len(values)]))
        for epoch in range(longest)
    ]


def _curve(axis, histories, training_key, validation_key, title, ylabel):
    """Draws one training curve per fold, with the mean over the folds drawn over them.

    A run whose classes are all single spectra has nothing to watch, so its histories hold
    training curves only; every other fit is handed a validation slice and gets both, which
    is what the two monitors were reading when they scheduled the rate and stopped the fit.

    The folds are drawn thin and faint and the mean bold over them, so a fold that stopped
    early or scored unlike the rest is visible rather than averaged away into one line.
    """
    training = [history[training_key] for history in histories]
    for values in training:
        axis.plot(values, color='tab:blue', linewidth=1, alpha=0.35)
    axis.plot(_mean_curve(training), color='tab:blue', linewidth=2, label='training')

    validation = [
        history[validation_key] for history in histories
        if validation_key in history
    ]
    if validation:
        for values in validation:
            axis.plot(values, color='tab:orange', linewidth=1, alpha=0.35)
        axis.plot(_mean_curve(validation), color='tab:orange', linewidth=2, label='validation')

    axis.set_title(title)
    axis.set_xlabel('Epoch')
    axis.set_ylabel(ylabel)
    axis.legend(loc='best')


def show_results(histories, metrics, save_path):
    """Writes the accuracy and loss curves to ``save_path`` and shows them.

    Args:
        histories (Sequence[dict]): Each fold's training history, in fold order, holding one
            value per epoch for 'accuracy' and 'loss', and for 'val_accuracy' and 'val_loss'
            only when that fold was given spectra to watch.
        metrics (dict): The scores the run was measured at, keyed 'test_loss', 'test_loss_std',
            'test_accuracy', 'test_accuracy_std' and 'n_folds'. These are the numbers the run's
            record carries, each one averaged over the folds.
        save_path: Where to write the figure.
    """
    logger.info(
        "Test accuracy: %s (+/- %s over %s folds)",
        metrics["test_accuracy"], metrics["test_accuracy_std"], metrics["n_folds"],
    )
    logger.info("Test loss: %s (+/- %s)", metrics["test_loss"], metrics["test_loss_std"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    _curve(ax1, histories, 'accuracy', 'val_accuracy', 'Model Accuracy', 'Accuracy')
    _curve(ax2, histories, 'loss', 'val_loss', 'Model Loss', 'Loss')

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()
