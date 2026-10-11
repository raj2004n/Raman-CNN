"""The training curves, the scores a run was measured at, and what it scored per class."""

from __future__ import annotations

import logging

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix

logger = logging.getLogger(__name__)


class Plateau:
    """The paper's learning rate schedule: drop the rate after a run of flat epochs.

    An epoch is flat unless its validation loss falls by more than min_delta below the best so
    far, and the rate is multiplied by the factor once patience flat epochs have run together.

    Attributes:
        best (float | None): The lowest validation loss seen, or None before the first epoch.
        wait (int): How many consecutive epochs have failed to improve on it.
        drops (int): How many times the rate has been dropped.
    """

    def __init__(self, optimizer, cfg):
        """Reads the schedule's settings and holds the optimiser it steps.

        Args:
            optimizer: The optimiser whose learning rate is read and written in place.
            cfg (TrainConfig): The run's settings, read for the factor, the patience and
                min_delta.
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

    Every epoch whose loss is the best so far has its weights copied to the processor, and the fit
    ends once patience consecutive epochs have failed to beat them. The copy goes back whatever the
    fit ended on, so the model a run saves is the one its score was measured at.

    Attributes:
        best (float | None): The lowest validation loss seen, or None before the first epoch.
        best_epoch (int): The epoch that loss belongs to, counted from zero.
        wait (int): How many consecutive epochs have failed to improve on it.
    """

    def __init__(self, patience, min_delta=0.0):
        """Reads how long to wait and how much of a fall counts as an improvement.

        Args:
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

    The probabilities are sorted ascending and read from the end, so the k highest come first
    without a full descending sort of the row.

    Args:
        probabilities (np.ndarray): The class probabilities, one row per spectrum.
        true_indices (np.ndarray): The true class of each spectrum, in label order.
        k (int): How many of the highest-probability classes to count.

    Returns:
        int: The number of spectra the true class was ranked within the first k of.
    """
    probabilities = np.asarray(probabilities)
    true_indices = np.asarray(true_indices)
    ranked = np.argsort(probabilities, axis=1)[:, ::-1][:, :k]
    return int((ranked == true_indices[:, np.newaxis]).any(axis=1).sum())


def confidence_gap(probabilities):
    """The mean margin between each spectrum's best guess and its second best.

    Each row is sorted ascending and its two highest taken apart, so the gap is the top-1
    probability less the top-2 one, averaged over the spectra.

    Args:
        probabilities (np.ndarray): The class probabilities, one row per spectrum.

    Returns:
        float: The mean margin, and zero for a set whose rows hold a single class, which has no
        second class to take a margin against.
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
        dict: n spectra scored, top1 and top3 as the fractions of them whose true class was the
        best guess or among the three best, and confidence_gap as their mean. An empty set
        scores zero throughout.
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

    Each number is averaged over the folds with its population standard deviation beside it.

    Args:
        reports (Sequence[dict]): One held_out_report per fold.

    Returns:
        dict: n over all the folds; top1, top3 and confidence_gap as their means over the folds;
        and top1_std, top3_std and confidence_gap_std as their standard deviations. An empty
        list scores zero throughout, which does not divide by its length.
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

    The per-class rows are sklearn's classification_report over the classes in the order given,
    so a class the model never predicted still appears with a zero row, and the matrix is its
    confusion_matrix over the same labels.

    Args:
        true_labels (Sequence[str]): The held-out labels, as the archive names them.
        predicted_labels (Sequence[str]): The model's answers for the same spectra.
        classes (Sequence[str]): Every class the model was trained on, in label order.

    Returns:
        dict: per_class keyed by label, each with precision, recall, f1_score and support;
        macro averaging those over the classes; labels in the order used; and confusion_matrix,
        whose rows are the true class and columns the predicted one.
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

    Each epoch's mean is taken over the folds that reached it, so the folds that stopped early
    drop out of the tail rather than padding it with a guess.

    Args:
        curves (Sequence[Sequence[float]]): One series per fold, each of a different length.

    Returns:
        list: The mean of the series at each epoch, as long as the longest of them.
    """
    longest = max(len(values) for values in curves)
    return [
        float(np.mean([values[epoch] for values in curves if epoch < len(values)]))
        for epoch in range(longest)
    ]


def _curve(axis, histories, training_key, validation_key, title, ylabel):
    """Draws one training curve per fold, with the mean over the folds drawn over them.

    The folds are drawn thin and faint and the mean bold over them, so a fold that stopped early
    or scored unlike the rest is visible rather than averaged away into one line.

    Args:
        axis: The matplotlib axes to draw on.
        histories (Sequence[dict]): Each fold's training history, in fold order.
        training_key, validation_key (str): The history keys the two curves are read from.
        title, ylabel (str): The axes title and its y label.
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
    """Writes the accuracy and loss curves to save_path and shows them.

    The run's scores are logged, then one pair of axes is drawn through _curve per quantity and
    written out at 150 dpi. A fold whose history holds no validation keys contributes a
    training curve alone, which is what a run whose classes are all single spectra produces.

    Args:
        histories (Sequence[dict]): Each fold's training history, in fold order, holding one
            value per epoch for 'accuracy' and 'loss', and for 'val_accuracy' and 'val_loss'
            only where that fold was given spectra to watch.
        metrics (dict): The scores the run was measured at, keyed 'test_loss', 'test_loss_std',
            'test_accuracy', 'test_accuracy_std' and 'n_folds'.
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
