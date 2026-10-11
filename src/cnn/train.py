"""Trains the Raman CNN and writes one run directory for prediction to load.

The training flow is a function of a ``TrainConfig`` rather than module level code, so
importing this module does not train anything and a second dataset, or the other
architecture, is a different settings file rather than an edit. The command line entry
point is ``main``, and its defaults come from the file it is pointed at, so what the help
text offers and what a run reads cannot disagree.

A run is also mirrored into MLflow when the tracking extra is installed and the config
asks for it, which is a second, searchable copy of the same facts. The run directory is
written either way and stays the record a prediction loads.
"""

import argparse
import logging
import time
from dataclasses import dataclass, replace

import numpy as np
from keras.utils import plot_model, set_random_seed, to_categorical
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_class_weight

from src import logs
from src.config import TrainConfig, load_train
from src.cnn import runs, tracking
from src.cnn.cnn_preprocessing import (
    build_augmented_dataset,
    standardise_data,
    stratified_folds,
    validation_split,
)
from src.cnn.evaluate import EpochTimer, class_scores, held_out_callbacks, show_results
from src.cnn.model import MODELS
from src.data.rruff import load_archive, mineral, prune_small_classes, select_for_training, substance

logger = logging.getLogger(__name__)


@dataclass
class Fold:
    """What one cross-validation fold produced: what it held out, its fit, and its score.

    Held rather than written as it finishes, because the run reports a mean over the folds and
    which fold's model the run directory keeps is not known until every fold has been scored.
    A model is small beside the spectra it was fitted on, so holding them until then costs
    little.
    """

    number: int
    test_index: np.ndarray
    model: object
    history: object
    test_loss: float
    test_accuracy: float
    epochs_run: int
    best_epoch: int | None
    y_true: np.ndarray
    y_predicted: np.ndarray
    counts: dict
    class_balance: dict
    seconds: float
    epoch_seconds: list


def _fit_fold(cfg, number, x_spectra, y_data, substances, encoder, num_classes, rng,
               train_index, test_index):
    """Fits one fold of the cross-validation and scores it on the spectra it held out.

    Everything the fold is measured and fitted by is its own. Its class weights come off its own
    augmented fit set, and its initial weights are drawn from a seed taken from the run's seed
    and the fold's number, so the folds are that many independent fits of one recipe rather than
    that many copies of a single fit.

    Args:
        cfg (TrainConfig): The settings the run reads.
        number (int): Which fold this is, counted from zero. It goes into the seed, so it is part
            of what makes the fold a different fit, and not part of anything a reader sees.
        x_spectra (np.ndarray): Every screened spectrum, already standardised onto the shared
            axis, shaped (spectra, points, 1).
        y_data (np.ndarray): The class label of every spectrum.
        substances (np.ndarray): The substance label of every spectrum. Two spectra of one
            mineral measured at different laser wavelengths are the same class but sit on
            different bands, so the linear-combination augmentation is kept within a substance.
        encoder (LabelEncoder): Fitted on every class of the run.
        num_classes (int): How many classes the encoder was fitted on.
        rng (np.random.Generator): The run's generator, drawn from here in fold order, so the
            folds differ from one another and the run as a whole still repeats from one seed.
        train_index (np.ndarray): The spectra this fold is fitted on.
        test_index (np.ndarray): The spectra this fold holds out.

    Returns:
        Fold: What the fold held out, what it fitted, and what it scored.
    """
    y_train_labels = y_data[train_index]
    y_test_labels = y_data[test_index]

    # The slice the fit watches is drawn from this fold's own training part and before the
    # augmentation: a copy of a spectrum is not an independent measurement of it, so holding
    # copies of one spectrum out while fitting on the others would leave the fit watching what
    # it is training on. This fold's held-out spectra are drawn here too and read only after the
    # fit, so the score never decides how long the fold trains.
    fit_index, validation_index = validation_split(y_train_labels, rng, cfg.validation_fraction)
    fit_global = train_index[fit_index]
    validation_global = train_index[validation_index]

    # A slice of nothing comes back with a count of zero and the label encoder has nothing to
    # name, so the integers are zeroed here rather than handed an empty array it would return
    # untyped.
    validation_integers = (
        encoder.transform(y_train_labels[validation_index]) if len(validation_index)
        else np.zeros(0, dtype=int)
    )

    # With no spectrum to watch there is no validation loss either, so the fit is handed neither
    # the data nor the monitors that read it and runs its epoch cap in full. That is the one case
    # where ``cfg.epochs`` is the schedule rather than a cap.
    watched = len(validation_index) > 0

    y_test = to_categorical(encoder.transform(y_test_labels), num_classes)
    y_fit_labels = y_train_labels[fit_index]

    # Rows are taken out of the standardised set rather than standardising each part on its own,
    # which is the same numbers because standardising a spectrum takes no statistic over the
    # set, and which copies only the rows the fold needs.
    x_fit = x_spectra[fit_global]
    x_validation = x_spectra[validation_global]
    x_test = x_spectra[test_index]

    x_all, y_all_labels = build_augmented_dataset(
        x_fit,
        y_fit_labels,
        substances[fit_global],
        n_shift=cfg.n_shift,
        n_noise=cfg.n_noise,
        n_amplitude=cfg.n_amplitude,
        n_gaussian=cfg.n_gaussian,
        n_resample=cfg.n_resample,
        rng=rng,
        max_shift=cfg.shift_samples,
        noise_fraction=cfg.noise_fraction,
        amplitude_scale=cfg.amplitude_scale,
        gaussian_sigma=cfg.gaussian_sigma,
        min_resample_points=cfg.min_resample_points,
    )

    # The network's initial weights are drawn when the layers are built, and Keras takes those
    # draws from its own global state, so this is the one setting a run cannot pass down as an
    # argument. The fold's number goes into the seed so that the folds are not one fit repeated,
    # and it comes off the run's seed so that the whole run still repeats from a single number.
    set_random_seed(cfg.seed + number)
    model = MODELS[cfg.model](num_classes, cfg.input_size, cfg.architecture)
    model.summary()

    # create a class array of ints, since classes are labelled as string
    classes_array = np.arange(num_classes)
    y_all_integers = encoder.transform(y_all_labels)
    class_weights = compute_class_weight(class_weight='balanced', classes=classes_array, y=y_all_integers)
    class_weight_dict = dict(enumerate(class_weights))

    y_all = to_categorical(y_all_integers, num_classes)

    # How this fold's split balanced the classes, and how much data each class brought to its
    # fit. The weights are computed here rather than read from the config, so two runs over
    # different tiers can share every setting and still train differently; the counts and the
    # weights travel with the fold so that difference is readable. The weights are read off the
    # augmented fit set, so the slice the fit watches carries no weight of its own: it is never
    # trained on.
    train_counts = np.bincount(encoder.transform(y_train_labels), minlength=num_classes)
    fit_counts = np.bincount(encoder.transform(y_fit_labels), minlength=num_classes)
    validation_counts = np.bincount(validation_integers, minlength=num_classes)
    augmented_counts = np.bincount(y_all_integers, minlength=num_classes)
    class_balance = {
        str(label): {
            "train_count": int(train_counts[index]),
            "fit_count": int(fit_counts[index]),
            "validation_count": int(validation_counts[index]),
            "augmented_count": int(augmented_counts[index]),
            "weight": float(class_weight_dict[index]),
        }
        for index, label in enumerate(encoder.classes_)
    }
    counts = {
        "n_train": int(len(train_index)),
        "n_fit": int(len(fit_index)),
        "n_validation": int(len(validation_index)),
        "n_test": int(len(test_index)),
        "n_augmented": int(len(x_all)),
    }

    timer = EpochTimer()
    callbacks = [timer]
    fit_kwargs = {}
    if watched:
        callbacks.extend(held_out_callbacks(cfg))
        fit_kwargs["validation_data"] = (
            x_validation, to_categorical(validation_integers, num_classes),
        )
    else:
        logger.info(
            "Fold %s: no class can spare a spectrum, so the fit is given nothing to watch",
            number + 1,
        )

    started = time.monotonic()
    history = model.fit(
        x_all, y_all,
        epochs=cfg.epochs,
        class_weight=class_weight_dict,
        callbacks=callbacks,
        **fit_kwargs,
        )
    seconds = time.monotonic() - started

    # The fit is stopped by the loss on the slice it watches, and it keeps the weights of the
    # best epoch on that slice, so how long it ran is a fact of this fold and not of its config:
    # ``cfg.epochs`` is only the cap. Neither the epoch count nor the best epoch can be
    # recovered from the config afterwards, so both are recorded beside the score.
    epochs_run = len(history.history["loss"])
    best_epoch = int(np.argmin(history.history["val_loss"])) if watched else None
    logger.info(
        "Fold %s: fit ran %s epochs over %s spectra, best validation loss at %s",
        number + 1, epochs_run, len(x_all), best_epoch,
    )

    test_loss, test_accuracy = model.evaluate(x_test, y_test, verbose=0)
    y_predicted = encoder.inverse_transform(np.argmax(model.predict(x_test, verbose=0), axis=1))

    return Fold(
        number=number,
        test_index=test_index,
        model=model,
        history=history,
        test_loss=float(test_loss),
        test_accuracy=float(test_accuracy),
        epochs_run=epochs_run,
        best_epoch=best_epoch,
        y_true=y_test_labels,
        y_predicted=y_predicted,
        counts=counts,
        class_balance=class_balance,
        seconds=seconds,
        epoch_seconds=timer.epoch_seconds,
    )


def train(cfg: TrainConfig) -> runs.RunManifest:
    """Runs one training job and returns the manifest written for it.

    The folders the config names are read and screened to the spectra a run trains on, and every
    one of them is put on the shared axis. The spectra are then dealt into ``cfg.folds`` folds
    by ``stratified_folds``, and each fold in turn holds out its share of every class, sets aside
    a slice of what is left for its fit to watch, augments the rest and is fitted on them. The
    score the run reports is the mean over the folds with the spread beside it, and because every
    spectrum is held out in exactly one fold that mean is measured over the whole screened set
    rather than over one draw of it. Each fold ends itself when the loss on its own watched slice
    stops improving, so ``cfg.epochs`` is a cap and not the schedule, and the spectra a fold holds
    out play no part in how long it trains.

    The run directory keeps the model of the fold whose score is nearest the mean the run
    reports, so the number and the weights that travel together describe the same fit. It records
    the input size and the wavenumber range, because a prediction has to reproduce both, and it
    records the seed, the dataset digests, the versions the run used and the architecture of the
    network it built, so the score it reports can be traced back to a run that can be repeated
    and which network produced it does not have to be inferred from the run's name. It records a
    score for every fold beside the mean, since folds that agree and folds that do not carry the
    same mean.

    When ``cfg.track`` is set and MLflow is installed the same facts are mirrored to a tracked
    run, whose id goes into the manifest; otherwise the run directory is written alone and
    nothing is tracked. The tracked copy also holds facts the directory does not, because they
    are wanted for reading a result rather than for loading a model: how each fold's split
    balanced the classes, the class by class held-out scores and the confusion matrix over all
    the folds pooled, which spectra were held out, and how long the fits took.

    The network built is the one ``cfg.model`` names, from the settings in ``cfg.architecture``,
    so a run which varies one of those settings is repeatable from its own record; a name no
    builder has is refused before anything is read.

    Raises:
        ValueError: ``cfg.model`` does not name a builder in ``src.cnn.model.MODELS``.
    """
    if cfg.model not in MODELS:
        raise ValueError(
            f"{cfg.model!r} is not an architecture this framework builds; "
            f"choose one of {', '.join(sorted(MODELS))}"
        )

    run_name = cfg.name or runs.new_run_name()
    run_dir = runs.run_directory(run_name)

    # The run directory is created before anything is written into it, and a run under a name
    # that has not been used before is the ordinary case. Creating it only when the manifest is
    # saved left that case failing on the model diagram with no such file or directory.
    run_dir.mkdir(parents=True, exist_ok=True)

    # The architecture comes out of the run's config, so the settings the model is built from
    # are the ones the run's own record and its tracked copy both name. A config built here
    # instead would be a second object whose agreement with the record lasts only as long as
    # the defaults do.
    arch = cfg.architecture

    # Everything the run does sits inside the tracked block, so an exception part way
    # through still closes the MLflow run rather than leaving one open. The block does
    # nothing when tracking is off or MLflow is not installed.
    with tracking.run(cfg, run_name, arch=arch, enabled=cfg.track) as tracked:
        # The one source of randomness for the data side: this generator decides which fold each
        # spectrum lands in, which spectra of a fold the fit watches, and how the rest are
        # augmented. It is a local generator rather than a seed set on the global one, so the run
        # is repeatable from its config no matter what else in the process draws random numbers.
        # The folds draw from it in fold order, which is what makes them differ from one another.
        rng = np.random.default_rng(cfg.seed)

        spectra_list, headers = load_archive(cfg.dataset, cfg.folders, cfg.file_pattern)
        spectra_list, headers = select_for_training(
            spectra_list, headers, cfg.unconfirmed_status, cfg.max_wavenumber
        )
        spectra_list, headers = prune_small_classes(spectra_list, headers, cfg.min_class_samples)

        y_data = np.array([mineral(header) for header in headers])
        substances = np.array([substance(header) for header in headers])

        # one hot encoding
        le = LabelEncoder()
        le.fit(y_data)

        classes = le.classes_
        num_classes = len(classes)

        # Every spectrum goes onto the one axis before anything is split, so that a spectrum
        # carries the same points and the same scale whichever fold it ends up in. The split is
        # taken over that axis rather than over the raw spectra, so a fold's rows can be read
        # straight back out of it.
        x_spectra = standardise_data(spectra_list, cfg.input_size, cfg.x_min, cfg.x_max)

        folds = stratified_folds(y_data, rng, cfg.folds)

        results = []
        total_seconds = 0.0
        epoch_seconds = []
        for number, (train_index, test_index) in enumerate(folds):
            fold = _fit_fold(
                cfg, number, x_spectra, y_data, substances, le, num_classes, rng,
                train_index, test_index,
            )
            results.append(fold)
            total_seconds += fold.seconds
            epoch_seconds.extend(fold.epoch_seconds)

        accuracies = np.array([fold.test_accuracy for fold in results])
        losses = np.array([fold.test_loss for fold in results])

        # The model the run directory keeps is the one of the fold whose held-out score is
        # nearest the mean the run reports, so the number and the weights that travel together
        # describe the same fit. The folds differ only in which share of each class each held
        # out, so they are near copies of one another and keeping all of them would be keeping
        # near copies of one model. Folds are numbered from one wherever a reader sees them,
        # though the fit's seeds count from zero.
        saved_fold = int(np.argmin(np.abs(accuracies - accuracies.mean()))) + 1

        # The spread is the population standard deviation rather than the sample one, so that a
        # run asked for a single fold still has a spread it can record.
        metrics = {
            "test_accuracy": float(accuracies.mean()),
            "test_accuracy_std": float(accuracies.std()),
            "test_loss": float(losses.mean()),
            "test_loss_std": float(losses.std()),
            "n_folds": len(results),
            "saved_fold": saved_fold,
            "epochs_run": int(sum(fold.epochs_run for fold in results)),
        }
        logger.info(
            "Held-out accuracy: %.4f +/- %.4f over %s folds and %s spectra",
            metrics["test_accuracy"], metrics["test_accuracy_std"], len(results), len(y_data),
        )

        # One row per fold, so a report can show whether the folds agreed instead of only what
        # they averaged to. The sizes each fold trained on are here rather than in the run's
        # own counts, since they differ from fold to fold by a spectrum or so by construction.
        fold_records = [
            {
                "fold": fold.number + 1,
                "test_loss": fold.test_loss,
                "test_accuracy": fold.test_accuracy,
                "epochs_run": fold.epochs_run,
                "best_epoch": fold.best_epoch,
                "seconds": round(fold.seconds, 3),
                **fold.counts,
            }
            for fold in results
        ]

        # Every spectrum is held out in exactly one fold, so the folds' predictions pool into one
        # answer per spectrum and the class by class report is taken over the whole screened set
        # rather than over a fifth of it. The accuracy above is one number averaged over every
        # class, which is why the breakdown and the misplacements are read here as well. The
        # held-out spectra are named by the fields that identify a measurement, since the digests
        # pin the dataset but not the part of it the score was taken over, and they are listed in
        # the order the archive handed them over, whichever fold held each one out.
        y_true = np.concatenate([fold.y_true for fold in results])
        y_predicted = np.concatenate([fold.y_predicted for fold in results])
        scores = class_scores(y_true, y_predicted, classes)

        held_out_index = np.sort(np.concatenate([fold.test_index for fold in results]))
        held_out = [
            {
                "substance": substance(headers[index]),
                "rruff_id": headers[index].get("RRUFFID", "not recorded"),
            }
            for index in held_out_index
        ]

        # What the dataset held, which is the same whichever fold is looked at.
        counts = {
            "n_folds": len(results),
            "n_spectra": int(len(y_data)),
            "n_classes": num_classes,
        }

        # The class balance is a fact of each fold rather than of the run: what one fold trained
        # on is a different set of spectra from what another trained on, and the weights that
        # came off it are the ones that fold was fitted with.
        class_balance = {str(fold.number + 1): fold.class_balance for fold in results}

        kept = results[saved_fold - 1]
        plot_model(kept.model, to_file=run_dir / runs.MODEL_PLOT_NAME, show_shapes=True)

        # one directory per run, so the settings, the seed and the dataset travel with the
        # model instead of having to be remembered when predicting or when defending a number
        manifest = runs.save_run(
            run_dir,
            config=cfg,
            model=kept.model,
            encoder=le,
            metrics=metrics,
            folds=fold_records,
            mlflow_run_id=tracked.run_id,
        )
        logger.info("Wrote run '%s' to %s from fold %s", manifest.name, run_dir, saved_fold)

        # The curves are annotated with the scores measured above rather than with a second
        # evaluation, so the figure and the run's record cannot disagree about the same run.
        histories = [fold.history for fold in results]
        show_results(histories, metrics, run_dir / runs.TRAINING_CURVES_NAME)

        # The tracked copy is filled in last, once the run directory holds everything: the
        # curves exist only now, and the data digests and the architecture are read out of
        # the manifest rather than measured a second time. The model diagram stays in the run
        # directory: it is the largest of the files a run writes, and the layer list it draws
        # travels in the architecture instead. The remaining calls carry facts the directory
        # does not: how each fold's split balanced the classes, what the model scored class by
        # class over every fold pooled, which spectra were held out, and how long the fits took.
        tracked.log_history(histories)
        tracked.log_metrics(metrics)
        tracked.log_manifest(manifest)
        tracked.log_data(counts, class_balance)
        tracked.log_folds(fold_records)
        tracked.log_class_scores(scores)
        tracked.log_held_out(held_out)
        tracked.log_durations(total_seconds, epoch_seconds)
        tracked.log_files([
            run_dir / runs.MANIFEST_NAME,
            run_dir / runs.TRAINING_CURVES_NAME,
        ])

    return manifest


def parse_args(argv=None):
    """Reads the command line, taking every default from the settings file it names.

    ``--config`` is read on its own first, because the file it names is where every other
    default comes from. Two passes rather than one, since a default has to be known before
    the argument that offers it can be defined.
    """
    prefix = argparse.ArgumentParser(add_help=False)
    prefix.add_argument("--config", default=None)
    chosen = prefix.parse_known_args(argv)[0].config
    base = load_train(chosen)

    parser = argparse.ArgumentParser(
        description="Train the Raman CNN and write one run directory for prediction to load."
    )
    parser.add_argument(
        "--config",
        default=chosen,
        help="settings file to read the defaults from; configs/train.yaml when not given.",
    )
    parser.add_argument(
        "--name",
        default=base.name,
        help="name for the run directory; used when predicting. Defaults to a timestamp.",
    )
    parser.add_argument(
        "--dataset",
        default=base.dataset,
        help="root directory the archive was unpacked into.",
    )
    parser.add_argument(
        "--folders",
        nargs="+",
        default=list(base.folders),
        help="folders under the dataset root to read, each a quality tier.",
    )
    parser.add_argument(
        "--input-size",
        type=int,
        default=base.input_size,
        help="number of points on the standardised wavenumber axis.",
    )
    parser.add_argument("--x-min", type=float, default=base.x_min, help="low end of the axis, in cm-1.")
    parser.add_argument("--x-max", type=float, default=base.x_max, help="high end of the axis, in cm-1.")
    parser.add_argument(
        "--folds",
        type=int,
        default=base.folds,
        help="folds to cross-validate over; the run takes about that many times as long.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=base.epochs,
        help="most epochs the fit may run; the validation loss ends it sooner.",
    )
    parser.add_argument(
        "--validation-fraction",
        type=float,
        default=base.validation_fraction,
        help="share of the training half the fit watches, drawn class by class.",
    )
    parser.add_argument(
        "--lr-drop-factor",
        type=float,
        default=base.lr_drop_factor,
        help="factor the learning rate is multiplied by when the watched loss plateaus.",
    )
    parser.add_argument(
        "--lr-patience",
        type=int,
        default=base.lr_patience,
        help="epochs with no improvement in the watched loss before the rate drops.",
    )
    parser.add_argument(
        "--early-stop-patience",
        type=int,
        default=base.early_stop_patience,
        help="epochs with no improvement in the watched loss before the fit stops.",
    )
    parser.add_argument(
        "--min-delta",
        type=float,
        default=base.min_delta,
        help="fall in the watched loss that counts as an improvement; 0 requires any fall.",
    )
    parser.add_argument("--n-shift", type=int, default=base.n_shift, help="shift augmentations per spectrum.")
    parser.add_argument("--n-noise", type=int, default=base.n_noise, help="proportional-noise augmentations per spectrum.")
    parser.add_argument("--n-amplitude", type=int, default=base.n_amplitude, help="background augmentations per spectrum.")
    parser.add_argument("--n-gaussian", type=int, default=base.n_gaussian, help="additive-noise augmentations per spectrum.")
    parser.add_argument("--n-resample", type=int, default=base.n_resample, help="resamplings per spectrum.")
    parser.add_argument(
        "--shift-samples",
        type=int,
        default=base.shift_samples,
        help="largest shift augmentation, in grid points.",
    )
    parser.add_argument(
        "--noise-fraction",
        type=float,
        default=base.noise_fraction,
        help="proportional-noise size, as a fraction of the intensity.",
    )
    parser.add_argument(
        "--amplitude-scale",
        type=float,
        default=base.amplitude_scale,
        help="background size, as a fraction of the spectrum's mean.",
    )
    parser.add_argument(
        "--gaussian-sigma",
        type=float,
        default=base.gaussian_sigma,
        help="additive-noise standard deviation.",
    )
    parser.add_argument(
        "--min-resample-points",
        type=int,
        default=base.min_resample_points,
        help="fewest points a resampled spectrum is drawn through.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=base.seed,
        help="seed for the folds, the augmentations and the initial weights.",
    )
    parser.add_argument(
        "--model",
        choices=sorted(MODELS),
        default=base.model,
        help="architecture to build: 'liu' for the network drawn in the paper.",
    )
    parser.add_argument(
        "--negative-slope",
        type=float,
        default=base.architecture.negative_slope,
        help="gradient on the negative half of the LeakyReLU in the paper's model; the "
             "paper writes it as alpha and gives it no value.",
    )
    parser.add_argument(
        "--track",
        action=argparse.BooleanOptionalAction,
        default=base.track,
        help="mirror the run into MLflow when the tracking extra is installed.",
    )
    return parser.parse_args(argv)


def main(argv=None):
    """Trains one run from the command line arguments.

    The file ``--config`` names is the base, and the flags are overrides on it, so a
    setting the command line does not offer is still read from the file rather than from a
    value in this module.

    This is an entry point, so it is where the package's logging is turned on: the
    modules that report progress only log, and nothing configures a handler for them.
    """
    logs.configure()
    args = parse_args(argv)
    base = load_train(args.config)
    return train(replace(
        base,
        dataset=args.dataset,
        folders=tuple(args.folders),
        input_size=args.input_size,
        x_min=args.x_min,
        x_max=args.x_max,
        folds=args.folds,
        epochs=args.epochs,
        validation_fraction=args.validation_fraction,
        lr_drop_factor=args.lr_drop_factor,
        lr_patience=args.lr_patience,
        early_stop_patience=args.early_stop_patience,
        min_delta=args.min_delta,
        n_shift=args.n_shift,
        n_noise=args.n_noise,
        n_amplitude=args.n_amplitude,
        n_gaussian=args.n_gaussian,
        n_resample=args.n_resample,
        shift_samples=args.shift_samples,
        noise_fraction=args.noise_fraction,
        amplitude_scale=args.amplitude_scale,
        gaussian_sigma=args.gaussian_sigma,
        min_resample_points=args.min_resample_points,
        seed=args.seed,
        model=args.model,
        architecture=replace(base.architecture, negative_slope=args.negative_slope),
        name=args.name,
        track=args.track,
    ))


if __name__ == "__main__":
    main()
