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
from dataclasses import replace

import numpy as np
from keras.utils import plot_model, set_random_seed, to_categorical
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_class_weight

from src import logs
from src.config import TrainConfig, load_train
from src.cnn import runs, tracking
from src.cnn.cnn_preprocessing import (
    build_augmented_dataset,
    leave_one_out_split,
    standardise_data,
    validation_split,
)
from src.cnn.evaluate import EpochTimer, class_scores, held_out_callbacks, show_results
from src.cnn.model import MODELS
from src.data.rruff import load_archive, mineral, prune_small_classes, select_for_training, substance

logger = logging.getLogger(__name__)


def train(cfg: TrainConfig) -> runs.RunManifest:
    """Runs one training job and returns the manifest written for it.

    The two folders the config names are read and screened to the spectra a run trains
    on. One spectrum is then held out per class by ``leave_one_out_split`` to score the
    finished model, and a slice of what remains is set aside by ``validation_split`` for the
    fit to watch. The rest are standardised onto ``cfg.input_size`` points between
    ``cfg.x_min`` and ``cfg.x_max``, and the half that fits are augmented before fitting. The
    fit runs for ``cfg.epochs`` at most, ending earlier when the loss on the watched slice
    stops improving, and the test spectra are read only after it to score the finished model.
    The slice comes out of the training half and the test spectra never enter the fit, so the
    reported score does not decide how long the model trains. The run directory records the
    input size and the wavenumber range, because a prediction has to reproduce both, and it
    records the seed, the dataset digests, the versions the run used and the architecture of
    the network it built, so the accuracy it reports can be traced back to a run that can be
    repeated and which network produced it does not have to be inferred from the run's name.
    When ``cfg.track`` is set and MLflow is installed the same facts are mirrored to a tracked
    run, whose id goes into the manifest; otherwise the run directory is written alone and
    nothing is tracked. The tracked copy also holds facts the directory does not, because
    they are wanted for reading a result rather than for loading a model: how the split
    balanced the classes, the class by class held-out scores and the confusion matrix, which
    spectra were held out, and how long the fit took.

    The network built is the one ``cfg.model`` names, from the settings in
    ``cfg.architecture``, so the same flow trains either architecture in ``src/cnn.model``
    and a run which varies one of those settings is repeatable from its own record; a name
    no builder has is refused before anything is read.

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

    # The model plot is written into the run directory before the manifest is, so the
    # directory has to exist from the start. A run under a name that has not been used
    # before is the ordinary case, and creating the directory only when the manifest is
    # saved left that case failing on the plot with no such file or directory.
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
        # The one source of randomness for the data side: this generator decides which
        # spectrum each class holds out and how the rest are augmented. It is a local
        # generator rather than a seed set on the global one, so the run is repeatable from
        # its config no matter what else in the process draws random numbers.
        rng = np.random.default_rng(cfg.seed)

        spectra_list, headers = load_archive(cfg.dataset, cfg.folders, cfg.file_pattern)
        spectra_list, headers = select_for_training(
            spectra_list, headers, cfg.unconfirmed_status, cfg.max_wavenumber
        )
        spectra_list, headers = prune_small_classes(spectra_list, headers, cfg.min_class_samples)

        y_data = [mineral(header) for header in headers]
        substances = [substance(header) for header in headers]

        train_index, test_index = leave_one_out_split(y_data, rng)

        # one hot encoding
        le = LabelEncoder()
        le.fit(y_data)

        classes = le.classes_
        num_classes = len(classes)

        y_data = np.array(y_data)

        y_train_labels = y_data[train_index]
        y_test_labels = y_data[test_index]

        # The fit watches a slice of its own training half, taken before the augmentation:
        # a copy of a spectrum is not an independent measurement of it, so holding copies of
        # one spectrum out while fitting on the others would leave the fit watching what it is
        # training on. The spectra the run is scored on are drawn here too and read only after
        # the fit, so the reported score still plays no part in how long it trains.
        fit_index, validation_index = validation_split(
            y_train_labels, rng, cfg.validation_fraction
        )

        # The watched slice's labels as integers. A slice of nothing comes back with a count
        # of zero and the label encoder has nothing to name, so the counts are zeroed here
        # rather than handed an empty array it would return untyped.
        validation_integers = (
            le.transform(y_train_labels[validation_index]) if len(validation_index)
            else np.zeros(0, dtype=int)
        )

        # With no spectrum to watch there is no validation loss either, so the fit is handed
        # neither the data nor the monitors that read it and runs its epoch cap in full. That
        # is the one case where ``cfg.epochs`` is the schedule rather than a cap.
        watched = len(validation_index) > 0

        y_test = to_categorical(le.transform(y_test_labels), num_classes)
        y_fit_labels = y_train_labels[fit_index]

        spectra_train = [spectra_list[i] for i in train_index]
        spectra_test = [spectra_list[i] for i in test_index]

        # standardise the training and testing data
        x_train = standardise_data(spectra_train, cfg.input_size, cfg.x_min, cfg.x_max)
        x_test = standardise_data(spectra_test, cfg.input_size, cfg.x_min, cfg.x_max)

        # The slice is cut out of the standardised training half rather than standardised on
        # its own, so it carries the same axis and the same scale as what the fit trains on.
        x_fit = x_train[fit_index]
        x_validation = x_train[validation_index]

        x_all, y_all_labels = build_augmented_dataset(
            x_fit,
            y_fit_labels,
            np.array(substances)[train_index][fit_index],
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

        # The network's initial weights are drawn when the layers are built, and Keras takes
        # those draws from its own global state, so this is the one setting a run cannot pass
        # down as an argument. Seeding it here, immediately before the model is built, is what
        # makes two runs of the same config produce the same weights.
        set_random_seed(cfg.seed)
        model = MODELS[cfg.model](num_classes, cfg.input_size, arch)
        model.summary()
        plot_model(model, to_file=run_dir / runs.MODEL_PLOT_NAME, show_shapes=True)

        # create a class array of ints, since classes are labelled as string
        classes_array = np.arange(num_classes)
        y_all_integers = le.transform(y_all_labels)
        class_weights = compute_class_weight(class_weight='balanced', classes=classes_array, y=y_all_integers)
        class_weight_dict = dict(enumerate(class_weights))

        y_all = to_categorical(y_all_integers, num_classes)

        # How the split balanced the classes, and how much data each class brought to the
        # fit. The weights are computed here rather than read from the config, so two runs
        # over different tiers can share every setting and still train differently; the
        # counts and the weights travel with the run so that difference is readable. The
        # weights are read off the augmented fit set, so the slice the fit watches carries no
        # weight of its own: it is never trained on.
        train_counts = np.bincount(le.transform(y_train_labels), minlength=num_classes)
        fit_counts = np.bincount(le.transform(y_fit_labels), minlength=num_classes)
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
            for index, label in enumerate(classes)
        }
        counts = {
            "n_train": len(train_index),
            "n_fit": len(fit_index),
            "n_validation": len(validation_index),
            "n_test": len(test_index),
            "n_augmented": int(len(x_all)),
        }

        # The fit is stopped by the loss on the slice it watches, and it keeps the weights of
        # the best epoch on that slice, so how long it ran is a fact of this run and not of
        # its config: ``cfg.epochs`` is only the cap.
        timer = EpochTimer()
        callbacks = [timer]
        fit_kwargs = {}
        if watched:
            callbacks.extend(held_out_callbacks(cfg))
            fit_kwargs["validation_data"] = (
                x_validation, to_categorical(validation_integers, num_classes),
            )
        else:
            logger.info("No class can spare a spectrum, so the fit is given nothing to watch")

        started = time.monotonic()
        history = model.fit(
            x_all, y_all,
            epochs=cfg.epochs,
            class_weight=class_weight_dict,
            callbacks=callbacks,
            **fit_kwargs,
            )
        train_seconds = time.monotonic() - started

        # What the fitted model scores on the spectra that were held out. This is the
        # number a report quotes, so it is measured here and written into the run's own
        # record, where it stays attached to the seed and the data that produced it. How many
        # epochs the fit took, and which of them it kept, are read off the history and sit
        # beside the score, since neither can be recovered from the config afterwards.
        epochs_run = len(history.history["loss"])
        best_epoch = int(np.argmin(history.history["val_loss"])) if watched else None
        logger.info("Fit ran %s epochs, best validation loss at %s", epochs_run, best_epoch)

        test_loss, test_accuracy = model.evaluate(x_test, y_test, verbose=0)
        metrics = {
            "test_loss": float(test_loss),
            "test_accuracy": float(test_accuracy),
            "epochs_run": epochs_run,
            "best_epoch": best_epoch,
        }
        logger.info("Held-out accuracy: %.4f over %s spectra", test_accuracy, len(y_test))

        # The accuracy above is one number averaged over every class, so the class by class
        # breakdown and the misplacements are read here as well. Which spectra were held out
        # is named too, by the fields that identify a measurement, since the digests pin the
        # dataset but not the half of it the score was taken over.
        predicted_labels = le.inverse_transform(np.argmax(model.predict(x_test, verbose=0), axis=1))
        scores = class_scores(y_test_labels, predicted_labels, classes)
        held_out = [
            {
                "substance": substance(headers[index]),
                "rruff_id": headers[index].get("RRUFFID", "not recorded"),
            }
            for index in test_index
        ]

        # one directory per run, so the settings, the seed and the dataset travel with the
        # model instead of having to be remembered when predicting or when defending a number
        manifest = runs.save_run(
            run_dir,
            config=cfg,
            model=model,
            encoder=le,
            metrics=metrics,
            mlflow_run_id=tracked.run_id,
        )
        logger.info("Wrote run '%s' to %s", manifest.name, run_dir)

        # The curves are annotated with the score measured above rather than with a second
        # evaluation, so the figure and the run's record cannot disagree about the same run.
        show_results(history, metrics, run_dir / runs.TRAINING_CURVES_NAME)

        # The tracked copy is filled in last, once the run directory holds everything: the
        # curves exist only now, and the data digests and the architecture are read out of
        # the manifest rather than measured a second time. The model diagram stays in the run
        # directory: it is the largest of the files a run writes, and the layer list it draws
        # travels in the architecture instead. The remaining calls carry facts the directory
        # does not: how the split balanced the classes, what the model scored class by class,
        # which spectra were held out, and how long the fit took.
        tracked.log_history(history)
        tracked.log_metrics(metrics)
        tracked.log_manifest(manifest)
        tracked.log_data(counts, class_balance)
        tracked.log_class_scores(scores)
        tracked.log_held_out(held_out)
        tracked.log_durations(train_seconds, timer.epoch_seconds)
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
        help="seed for the held-out split, the augmentations and the initial weights.",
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
