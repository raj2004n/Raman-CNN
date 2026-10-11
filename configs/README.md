# Settings

One file per job. The schema that reads them is `src/config.py`: a frozen dataclass per
section, with a name, a type and a docstring for every setting. The values live here, so
changing what a run uses is changing a value rather than editing code, and a second
dataset or a second network is a second file.

| File | Job |
| :--- | :--- |
| `project.yaml` | The one seed a training run and a decomposition share |
| `train.yaml` | One training run: the data, the axis, the fit and its stopping rule, the augmentation, the network |
| `unmix.yaml` | One NMF decomposition of a preprocessed cube, and the bounds its phase-count estimate is judged by |

Three rules hold for all of them.

**Every setting has to be named.** A field the schema declares and the file leaves out is
an error rather than a silent default, and a name the schema does not have is refused too,
so a typo is reported rather than ignored. The seed is the one exception, below.

**A sequence is read as a tuple.** YAML has a single sequence type, so a setting the schema
declares as a tuple arrives as a YAML sequence and is converted on the way in.

**The seed is written once, in `project.yaml`.** A job file that declares a seed field and
leaves it out takes the project seed; naming the field in the job file overrides it. The two
jobs share the one number so the scores they report cannot drift apart, and a number is only
defensible if the run behind it can be repeated.

---

## project.yaml

| Setting | Shipped | Meaning |
| :--- | :--- | :--- |
| `seed` | `20260924` | The seed both jobs start from. A training run draws from it to deal the folds, to pick the slice of its training half that it watches, to augment the rest and to set the network's initial weights; an unmixing takes it as the decomposition's `random_state`. |

With the decomposition's shipped `nndsvda` initialisation the seed does not change the
result, since that initialisation is computed from the data rather than drawn. It is written
down anyway, so that both jobs quote the same number.

---

## train.yaml

### The data

| Setting | Shipped | Meaning |
| :--- | :--- | :--- |
| `dataset` | `~/Desktop/raman_data` | The root the archive was unpacked into. |
| `folders` | `excellent_unoriented`, `fair_unoriented` | The identification-quality tiers read from it. Naming them here lets a run train on the tiers whose identification is trusted without editing the loader. |
| `file_pattern` | `*Raman_Data_RAW*.txt` | Which export of each measurement to read. Every measurement is written twice, as a RAW export and a Processed one, and reading the RAW pair of a folder keeps each measurement in the set once. |
| `unconfirmed_status` | `The identification of this mineral is not yet confirmed` | The `STATUS` value an identification is dropped at. An identification the archive has not confirmed is not a label worth learning. |
| `max_wavenumber` | `1600.0` | The highest wavenumber a kept spectrum may end on. The few spectra that run far past the highest band of the set would otherwise stretch the shared axis for every spectrum. |
| `min_class_samples` | `8` | The fewest spectra a mineral may be identified as and still carry a class. Below it the model would hold a class it cannot learn, and the score would swing on those few spectra. |

Both screens are applied to the headers before the shared axis is built, so the set the grid
is made for is the set that trains.

### The shared axis

| Setting | Shipped | Meaning |
| :--- | :--- | :--- |
| `input_size` | `1392` | How many points the model reads. |
| `x_min` | `200.0` | The lowest wavenumber on the axis. |
| `x_max` | `1591.0` | The highest. |

Every spectrum is resampled onto this axis before the model reads it, and a run records the
three, because a prediction has to rebuild the same axis. One point per cm-1 from 200 to
1600 is 1401 points, and the shipped axis takes 1392 of them, running 200 to 1591: 1392 is a
multiple of 16, so the network's three pools halve the axis evenly. Change any of the three
and the model has to be rebuilt.

### Cross-validation

`folds: 5`

The spectra are dealt into that many folds. Each fold holds out a share of every class and
is fitted on the rest, and the score the run reports is the mean over the folds with the
spread beside it. Every spectrum is held out in exactly one fold, so the mean is a score
over the whole screened set rather than over the one draw that holding out a single spectrum
per class gives. Five is the paper's number. The cost is that a run takes about that many
times as long.

### The fit and its stopping rule

| Setting | Shipped | Meaning |
| :--- | :--- | :--- |
| `epochs` | `50` | The cap on the epochs each fold is fitted for, not the schedule. |
| `batch_size` | `32` | How many spectra one gradient step reads. It is a setting rather than whatever the framework does by default because the batches are part of what a run repeats from its seed. |
| `validation_fraction` | `0.2` | The share of the training half that the fit watches, drawn class by class so both sides of the split carry every class. |
| `lr_drop_factor` | `0.7` | What the learning rate is multiplied by when the watched loss stops improving. |
| `lr_patience` | `3` | How many epochs without an improvement pass before the rate is dropped. |
| `early_stop_patience` | `5` | How many epochs without an improvement the fit is allowed before it ends itself. |
| `min_delta` | `0.0` | How far the loss has to fall to count as an improvement; at zero, any fall counts. The paper leaves the figure unstated. |

The fit ends itself on the loss over that slice of its own training half, which is the
paper's protocol, so `epochs` is a cap rather than the schedule and the held-out spectra
score the finished model without ever deciding how long it trains. The weights the run
keeps are those of the best epoch, restored whether the fit stopped early or ran its cap
out, so the model saved is the one the score was measured at either way. The paper's five
folds each hold out a fifth, which is where the shipped fifth comes from, though the paper
states no share for this purpose; its `0.7`, three and five are the other three shipped
values.

### Augmentation

The training half is augmented with five transforms. The five `n_` settings are how many
copies of each transform an individual measured spectrum contributes.

| Setting | Shipped | Meaning |
| :--- | :--- | :--- |
| `n_shift` | `1` | Copies moved along the axis. |
| `n_noise` | `1` | Copies carrying proportional noise. |
| `n_amplitude` | `1` | Copies carrying an added background. |
| `n_gaussian` | `1` | Copies carrying additive Gaussian noise. |
| `n_resample` | `2` | Copies redrawn through a random selection of the spectrum's own points and interpolated back onto the axis. |

The size of each transform is set by one of the five settings below.

| Setting | Shipped | Meaning |
| :--- | :--- | :--- |
| `shift_samples` | `25` | How far a shift may move, in grid points. Each copy draws its own move from that radius either way, redrawing a zero, which would only duplicate the spectrum the copy came from. |
| `noise_fraction` | `0.02` | The size of the proportional noise as a fraction of the intensity at each wavenumber. |
| `amplitude_scale` | `0.05` | The size of the added background as a fraction of the spectrum's own mean. |
| `gaussian_sigma` | `0.02` | The standard deviation of the additive noise, in absolute terms on a spectrum that peaks at one. |
| `min_resample_points` | `64` | The fewest of the spectrum's own points a resampled copy is drawn through. A copy keeps between this and all of them, and a spectrum shorter than the setting is drawn through what it has rather than refused. |

Copies are never composed: every transform is applied to the measured spectrum, not to
another transform's output. The paper names the five transforms, gives no count or size for
any of them, and says only that the resampling is used more often than the rest, which is
why its count is the higher one, so every number in this section is this project's.

### The shift sweep

`sweep_shifts: [-30, -15, 0, 15, 30]`

How far the held-out spectra are moved along the axis before they are scored again, in grid
points. It is the paper's robustness measurement: the paper re-scores its test set at shifts
of 15 and 30 wavenumbers either way and reports the accuracy it falls to. One point is one
wavenumber on the shipped axis, so the shipped values are those numbers. The paper says
neither how the move is applied nor whether the model is retrained for each shift, so a
spectrum is moved zero-padded exactly as the shift augmentation moves a training copy, and
the model the fold already fitted is re-scored rather than a new one trained per shift. Each
shift is summarised over the folds the way the run's own score is, so its row reads against
that score. Zero is in the list, so the row it gives is the one the run reports anyway.

### The run

| Setting | Shipped | Meaning |
| :--- | :--- | :--- |
| `model` | `liu` | The architecture to build, named by its key in `MODELS` in `src/cnn/model.py`. `liu` is the network drawn in the paper. The name stays a setting rather than becoming a constant because every recorded run names the architecture it was built from, and those records have to resolve. |
| `name` | `null` | The name the run is recorded under and the directory it is written to. Empty means a name is generated from the time the run started, so runs sort by when they were made. |
| `track` | `true` | Whether the run is also mirrored into MLflow. The run directory is written either way, so this only chooses whether a searchable copy of the same facts is kept; it does nothing when the tracking extra is not installed. |

### The network

The `architecture` block is the shape and the optimiser of the convolutional model.

| Setting | Shipped | Meaning |
| :--- | :--- | :--- |
| `conv_filters` | `[16, 32, 64]` | Filters per convolutional block. |
| `conv_kernel_sizes` | `[21, 11, 5]` | Kernel width per block. |
| `strides` | `[1, 1, 1]` | The step the kernel takes along the axis, per block. |
| `paddings` | `[valid, valid, valid]` | What the convolution is given for the ends, per block: `valid` for none, `same` to hold the length, or a number of points. |
| `bias` | `true` | Whether a bias term is carried, on every convolutional and dense layer. |
| `pool_size` | `2` | The window the max pool takes, in each of the three pools. |
| `dense_units` | `2048` | Units in the dense layer before the output. |
| `dropout` | `0.5` | The share of the dense layer's units dropped during the fit. |
| `negative_slope` | `0.01` | The gradient on the negative half of the LeakyReLU. The paper writes it as alpha and gives it no value, so the shipped value is the 0.01 of Maas et al., the reference the paper cites for the function. |
| `initializer_variance` | `0.05` | A variance; the initialiser is built with its square root as the standard deviation. |
| `learning_rate` | `0.001` | The Adam learning rate. |
| `beta_1` | `0.9` | Adam's first moment decay. |
| `beta_2` | `0.999` | Adam's second moment decay. |
| `epsilon` | `1.0e-08` | The constant Adam adds to the denominator. |

`conv_filters`, `conv_kernel_sizes`, `strides` and `paddings` carry one entry per
convolutional block, so the four are the same length and a file that disagrees is refused
rather than built short. The other ten apply to the whole model. Changing a value here
changes the model, which is the point of the block; any change to the four per-block lists
or `dense_units` changes the parameter count and so the network a run produces. The shipped
`strides`, `bias` and `paddings` are the framework's defaults.

---

## unmix.yaml

### nmf

What a decomposition of a preprocessed cube runs with. The block is handed to `ramanspy`'s
`NMF` as keyword arguments, with the component count supplied by the caller instead: it is
decided per call, either by the caller or by the phase estimator when the caller does not
know it.

| Setting | Shipped | Meaning |
| :--- | :--- | :--- |
| `init` | `nndsvda` | How the two factors start. `nndsvda` is computed from the data rather than drawn. |
| `solver` | `cd` | Coordinate descent. |
| `beta_loss` | `frobenius` | Which divergence the fit minimises; `frobenius` is the squared error. |
| `tol` | `1.0e-4` | The improvement between sweeps below which the fit stops. |
| `max_iter` | `10000` | The cap on sweeps. |
| `alpha_W` | `0.0` | The regularisation on the endmember matrix. |
| `alpha_H` | `same` | The regularisation on the abundance matrix. `same` takes the value of `alpha_W`. |
| `l1_ratio` | `0.0` | The mix between L1 and L2 in that regularisation; zero is L2 throughout. |
| `verbose` | `0` | How much the fit prints. |
| `shuffle` | `false` | Whether the order of the data is shuffled before the fit. |

The decomposition's seed is not here. It comes from `project.yaml` beside this file, so an
unmixing and a training run share the one number; a job file may name `random_state` to
override it. With `nndsvda` it does not change the result, since that initialisation is
computed from the data rather than drawn.

### estimator

The bounds that decide whether a phase-count estimate is usable. They were literals inside
the combination rule, which meant the rule could not be read in one place and a caller could
not loosen or tighten it. Each bound is exclusive at its own limit, so the value named here
is still kept.

| Setting | Shipped | Meaning |
| :--- | :--- | :--- |
| `reject_above` | `10` | An estimate larger than this is rejected. On a real cube the PCA methods can return a count in the tens, which no sample of this kind has, so anything past this is treated as a failure of the method rather than as an answer. |
| `min_votes` | `2` | How many estimates have to survive before a count is named at all. Below this the result is undetermined, because the largest of one or two numbers is not something to decompose a cube on. |
| `hfc_tolerance` | `2` | How close the NW-HFC estimate has to be to the largest PCA estimate to count as agreeing with it. |
