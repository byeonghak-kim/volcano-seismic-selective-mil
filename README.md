# Selective Classification of Volcano-Seismic Events from Paired Waveform Records

**IEEE Access manuscript v6.4 · research software · MIT**

Each catalogue event has two consecutive 60-second, three-component records.
A shared 1D CNN encodes each record. Their elementwise mean represents the event.
Three independently trained models estimate probabilities for A-type earthquakes,
B-type events and tremor (A, B, T). Low-confidence cases go to expert review.

![Shared encoder, mean pooling and selective decisions](figures/Fig2.png)

## Chronological evaluation

January–September 2023 supplied 4,635 training and 1,171 validation events.
October–December supplied 574 test events from Asosan and Sakurajima.
Events sharing a station-minute record stayed together. Two sets of overlapping
events with conflicting labels were excluded. The first validation fold used a
five-way stratified group split (seed 42). Reuse the original assignment for
exact comparisons: library versions can change the shuffled split.

![Automatic decisions and referrals](figures/Fig3.png)

| Test rule | Labels issued | Errors | Accuracy | Macro-F1 |
|---|---:|---:|---:|---:|
| Validation-selected class thresholds | 401 | 6 | 98.5% | 97.0% |
| Highest confidence, irrespective of class | 401 | 13 | 96.8% | 95.0% |
| Label every event | 574 | 53 | 90.8% | 87.6% |

The fixed thresholds covered 69.9% of the test set. Of 173 referrals, 47 would
have been misclassified. The two 401-event sets overlap in 377 events.
Only the ranking comparison imposes a fixed count. At that count, weighted
attention made 17 errors and the imbalance-adjusted 120-second CNN made 28.
The paired interval for the accuracy difference against attention spans both
directions; these data do not establish superiority over attention.

[Aggregate results for eight models](results/evaluation.json) ·
[Archive boundaries](figures/Fig1.png) · [Risk–coverage](figures/Fig4.png) ·
[Evaluation design](figures/Fig5.png)

Routing rows are catalogue A/B/T, columns predicted A/B/T/review. AURC averages
prefix error rates over all test counts. Random controls report expected errors
when matching the total, predicted-class counts or catalogue-class counts.
Reference labels are used only for evaluation of the last control.

## Run locally

Use Python 3.12 in an isolated environment. Install a PyTorch build appropriate
for your hardware. The checked setup used PyTorch 2.10.0+cu128, NumPy 2.5.1
and SciPy 1.18.0. Run from this directory:

```sh
python -m pip install -r requirements.txt
python smoke.py
python paired.py local_data/events.npy
python evaluate.py local_data/events.npy local_data/labels.npy
```

The smoke test needs no private data. For the other commands, supply float32
[N,2,3,6000] arrays, with E, N, vertical channels and one integer label per
event (0/1/2). Use preprocess.preprocess_record on each native record before
stacking: demean, fourth-order 0.5–30 Hz forward/reverse Butterworth filter,
resample to 100 Hz and trim or right-pad. No instrument response removal.
Do not normalize twice. The model uses training component statistics.

Each 256-dimensional mean embedding passes through 512 and 256 ReLU units
(dropout 0.25) and a three-way classifier. Two zero columns preserve the
original linear layer shape. Only active model tensors are exported, in
numeric NPZ files. Add training log priors before temperature scaling,
then average probabilities across seeds 17, 42 and 73. Accept when the
maximum probability meets the predicted class threshold in
[config.json](models/config.json), in A/B/T order.

## Train with authorized data

Prepare local_data/train.npz with train_x, val_x as above and train_y,
val_y as int64 vectors. Avoid shared records between splits. Use a new output
directory. Test data are not used to select checkpoints or thresholds.

```sh
python train.py local_data/train.npz local_data/refit
python paired.py local_data/events.npy --models local_data/refit
```

Training uses uniform sampling with replacement, 35 epochs, batches of 16,
AdamW (0.0006, weight decay 0.01), cosine scheduling, gradient clipping at 1,
CUDA mixed precision when available and focal loss (gamma 2, smoothing 0.02).
Keep the highest validation macro-F1 for each seed. Fit temperatures on
validation negative log likelihood. See [policy.py](policy.py) for the
validation search over predicted-class acceptance rates and coverage targets.
If no candidate reaches 96% accuracy and 95% macro-F1, training exports no policy.

## Reproducibility and data access

The released weights were replayed on all 574 test events. The largest absolute
probability difference from the stored ensemble was below 0.0000001. Both
the fixed-policy counts and the confidence-ranked selection were reproduced.
Refitting thresholds on the 1,171 validation predictions reproduced 508
acceptances (15 errors). Reapplying the original full-precision thresholds
to recomputed validation scores accepted 505: three boundary scores fell
less than 0.000000007 below their cutoffs. Neither threshold set changed
any test decision. The published cutoffs are retained without a tolerance.

This is a compact training implementation. The release check exercised a
synthetic training step, not a new 35-epoch training run. Comparator metrics
were recalculated from archived predictions. Only the primary ensemble is
packaged for v6.4. The [earlier release](legacy/) has a different model and
policy; its weights, instructions and results are historical.

Access waveforms through [NIED Hi-net](https://www.hinet.bosai.go.jp/).
The MIT license covers the released code and weights. Waveforms, catalogue
rows, split assignments and per-event predictions are not redistributed.
The public smoke test verifies execution, not independent recovery of the cohort.
These retrospective results do not establish performance in live operations.

## Authors

Korea Meteorological Administration · Earthquake and Volcano Research Division
(Kim, Min, Hwang) and Earthquake and Volcano Technology Team (Jo).

- Byeonghak Kim · bhkim715@korea.kr
- Kyungmin Min (corresponding author) · mkmzx@korea.kr
- Eunyoung Jo · jey0817@korea.kr
- Eui-Hong Hwang · hkawon1@korea.kr
