# Reproducing the evaluation

We ran the three mean-pooling checkpoints on 574 test events. The maximum
absolute difference from the archived ensemble probabilities was below 10⁻⁷.
The fixed policy reproduced 401 automatic labels with six errors. Ranking by
confidence selected the same 401 events as the archived ranking, with 13 errors.

## Validation thresholds

| Thresholds applied to recomputed validation scores | Accepted out of 1,171 | Errors |
|---|---:|---:|
| Original thresholds in the model configuration | 505 | 15 |
| Thresholds selected again on the validation set | 508 | 15 |

Three validation scores fell less than 7 × 10⁻⁹ below their original thresholds.
Both sets of thresholds produced identical test decisions. Inference uses the
original thresholds without a tolerance.

## Scope

The training check used synthetic data for one epoch. We did not repeat the
35-epoch training runs. Comparator results were calculated from archived
predictions. The original event-level inputs and predictions are not distributed.
