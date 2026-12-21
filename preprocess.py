from dataclasses import dataclass
import numpy as np
from scipy.signal import iirfilter, resample, sosfilt, zpk2sos


@dataclass(frozen=True)
class PreprocessingConfig:
    target_sampling_rate_hz: float = 100.0
    low_cut_hz: float = 0.5
    high_cut_hz: float = 30.0
    butterworth_order: int = 4
    samples_per_record: int = 6000

def preprocess_component(
    samples: np.ndarray,
    sampling_rate_hz: float,
    config: PreprocessingConfig = PreprocessingConfig(),
) -> np.ndarray:
    """Demean, forward/reverse SOS filter, resample, and crop/right-pad one channel.

    Values are SAC samples in stored/native units. Instrument-response correction
    and cross-sensor unit conversion are intentionally outside this recipe.
    """
    x = np.asarray(samples)
    if x.ndim != 1 or x.size == 0 or np.iscomplexobj(x):
        raise ValueError("samples must be a non-empty real one-dimensional array")
    if not np.issubdtype(x.dtype, np.number) or not np.all(np.isfinite(x)):
        raise ValueError("samples must contain finite numeric values")
    fs = float(sampling_rate_hz)
    if not np.isfinite(fs) or fs <= 2.0 * config.high_cut_hz:
        raise ValueError("sampling_rate_hz must be finite and exceed 60 Hz")
    x = np.asarray(x, dtype=np.float64)
    x = x - np.mean(x)
    nyquist = 0.5 * fs
    z, p, k = iirfilter(
        config.butterworth_order,
        [config.low_cut_hz / nyquist, config.high_cut_hz / nyquist],
        btype="band",
        ftype="butter",
        output="zpk",
    )
    sos = zpk2sos(z, p, k)
    x = sosfilt(sos, x)
    x = sosfilt(sos, x[::-1])[::-1]
    if not np.isclose(fs, config.target_sampling_rate_hz):
        target_length = int(round(len(x) * config.target_sampling_rate_hz / fs))
        x = resample(x, target_length)
    x = np.asarray(x, dtype=np.float32)
    length = config.samples_per_record
    if len(x) >= length:
        return x[:length]
    return np.pad(x, (0, length - len(x))).astype(np.float32, copy=False)


def preprocess_record(
    components: np.ndarray,
    sampling_rate_hz: float,
    config: PreprocessingConfig = PreprocessingConfig(),
) -> np.ndarray:
    """Preprocess one E/N/U-or-Z record represented as `(3, samples)`."""
    record = np.asarray(components)
    if record.ndim != 2 or record.shape[0] != 3:
        raise ValueError(f"Expected component order E,N,U/Z with shape (3,L), got {record.shape}")
    return np.stack(
        [preprocess_component(record[index], sampling_rate_hz, config) for index in range(3)]
    ).astype(np.float32)
