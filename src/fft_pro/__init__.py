"""FFT-Pro: Interpretable eukaryotic promoter identification via FFT cross-correlation."""

from .engine import FFTProModel, available_models, load_model, verify_fft_crosscorr
from .scanner import check_gtf, scan_contig

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "FFTProModel",
    "available_models",
    "load_model",
    "verify_fft_crosscorr",
    "scan_contig",
    "check_gtf",
]
