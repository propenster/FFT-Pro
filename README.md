# FFT-Pro

**Fast Fourier Transform for Biophysical Signal Profiles — Interpretable Eukaryotic Promoter Calling & De Novo TSS Scanning**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-blue.svg)](https://www.python.org/downloads/)
[![PyPI](https://img.shields.io/badge/PyPI-fft--pro-orange.svg)](#installation)
[![PyPI](https://img.shields.io/pypi/v/fft-pro.svg)](https://pypi.org/project/fft-pro/)
[![Downloads](https://static.pepy.tech/badge/fft-pro)](https://pepy.tech/projects/fft-pro)
[![DOI](https://zenodo.org/badge/github/1488515545.svg)](https://doi.org/10.5281/zenodo.24976318)

---

## Abstract

**FFT-Pro** is a lightweight, CPU-native, fully interpretable command-line tool and Python library for eukaryotic RNA polymerase II promoter identification and transcription start site (TSS) scanning. Inspired by MAFFT's use of the Fast Fourier Transform (FFT) Cross-Correlation Theorem for physicochemical sequence alignment, FFT-Pro encodes 300 bp DNA windows (`−249` to `+50` bp relative to the TSS) into **10 standardized sequence and DNA biophysical tracks** (centered `A/C/G/T`, SantaLucia duplex free energy $\Delta G^\circ_{37}$, Ornstein base-stacking energy, El Hassan–Calladine propeller twist, bendability, CpG density, and EIIP).

Within Fourier space, FFT-Pro unifies **frequency-domain noise whitening** (Tikhonov-regularized matched filtering), **Peak-to-Sidelobe Ratio (`PSR`)** lag sharpening, **biological zonal profiles** (Upstream / Core / Downstream), and **SVD eigen-promoter decomposition** into a compact **147-parameter linear classifier** (`numpy` + `scipy` only, zero PyTorch/GPU runtime overhead, pickle-free `.npz` models). Any candidate sequence is scored transparently as **boosting** ($\Delta E > 0$) or **depressing** ($\Delta E \le 0$) the learned promoter signal profile.

Across four EPDnew benchmarks (`Human-TATA`, `Mouse-TATA`, `Human-non-TATA`, `Mouse-non-TATA`), FFT-Pro **matches or outperforms** classical baselines (PWM, dinucleotide LR, 4-mer LR) and deep neural networks (**1D-CNN** and **DeePromoter CNN–BiLSTM**), with **179× fewer parameters** and **3–4× faster CPU training**, while generalizing robustly under strict chromosome-level holdout to **real human `hg38` coding exons, introns, and intergenic DNA** (`AUROC = 0.993` TATA; `0.929` non-TATA).

---

## Benchmarks vs. State-of-the-Art Promoter Callers

### 1. Head-to-Head Paired Cross-Validation (Identical Zero-Leakage Folds)

| Dataset | Negative Control | PWM | Dinuc-LR | 4-mer-LR | CNN-1D *(24.6k p)* | DeePromoter *(26.3k p)* | **FFT-Pro Pure** *(117 p, no PSD)* | **FFT-Pro Full** *(147 p)* |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Human-TATA** | DeePromoter | 0.467 | 0.695 | 0.839 | 0.826 | 0.860 | **0.903** | **0.914** *(AUROC 0.992)* |
| **Mouse-TATA** | DeePromoter | 0.523 | 0.658 | 0.809 | 0.821 | 0.852 | **0.881** | **0.899** *(AUROC 0.991)* |
| **Human-non-TATA** | DeePromoter | 0.533 | 0.723 | 0.820 | 0.852 | **0.900** | 0.863 | **0.895** *(AUROC **0.989**)* |
| **Mouse-non-TATA** | DeePromoter | 0.491 | 0.706 | 0.810 | 0.833 | 0.884 | 0.838 | **0.888** *(AUROC 0.987)* |
| **Human-TATA** | Dinuc-Shuffle *(exact GC/CpG)* | 0.888 | 0.000 | 0.677 | 0.682 | 0.644 | **0.931** | **0.942** *(AUROC 0.996)* |
| **Mouse-TATA** | Dinuc-Shuffle *(exact GC/CpG)* | 0.900 | 0.000 | 0.662 | 0.673 | 0.708 | **0.932** | **0.935** *(AUROC 0.996)* |
| **Human-non-TATA** | Dinuc-Shuffle *(exact GC/CpG)* | 0.587 | 0.000 | 0.623 | 0.731 | 0.753 | 0.712 | **0.755** *(AUROC 0.950)* |
| **Mouse-non-TATA** | Dinuc-Shuffle *(exact GC/CpG)* | 0.640 | 0.000 | 0.596 | 0.715 | 0.729 | **0.741** | **0.783** *(AUROC 0.959)* |

![Head-to-Head Baselines](docs/figures/head_to_head_baselines.png)

### 2. Strict Chromosome-Held-Out Real Human `hg38` Evaluation (`chr21` Train → `chr22` Test)

Evaluated on strictly unseen `chr22` promoters (`69` TATA, `677` non-TATA) against **2,744 real `chr22` non-promoters** (`344` coding exons, `1,200` introns, `1,200` intergenic windows):

| Promoter Class | Model | Coding Exons AUROC | Introns AUROC | Intergenic AUROC | **All Real `chr22` AUROC / AUPRC** | Real FPR |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Human-TATA** *(40:1 imbalance)* | `PWM-LogOdds` | 0.737 | 0.900 | 0.892 | 0.876 / 0.307 | 40.3% |
| | `Dinuc-LR` | 0.523 | 0.775 | 0.750 | 0.732 / 0.092 | 27.3% |
| | `kmer-4mer-LR` | 0.694 | 0.873 | 0.835 | 0.834 / 0.205 | 26.4% |
| | **`FFT-Pro` (Zero-Shot Syn→Real)** | **0.997** | 0.981 | 0.981 | 0.983 / 0.655 | 6.5% |
| | **`FFT-Pro` (Full, `chr21`-trained)** | **0.994** | **0.995** | **0.992** | **0.993 / 0.853** | **4.3%** |
| **Human-non-TATA** *(4:1 imbalance)* | `PWM-LogOdds` | 0.735 | 0.891 | 0.889 | 0.870 / 0.733 | 25.7% |
| | `Dinuc-LR` | 0.766 | 0.897 | 0.894 | 0.879 / 0.761 | 12.7% |
| | `kmer-4mer-LR` | 0.803 | 0.910 | 0.902 | 0.893 / 0.791 | 13.5% |
| | **`FFT-Pro` (Full, `chr21`-trained)** | **0.870** | **0.940** | **0.934** | **0.929 / 0.845** | **13.4%** |

![Real hg38 Evaluation](docs/figures/real_hg38_eval.png)

### 3. Interpretable Biophysical Profiles & `O(C·G log L)` Genomic Scaling

- **Biophysical transparency:** Learned contrast profiles directly recover the `−28` bp TATA melting spike ($\Delta G$, base-stacking), `0` bp Initiator/bendability peak, and rising CpG/stability envelope in non-TATA promoters.
- **Cross-species invariance:** Zero-shot Human↔Mouse transfer retains **MCC = 0.914–0.945** (TATA) and **0.746–0.894** (non-TATA).
- **Speed:** Overlap-Add FFT (`scipy.signal.oaconvolve`) reaches up to **5.25× speedup** over direct sliding correlation on 100 kb 10-channel contigs.

| Biophysical Signal Profiles (`−249` to `+50` bp) | Overlap-Add FFT `O(C·G log L)` Scaling |
| :---: | :---: |
| ![Positional Profiles](docs/figures/positional_profiles.png) | ![FFT Scaling](docs/figures/fft_scaling_benchmark.png) |

---

## Installation

**Runtime dependencies:** only `numpy` and `scipy` (no PyTorch, no scikit-learn, no GPU required).

```bash
# From PyPI (once published)
pip install fft-pro

# Optional plotting support (--plot)
pip install "fft-pro[plot]"

# Or install directly from GitHub
pip install git+https://github.com/propenster/FFT-Pro.git
```

---

## Quickstart CLI Usage

Try all four commands immediately on the bundled `test_data/` files:

### 1. List Bundled Pretrained Models (`.npz`, pickle-free)
```bash
fft-pro list-models
```
Includes 8 pretrained models across **Human & Mouse × TATA & non-TATA** (`dinuc_shuffle` and `deepromoter` backgrounds).

### 2. Score 300 bp Candidate Sequences (`predict`)
```bash
fft-pro predict \
  --fasta test_data/sample_promoters_300bp.fa \
  --model human_tata \
  --bg dinuc_shuffle \
  --out predictions.tsv \
  --plot xcorr.png
```
Outputs `call` (`PROMOTER` / `NON-PROMOTER`), `signal_status` (`BOOSTING` / `DEPRESSING`), `probability`, `whitened_boost_c0`, `optimal_lag_bp`, `psr`, Parseval `energy_boost_delta_E`, and per-zone boosts (`upstream`, `core`, `downstream`).

### 3. Verify 5′ Transcript TSSs from a GTF + Genome FASTA (`check-gtf`)
```bash
fft-pro check-gtf \
  --gtf test_data/sample_chr22_20kb.gtf \
  --genome test_data/sample_chr22_20kb.fa \
  --model human_tata \
  --out gtf_tss_qc.tsv
```
Extracts strand-aware `[TSS − 249, TSS + 50]` windows around every transcript's 5′ end to distinguish real Pol II promoters from 5′-truncated transcript artifacts.

### 4. De Novo Overlap-Add FFT Genomic Contig Scan (`scan`)
```bash
fft-pro scan \
  --fasta test_data/sample_chr22_20kb.fa \
  --model human_tata \
  --both-strands \
  --out tss_calls.tsv \
  --bed tss_calls.bed
```

### Python API
```python
from fft_pro import load_model, scan_contig
from fft_pro.encoding import read_fasta

model = load_model("human_tata", bg="dinuc_shuffle")
rows, skipped = model.predict_sequences(read_fasta("test_data/sample_promoters_300bp.fa"))
print(rows[0])
```

---

## Roadmap
- **PyPI release (`v0.1.0`) & Zenodo DOI** for citable archival stability.
- **Native R / Bioconductor package (`FFTPromoter`):** Will load the exact same language-agnostic `.npz`/`.json` model weights using R's native `stats::fft()` + `Biostrings` + `GenomicRanges` + `rtracklayer` (supporting `GTF`, `BED`, `TxDb`, and `BSgenome` objects directly without Python dependencies).

---

## Citation

If you use **FFT-Pro** in your research, please cite this repository (see [CITATION.cff](CITATION.cff)):

```bibtex
@software{olusegun2026fftpro,
  author  = {Olusegun, Faith Emmanuel},
  title   = {FFT-Pro: Fast Fourier Transform for Biophysical Signal Profiles Enables Interpretable Eukaryotic Promoter Identification},
  year    = {2026},
  version = {0.1.0},
  doi     = {10.5281/zenodo.24976318},
  url     = {https://doi.org/10.5281/zenodo.24976318}
}
```

## License

MIT License — see [LICENSE](LICENSE).
