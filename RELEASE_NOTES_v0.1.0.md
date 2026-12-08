# FFT-Pro v0.1.0 — Initial Release

**FFT-Pro** (*Fast Fourier Transform for Biophysical Signal Profiles*) is a lightweight, CPU-native, and fully interpretable Python CLI and library for eukaryotic RNA polymerase II promoter calling, GTF 5′-TSS verification, and de novo chromosomal TSS scanning.

## Highlights
- **Multi-Channel Fourier Matched-Filter Framework:** Encodes 300 bp DNA windows (`−249` to `+50` bp relative to the TSS) into 10 standardized nucleotide and DNA biophysical scales (centered `A/C/G/T`, SantaLucia duplex free energy ΔG°₃₇, Ornstein base-stacking, El Hassan–Calladine propeller twist, dinucleotide bendability, CpG density, and EIIP).
- **Signal-Processing Core:** Unifies zero-padded FFT cross-correlation (`O(C·N log N)`), Parseval constructive energy boosting (`ΔE`), Tikhonov-regularized frequency-domain noise whitening (`H(ω)`), Peak-to-Sidelobe Ratio (`PSR`), biological zonal profiles, and SVD eigen-promoter modes into a 147-parameter linear model.
- **Pickle-Free & Feather-Light:** Bundles 8 pretrained `.npz` models (`Human` & `Mouse` × `TATA` & `non-TATA` × `dinuc_shuffle` & `deepromoter`; `5.36 MB` total) with **only `numpy` and `scipy`** as runtime dependencies (zero PyTorch, scikit-learn, or GPU requirement).
- **Four Ready-to-Use CLI Subcommands (`fft-pro`):**
  - `fft-pro list-models` — list bundled pretrained models
  - `fft-pro predict` — score 300 bp FASTA sequences with full boost/PSR/lag/zonal diagnostics and optional `--plot`
  - `fft-pro check-gtf` — verify 5′ transcript TSSs directly from a GTF annotation + reference genome FASTA
  - `fft-pro scan` — de novo Overlap-Add FFT (`O(C·G log L)`) genomic contig scanning with TSV/CSV and BED output

## Benchmark Summary
- **Paired Cross-Validation (EPDnew, 4 datasets × 2 negative controls):** Matches or outperforms PWM, Dinuc-LR, 4-mer-LR, 1D-CNN, and DeePromoter (CNN–BiLSTM) across all 8 benchmarks (`MCC = 0.888–0.914`, `AUROC = 0.987–0.992` on DeePromoter negatives; `MCC = 0.755–0.942`, `AUROC = 0.950–0.996` on exact Altschul–Erickson dinucleotide shuffles) with **179× fewer parameters** and **3–4× faster CPU training**.
- **Real Human `hg38` Chromosome-Held-Out Validation (`chr21` → `chr22`):** Achieves `AUROC = 0.993` (`AUPRC = 0.853`, `FPR = 4.3%`) on TATA and `AUROC = 0.929` (`AUPRC = 0.845`) on non-TATA promoters against 2,744 real `chr22` coding exons, introns, and intergenic regions.
- **Cross-Species Generalization:** Zero-shot Human↔Mouse transfer retains `MCC = 0.914–0.945` (TATA) and `0.746–0.894` (non-TATA).

## Quickstart
```bash
pip install fft-pro
fft-pro predict --fasta test_data/sample_promoters_300bp.fa --model human_tata
fft-pro check-gtf --gtf test_data/sample_chr22_20kb.gtf --genome test_data/sample_chr22_20kb.fa --model human_tata
fft-pro scan --fasta test_data/sample_chr22_20kb.fa --model human_tata --both-strands --bed tss_calls.bed
```
