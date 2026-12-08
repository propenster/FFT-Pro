"""Overlap-Add O(C*G log L) genomic FFT scanner and GTF 5'-TSS verification."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.signal import find_peaks, oaconvolve

from .encoding import VALID_BASES, encode_sequences, read_fasta, reverse_complement
from .engine import FFTProModel

_ATTR_RE = re.compile(r'(\w+)\s+"([^"]+)"')


def _get_scan_kernel(model: FFTProModel) -> np.ndarray:
    if model.spatial_kernel is not None:
        return model.spatial_kernel
    h_full = np.fft.irfft(np.conj(model.H_white_conj), n=model.n_fft, axis=-1)
    return h_full[:, : model.seq_len].astype(np.float32)


def scan_contig(
    contig: str,
    model: FFTProModel,
    contig_id: str = "contig_1",
    z_threshold: float = 2.5,
    min_distance: int = 150,
    prob_threshold: float = 0.90,
    both_strands: bool = False,
    tss_offset: int = 249,
) -> Tuple[List[Dict[str, object]], Dict[str, np.ndarray]]:
    """Two-stage Overlap-Add FFT scan + full 146-feature Linear-FFT verification.

    Automatically handles masked 'N' assembly gaps by scanning contiguous ACGT blocks >= 300 bp.
    """
    seq = contig.upper()
    G = len(seq)
    L = model.seq_len
    if G < L:
        raise ValueError(f"Contig '{contig_id}' length ({G}) must be >= {L} bp.")

    kernel = _get_scan_kernel(model)
    idx_psr = model.feature_names.index("white_total_psr5")
    idx_core = model.feature_names.index("zone_core_white_c0")

    strands = [("+", seq)]
    if both_strands:
        strands.append(("-", reverse_complement(seq)))

    calls: List[Dict[str, object]] = []
    plus_track: Dict[str, np.ndarray] = {}

    for strand, s_seq in strands:
        # Split into pure-ACGT contiguous segments (handles assembly N-gaps cleanly)
        blocks: List[Tuple[int, str]] = []
        i = 0
        while i < G:
            while i < G and s_seq[i] not in VALID_BASES:
                i += 1
            j = i
            while j < G and s_seq[j] in VALID_BASES:
                j += 1
            if j - i >= L:
                blocks.append((i, s_seq[i:j]))
            i = j

        for blk_start, blk_seq in blocks:
            Xc = model.standardize(encode_sequences([blk_seq]))[0]  # (10, B)
            boost = (
                np.sum(oaconvolve(Xc, kernel[:, ::-1], mode="valid", axes=-1), axis=0)
                + model.spatial_bias
            ).astype(np.float32)

            med = float(np.median(boost))
            mad = float(np.median(np.abs(boost - med))) * 1.4826 + 1e-8
            z_track = (boost - med) / mad

            if strand == "+" and not plus_track:
                plus_track["tss_positions"] = (
                    np.arange(len(boost), dtype=np.int64) + blk_start + tss_offset
                )
                plus_track["boost_track"] = boost
                plus_track["z_track"] = z_track

            peak_idx, _ = find_peaks(z_track, height=z_threshold, distance=min_distance)
            if len(peak_idx) == 0:
                continue

            windows = [blk_seq[int(pi) : int(pi) + L] for pi in peak_idx]
            F_win = model.transform(encode_sequences(windows))
            probs = model.predict_proba_from_features(F_win)

            for j_idx, pi in enumerate(peak_idx):
                p = float(probs[j_idx])
                if p < prob_threshold:
                    continue
                abs_start = blk_start + int(pi)
                if strand == "+":
                    genomic_tss = abs_start + tss_offset
                    win_start, win_end = abs_start, abs_start + L
                else:
                    rc_tss = abs_start + tss_offset
                    genomic_tss = G - 1 - rc_tss
                    win_start, win_end = G - (abs_start + L), G - abs_start

                calls.append(
                    {
                        "contig_id": contig_id,
                        "strand": strand,
                        "tss_position": int(genomic_tss),
                        "window_start": int(win_start),
                        "window_end": int(win_end),
                        "probability": round(p, 4),
                        "fft_z_score": round(float(z_track[pi]), 3),
                        "psr": round(float(F_win[j_idx, idx_psr]), 3),
                        "core_boost": round(float(F_win[j_idx, idx_core]), 5),
                    }
                )

    calls.sort(key=lambda r: (str(r["contig_id"]), int(r["tss_position"])))
    return calls, plus_track


def parse_gtf_transcripts(gtf_path: Path) -> List[Dict[str, object]]:
    """Parse transcript 5' TSS coordinates from a standard GTF file (1-based inclusive)."""
    transcripts: Dict[str, Dict[str, object]] = {}
    exon_bounds: Dict[str, Dict[str, object]] = {}

    with Path(gtf_path).open("r", encoding="utf-8") as fh:
        for raw in fh:
            if not raw.strip() or raw.startswith("#"):
                continue
            parts = raw.rstrip("\n").split("\t")
            if len(parts) < 9:
                continue
            chrom, _, feat, s_str, e_str, _, strand, _, attrs = parts
            if strand not in ("+", "-"):
                continue
            start, end = int(s_str), int(e_str)
            attr_map = dict(_ATTR_RE.findall(attrs))
            tid = attr_map.get("transcript_id") or attr_map.get("gene_id") or f"{chrom}:{start}-{end}"
            gid = attr_map.get("gene_name") or attr_map.get("gene_id") or tid

            if feat == "transcript":
                tss_0 = (start - 1) if strand == "+" else (end - 1)
                transcripts[tid] = {
                    "transcript_id": tid,
                    "gene_name": gid,
                    "chrom": chrom,
                    "strand": strand,
                    "tss_0based": tss_0,
                }
            elif feat == "exon":
                if tid not in exon_bounds:
                    exon_bounds[tid] = {
                        "transcript_id": tid,
                        "gene_name": gid,
                        "chrom": chrom,
                        "strand": strand,
                        "min_s": start,
                        "max_e": end,
                    }
                else:
                    exon_bounds[tid]["min_s"] = min(int(exon_bounds[tid]["min_s"]), start)
                    exon_bounds[tid]["max_e"] = max(int(exon_bounds[tid]["max_e"]), end)

    if not transcripts and exon_bounds:
        for tid, info in exon_bounds.items():
            strand = str(info["strand"])
            tss_0 = (int(info["min_s"]) - 1) if strand == "+" else (int(info["max_e"]) - 1)
            transcripts[tid] = {
                "transcript_id": tid,
                "gene_name": info["gene_name"],
                "chrom": info["chrom"],
                "strand": strand,
                "tss_0based": tss_0,
            }

    return list(transcripts.values())


def check_gtf(
    gtf_path: Path,
    genome_fasta: Path,
    model: FFTProModel,
    prob_threshold: Optional[float] = None,
) -> Tuple[List[Dict[str, object]], int]:
    """Extract strand-aware [-249..+50] windows around GTF transcript 5' ends and score them."""
    genome: Dict[str, str] = {h.split()[0]: s for h, s in read_fasta(genome_fasta)}
    tx_list = parse_gtf_transcripts(gtf_path)

    valid_meta: List[Dict[str, object]] = []
    valid_records: List[Tuple[str, str]] = []
    skipped = 0

    for tx in tx_list:
        chrom = str(tx["chrom"])
        if chrom not in genome:
            skipped += 1
            continue
        dna = genome[chrom]
        tss = int(tx["tss_0based"])
        strand = str(tx["strand"])

        if strand == "+":
            w_start, w_end = tss - 249, tss + 51
            if w_start < 0 or w_end > len(dna):
                skipped += 1
                continue
            seq = dna[w_start:w_end]
        else:
            w_start, w_end = tss - 50, tss + 250
            if w_start < 0 or w_end > len(dna):
                skipped += 1
                continue
            seq = reverse_complement(dna[w_start:w_end])

        if len(seq) != 300 or not set(seq).issubset(VALID_BASES):
            skipped += 1
            continue

        valid_meta.append(tx)
        valid_records.append((str(tx["transcript_id"]), seq))

    preds, extra_skip = model.predict_sequences(valid_records, prob_threshold=prob_threshold)
    rows: List[Dict[str, object]] = []
    for meta, pred in zip(valid_meta, preds):
        rows.append(
            {
                "transcript_id": meta["transcript_id"],
                "gene_name": meta["gene_name"],
                "chrom": meta["chrom"],
                "strand": meta["strand"],
                "tss_1based": int(meta["tss_0based"]) + 1,
                "call": pred["call"],
                "signal_status": pred["signal_status"],
                "probability": pred["probability"],
                "optimal_lag_bp": pred["optimal_lag_bp"],
                "psr": pred["psr"],
                "energy_boost_delta_E": pred["energy_boost_delta_E"],
                "core_boost": pred["core_boost"],
            }
        )
    return rows, skipped + extra_skip
