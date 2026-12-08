"""Command-line interface for FFT-Pro (`fft-pro`)."""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import Dict, List, Sequence

from . import __version__
from .encoding import read_fasta
from .engine import available_models, load_model
from .scanner import check_gtf, scan_contig


def _write_table(rows: Sequence[Dict[str, object]], out_path: Path) -> None:
    if not rows:
        return
    out_path.parent.mkdir(parents=True, exist_ok=True)
    delim = "," if out_path.suffix.lower() == ".csv" else "\t"
    with out_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()), delimiter=delim)
        writer.writeheader()
        writer.writerows(rows)


def _write_bed(rows: Sequence[Dict[str, object]], bed_path: Path) -> None:
    bed_path.parent.mkdir(parents=True, exist_ok=True)
    with bed_path.open("w", encoding="utf-8") as fh:
        for i, r in enumerate(rows, start=1):
            score = int(round(float(r["probability"]) * 1000))
            fh.write(
                f"{r['contig_id']}\t{r['window_start']}\t{r['window_end']}\t"
                f"FFTPro_TSS_{i}\t{score}\t{r['strand']}\t"
                f"{r['tss_position']}\t{int(r['tss_position']) + 1}\n"
            )


def _print_table(rows: Sequence[Dict[str, object]], max_rows: int = 15) -> None:
    if not rows:
        print("(no rows)")
        return
    cols = list(rows[0].keys())
    shown = list(rows[:max_rows])
    widths = {c: max(len(c), *(len(str(r[c])) for r in shown)) for c in cols}
    print("  ".join(c.ljust(widths[c]) for c in cols))
    print("  ".join("-" * widths[c] for c in cols))
    for r in shown:
        print("  ".join(str(r[c]).ljust(widths[c]) for c in cols))
    if len(rows) > max_rows:
        print(f"... ({len(rows) - max_rows} more rows; use --out to save all)")


def _cmd_list_models(_: argparse.Namespace) -> None:
    print(f"FFT-Pro v{__version__} bundled models:")
    for key in available_models():
        print(f"  - {key}")


def _cmd_predict(args: argparse.Namespace) -> None:
    model = load_model(model=args.model, bg=args.bg, path=args.model_path)
    records = read_fasta(args.fasta)
    rows, skipped = model.predict_sequences(records, prob_threshold=args.threshold)
    n_prom = sum(1 for r in rows if r["call"] == "PROMOTER")
    print(
        f"[FFT-Pro] Model={model.name} | Scored={len(rows)} (skipped={skipped}) | "
        f"PROMOTER={n_prom}, NON-PROMOTER={len(rows) - n_prom}"
    )
    _print_table(rows)
    if args.out is not None:
        _write_table(rows, args.out)
        print(f"Saved table -> {args.out}")
    if args.plot is not None and rows:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
        except ImportError as exc:
            raise SystemExit("Install matplotlib (`pip install fft-pro[plot]`) to use --plot.") from exc

        valid_seqs = [s for _, s in records if len(s) == model.seq_len and set(s).issubset(set("ACGT"))]
        n_plot = min(len(valid_seqs), 6)
        curves = model.query_xcorr_curves(valid_seqs[:n_plot], lag_radius=100)
        fig, ax = plt.subplots(figsize=(10, 4.8))
        ax.plot(model.ref_lags, model.ref_white_pos, color="black", lw=2.2, label="Reference Promoters")
        ax.plot(model.ref_lags, model.ref_white_neg, color="gray", lw=1.5, ls="--", label="Reference Non-Promoters")
        for i in range(n_plot):
            r = rows[i]
            col = "#1f77b4" if r["call"] == "PROMOTER" else "#d62728"
            ax.plot(
                model.ref_lags,
                curves[i],
                lw=1.3,
                alpha=0.82,
                color=col,
                label=f"{r['sequence_id']} ({r['call']}, p={r['probability']:.2f})",
            )
        ax.axvline(0, color="gray", lw=0.8, ls=":")
        ax.axhline(0, color="gray", lw=0.8, ls=":")
        ax.set_xlabel("Lag k (bp relative to TSS)")
        ax.set_ylabel("Whitened FFT Cross-Correlation c(k)")
        ax.set_title(f"FFT-Pro Query Cross-Correlation ({model.name})")
        ax.legend(fontsize=8, loc="upper right")
        ax.grid(alpha=0.25)
        fig.tight_layout()
        args.plot.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(args.plot, dpi=160)
        plt.close(fig)
        print(f"Saved cross-correlation plot -> {args.plot}")


def _cmd_scan(args: argparse.Namespace) -> None:
    model = load_model(model=args.model, bg=args.bg, path=args.model_path)
    all_calls: List[Dict[str, object]] = []
    for h, seq in read_fasta(args.fasta):
        cid = h.split()[0]
        if len(seq) < model.seq_len:
            continue
        calls, _ = scan_contig(
            seq,
            model=model,
            contig_id=cid,
            z_threshold=args.z_threshold,
            min_distance=args.min_distance,
            prob_threshold=args.prob_threshold,
            both_strands=args.both_strands,
        )
        all_calls.extend(calls)

    print(f"[FFT-Pro] Scanned {args.fasta.name} using {model.name} -> {len(all_calls)} putative TSS calls")
    _print_table(all_calls)
    if args.out is not None:
        _write_table(all_calls, args.out)
        print(f"Saved calls -> {args.out}")
    if args.bed is not None:
        _write_bed(all_calls, args.bed)
        print(f"Saved BED -> {args.bed}")


def _cmd_check_gtf(args: argparse.Namespace) -> None:
    model = load_model(model=args.model, bg=args.bg, path=args.model_path)
    rows, skipped = check_gtf(args.gtf, args.genome, model=model, prob_threshold=args.threshold)
    n_prom = sum(1 for r in rows if r["call"] == "PROMOTER")
    print(
        f"[FFT-Pro] GTF TSS Check ({model.name}) | Evaluated={len(rows)} transcripts (skipped={skipped}) | "
        f"PROMOTER={n_prom}, NON-PROMOTER={len(rows) - n_prom}"
    )
    _print_table(rows)
    if args.out is not None:
        _write_table(rows, args.out)
        print(f"Saved GTF TSS report -> {args.out}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="fft-pro",
        description="FFT-Pro: Fast Fourier Transform cross-correlation promoter caller and TSS scanner.",
    )
    parser.add_argument("--version", action="version", version=f"fft-pro {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_list = sub.add_parser("list-models", help="List bundled pretrained FFT-Pro models.")
    p_list.set_defaults(func=_cmd_list_models)

    p_pred = sub.add_parser("predict", help="Score 300 bp candidate sequences from a FASTA file.")
    p_pred.add_argument("--fasta", type=Path, required=True, help="Input 300 bp FASTA file.")
    p_pred.add_argument("--model", default="human_tata", help="Organism/class model (default: human_tata).")
    p_pred.add_argument("--bg", choices=["dinuc_shuffle", "deepromoter"], default="dinuc_shuffle")
    p_pred.add_argument("--model-path", type=Path, default=None, help="Optional custom .npz model path.")
    p_pred.add_argument("--threshold", type=float, default=None, help="Optional custom probability threshold.")
    p_pred.add_argument("--out", type=Path, default=None, help="Output TSV or CSV path.")
    p_pred.add_argument("--plot", type=Path, default=None, help="Optional cross-correlation PNG path.")
    p_pred.set_defaults(func=_cmd_predict)

    p_scan = sub.add_parser("scan", help="De novo Overlap-Add FFT TSS scan across genomic contigs.")
    p_scan.add_argument("--fasta", type=Path, required=True, help="Genomic contig FASTA file.")
    p_scan.add_argument("--model", default="human_tata", help="Organism/class model (default: human_tata).")
    p_scan.add_argument("--bg", choices=["dinuc_shuffle", "deepromoter"], default="dinuc_shuffle")
    p_scan.add_argument("--model-path", type=Path, default=None)
    p_scan.add_argument("--z-threshold", type=float, default=2.5, help="Stage-1 FFT peak Z-score threshold.")
    p_scan.add_argument("--min-distance", type=int, default=150, help="Minimum spacing (bp) between peaks.")
    p_scan.add_argument("--prob-threshold", type=float, default=0.90, help="Stage-2 probability threshold.")
    p_scan.add_argument("--both-strands", action="store_true", help="Scan both + and - strands.")
    p_scan.add_argument("--out", type=Path, default=None, help="Output TSV or CSV path.")
    p_scan.add_argument("--bed", type=Path, default=None, help="Output BED file path.")
    p_scan.set_defaults(func=_cmd_scan)

    p_gtf = sub.add_parser("check-gtf", help="Verify 5' transcript TSSs from a GTF + reference genome FASTA.")
    p_gtf.add_argument("--gtf", type=Path, required=True, help="Input GTF annotation file.")
    p_gtf.add_argument("--genome", type=Path, required=True, help="Reference genome/contig FASTA file.")
    p_gtf.add_argument("--model", default="human_tata", help="Organism/class model (default: human_tata).")
    p_gtf.add_argument("--bg", choices=["dinuc_shuffle", "deepromoter"], default="dinuc_shuffle")
    p_gtf.add_argument("--model-path", type=Path, default=None)
    p_gtf.add_argument("--threshold", type=float, default=None)
    p_gtf.add_argument("--out", type=Path, default=None, help="Output TSV or CSV path.")
    p_gtf.set_defaults(func=_cmd_check_gtf)

    return parser


def main(argv: Sequence[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main(sys.argv[1:])
