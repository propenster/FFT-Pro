"""Vectorized 10-channel sequence + biophysical DNA signal encoder and FASTA I/O."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np

VALID_BASES = frozenset("ACGT")
_RC_TABLE = str.maketrans("ACGTacgt", "TGCAtgca")

CHANNEL_NAMES: List[str] = [
    "seq_A",
    "seq_C",
    "seq_G",
    "seq_T",
    "phys_dG_santalucia",
    "phys_stacking_ornstein",
    "phys_propeller_twist",
    "phys_bendability",
    "phys_cpg",
    "phys_eiip",
]

_ASCII_LUT = np.full(128, -1, dtype=np.int8)
_ASCII_LUT[ord("A")] = 0
_ASCII_LUT[ord("C")] = 1
_ASCII_LUT[ord("G")] = 2
_ASCII_LUT[ord("T")] = 3

_DINUCS = [a + b for a in "ACGT" for b in "ACGT"]

# 1. SantaLucia (1998; 2004) nearest-neighbor duplex free energy dG_37 (kcal/mol)
_DG_SANTALUCIA: Dict[str, float] = {
    "AA": -1.00, "TT": -1.00, "AT": -0.88, "TA": -0.58,
    "CA": -1.45, "TG": -1.45, "GT": -1.44, "AC": -1.44,
    "CT": -1.28, "AG": -1.28, "GA": -1.30, "TC": -1.30,
    "CG": -2.17, "GC": -2.24, "GG": -1.84, "CC": -1.84,
}

# 2. Ornstein et al. (1978) base-stacking energy (kcal/mol)
_STACKING_ORNSTEIN: Dict[str, float] = {
    "AA": -5.37, "TT": -5.37, "AT": -6.57, "TA": -3.82,
    "CA": -6.57, "TG": -6.57, "GT": -10.51, "AC": -10.51,
    "CT": -6.78, "AG": -6.78, "GA": -9.81, "TC": -9.81,
    "CG": -9.69, "GC": -14.59, "GG": -8.26, "CC": -8.26,
}

# 3. El Hassan & Calladine (1996) mean propeller twist (degrees)
_PROPELLER_TWIST: Dict[str, float] = {
    "AA": -18.66, "TT": -18.66, "AT": -15.01, "TA": -11.85,
    "CA": -9.45, "TG": -9.45, "GT": -13.10, "AC": -13.10,
    "CT": -14.00, "AG": -14.00, "GA": -13.48, "TC": -13.48,
    "CG": -10.03, "GC": -11.08, "GG": -8.11, "CC": -8.11,
}

# 4. Dinucleotide bendability / flexibility index
_BENDABILITY: Dict[str, float] = {
    "AA": 0.04, "TT": 0.04, "AT": 0.06, "TA": 0.14,
    "CA": 0.13, "TG": 0.13, "GT": 0.09, "AC": 0.09,
    "CT": 0.08, "AG": 0.08, "GA": 0.09, "TC": 0.09,
    "CG": 0.16, "GC": 0.11, "GG": 0.10, "CC": 0.10,
}

# 5. CpG dinucleotide indicator
_CPG: Dict[str, float] = {d: (1.0 if d == "CG" else 0.0) for d in _DINUCS}

# 6. Electron-Ion Interaction Potential (EIIP; Nair & Sreenadhan, 2006)
_EIIP_LUT = np.array([0.1260, 0.1340, 0.0806, 0.1335], dtype=np.float32)

_DINUC_LUTS = np.stack(
    [
        np.array([table[d] for d in _DINUCS], dtype=np.float32)
        for table in (_DG_SANTALUCIA, _STACKING_ORNSTEIN, _PROPELLER_TWIST, _BENDABILITY, _CPG)
    ],
    axis=0,
)


def reverse_complement(seq: str) -> str:
    """Return the reverse complement of an ACGT DNA string."""
    return seq.translate(_RC_TABLE)[::-1]


def read_fasta(path: Path) -> List[Tuple[str, str]]:
    """Read (header, uppercase_sequence) records from a FASTA file."""
    records: List[Tuple[str, str]] = []
    cur_h: str | None = None
    chunks: List[str] = []
    with Path(path).open("r", encoding="utf-8") as fh:
        for raw in fh:
            line = raw.strip()
            if not line:
                continue
            if line.startswith(">"):
                if cur_h is not None:
                    records.append((cur_h, "".join(chunks).upper()))
                cur_h = line[1:].strip()
                chunks = []
            else:
                chunks.append(line)
        if cur_h is not None:
            records.append((cur_h, "".join(chunks).upper()))
    return records


def encode_sequences(sequences: Sequence[str]) -> np.ndarray:
    """Encode N equal-length ACGT DNA sequences into float32 tensor of shape (N, 10, L)."""
    if not sequences:
        raise ValueError("Cannot encode an empty sequence list.")
    n_seq = len(sequences)
    seq_len = len(sequences[0])
    if any(len(s) != seq_len for s in sequences):
        raise ValueError("All sequences passed to encode_sequences must have equal length.")

    raw = np.frombuffer("".join(sequences).encode("ascii"), dtype=np.uint8).reshape(n_seq, seq_len)
    codes = _ASCII_LUT[raw]
    if np.any(codes < 0):
        raise ValueError("Non-ACGT nucleotide detected during encoding.")

    out = np.empty((n_seq, len(CHANNEL_NAMES), seq_len), dtype=np.float32)
    for b in range(4):
        out[:, b, :] = (codes == b).astype(np.float32) - 0.25

    dinuc_idx = (codes[:, :-1].astype(np.int16) << 2) | codes[:, 1:].astype(np.int16)
    for j in range(5):
        vals = _DINUC_LUTS[j][dinuc_idx]
        out[:, 4 + j, :-1] = vals
        out[:, 4 + j, -1] = vals[:, -1]

    out[:, 9, :] = _EIIP_LUT[codes]
    return out
