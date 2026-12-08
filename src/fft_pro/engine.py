"""Pure NumPy/SciPy FFT Cross-Correlation inference engine (pickle-free `.npz` models)."""

from __future__ import annotations

from dataclasses import dataclass
from importlib import resources
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import fft as sp_fft

from .encoding import CHANNEL_NAMES, VALID_BASES, encode_sequences

ZONE_NAMES: Tuple[str, ...] = ("upstream", "core", "downstream")


def verify_fft_crosscorr() -> float:
    """Verify FFT cross-correlation matches brute-force correlation to machine precision."""
    rng = np.random.default_rng(0)
    L, n_fft, max_lag = 300, 1024, 50
    s = rng.standard_normal(L).astype(np.float64)
    q = rng.standard_normal(L).astype(np.float64)

    c_fft = np.fft.irfft(np.conj(np.fft.rfft(s, n=n_fft)) * np.fft.rfft(q, n=n_fft), n=n_fft)
    c_fft_lags = np.concatenate([c_fft[-max_lag:], c_fft[: max_lag + 1]])
    c_ref = np.array(
        [
            np.sum(s[max(0, -k) : min(L, L - k)] * q[max(0, k) : min(L, L + k)])
            for k in range(-max_lag, max_lag + 1)
        ],
        dtype=np.float64,
    )
    err = float(np.max(np.abs(c_fft_lags - c_ref)))
    assert err < 1e-8, f"FFT cross-correlation mismatch: max_err={err}"
    return err


def _extract_lag_window(c_full: np.ndarray, max_lag: int) -> np.ndarray:
    return np.concatenate([c_full[..., -max_lag:], c_full[..., : max_lag + 1]], axis=-1)


def _peak_and_psr(
    c_lags: np.ndarray,
    max_lag: int,
    peak_win: int = 5,
    sidelobe_min: int = 30,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    c0 = c_lags[..., max_lag]
    win = c_lags[..., max_lag - peak_win : max_lag + peak_win + 1]
    rel_idx = np.argmax(win, axis=-1)
    peak_val = np.take_along_axis(win, rel_idx[..., None], axis=-1)[..., 0]
    peak_lag = (rel_idx - peak_win).astype(np.float32)

    sidelobes = np.concatenate(
        [c_lags[..., : max_lag - sidelobe_min + 1], c_lags[..., max_lag + sidelobe_min :]],
        axis=-1,
    )
    psr = (peak_val - np.mean(sidelobes, axis=-1)) / (np.std(sidelobes, axis=-1) + 1e-6)
    return c0, peak_val, peak_lag, psr


def _sigmoid(z: np.ndarray) -> np.ndarray:
    zc = np.clip(z, -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-zc))


@dataclass
class FFTProModel:
    """Self-contained, pickle-free FFT-Pro promoter model loaded from `.npz` weights."""

    name: str
    dataset: str
    neg_type: str
    n_fft: int
    max_lag: int
    seq_len: int
    n_eigen: int
    ch_mean: np.ndarray
    ch_std: np.ndarray
    S_pos_energy: float
    F_pos_conj: np.ndarray
    F_neg_conj: np.ndarray
    F_diff_conj: np.ndarray
    H_white_conj: np.ndarray
    zone_F_diff_conj: Dict[str, np.ndarray]
    zone_H_white_conj: Dict[str, np.ndarray]
    eigen_F_conj: np.ndarray
    feature_names: List[str]
    scaler_mean: np.ndarray
    scaler_scale: np.ndarray
    clf_coef: np.ndarray
    clf_intercept: float
    threshold: float
    boost_midpoint: float
    ref_lags: np.ndarray
    ref_white_pos: np.ndarray
    ref_white_neg: np.ndarray
    spatial_kernel: Optional[np.ndarray] = None
    spatial_bias: float = 0.0
    batch_size: int = 2048

    def standardize(self, X: np.ndarray) -> np.ndarray:
        return (X.astype(np.float32, copy=False) - self.ch_mean) / self.ch_std

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Compute the 146-feature FFT cross-correlation boost matrix for (N, 10, 300) tensor."""
        n_samples = X.shape[0]
        n_feat = len(self.feature_names)
        out = np.empty((n_samples, n_feat), dtype=np.float32)

        n_fft = self.n_fft
        max_lag = self.max_lag
        s_pos_norm = float(np.sqrt(self.S_pos_energy) + 1e-8)

        for start in range(0, n_samples, self.batch_size):
            end = min(start + self.batch_size, n_samples)
            Xb = self.standardize(X[start:end])
            q_norm = np.sqrt(np.sum(Xb ** 2, axis=(1, 2))) + 1e-8
            Fq = sp_fft.rfft(Xb, n=n_fft, axis=-1, workers=-1).astype(np.complex64)

            feats: List[np.ndarray] = []

            # 1. Global positive profile
            c_pos = sp_fft.irfft(
                np.sum(self.F_pos_conj[None, :, :] * Fq, axis=1), n=n_fft, axis=-1, workers=-1
            )
            c_pos_lags = _extract_lag_window(c_pos, max_lag)
            pos_c0, pos_p5, pos_lag5, pos_psr5 = _peak_and_psr(c_pos_lags, max_lag, peak_win=5)
            _, pos_p15, _, _ = _peak_and_psr(c_pos_lags, max_lag, peak_win=15)
            feats.extend(
                [
                    pos_c0,
                    pos_p5,
                    pos_p15,
                    pos_lag5,
                    pos_psr5,
                    pos_p5 - self.S_pos_energy,
                    pos_p5 / (s_pos_norm * q_norm),
                ]
            )

            # 2. Global negative profile
            c_neg = sp_fft.irfft(
                np.sum(self.F_neg_conj[None, :, :] * Fq, axis=1), n=n_fft, axis=-1, workers=-1
            )
            c_neg_lags = _extract_lag_window(c_neg, max_lag)
            neg_c0, neg_p5, _, _ = _peak_and_psr(c_neg_lags, max_lag, peak_win=5)
            feats.extend([neg_c0, neg_p5])

            # 3. Contrast (diff) per-channel & summed
            c_diff_ch = sp_fft.irfft(
                self.F_diff_conj[None, :, :] * Fq, n=n_fft, axis=-1, workers=-1
            )
            c_diff_lags = _extract_lag_window(np.sum(c_diff_ch, axis=1), max_lag)
            diff_c0, diff_p5, _, diff_psr5 = _peak_and_psr(c_diff_lags, max_lag, peak_win=5)
            _, diff_p15, _, _ = _peak_and_psr(c_diff_lags, max_lag, peak_win=15)
            feats.extend([diff_c0, diff_p5, diff_p15, diff_psr5])

            # 4. Whitened matched filter per-channel & summed
            c_white_ch = sp_fft.irfft(
                self.H_white_conj[None, :, :] * Fq, n=n_fft, axis=-1, workers=-1
            )
            c_white_lags = _extract_lag_window(np.sum(c_white_ch, axis=1), max_lag)
            w_c0, w_p5, w_lag5, w_psr5 = _peak_and_psr(c_white_lags, max_lag, peak_win=5)
            _, w_p15, _, _ = _peak_and_psr(c_white_lags, max_lag, peak_win=15)
            feats.extend([w_c0, w_p5, w_p15, w_lag5, w_psr5])

            c_diff_ch_lags = _extract_lag_window(c_diff_ch, max_lag)
            dch_c0, dch_p5, _, dch_psr5 = _peak_and_psr(c_diff_ch_lags, max_lag, peak_win=5)
            for c in range(len(CHANNEL_NAMES)):
                feats.extend([dch_c0[:, c], dch_p5[:, c], dch_psr5[:, c]])

            c_white_ch_lags = _extract_lag_window(c_white_ch, max_lag)
            wch_c0, wch_p5, _, wch_psr5 = _peak_and_psr(c_white_ch_lags, max_lag, peak_win=5)
            for c in range(len(CHANNEL_NAMES)):
                feats.extend([wch_c0[:, c], wch_p5[:, c], wch_psr5[:, c]])

            # 5. Biological zonal profiles
            zw_map: Dict[str, np.ndarray] = {}
            for z in ZONE_NAMES:
                cz_d = sp_fft.irfft(
                    np.sum(self.zone_F_diff_conj[z][None, :, :] * Fq, axis=1),
                    n=n_fft,
                    axis=-1,
                    workers=-1,
                )
                zd_c0, zd_p5, _, zd_psr5 = _peak_and_psr(
                    _extract_lag_window(cz_d, max_lag), max_lag, peak_win=5
                )
                cz_w = sp_fft.irfft(
                    np.sum(self.zone_H_white_conj[z][None, :, :] * Fq, axis=1),
                    n=n_fft,
                    axis=-1,
                    workers=-1,
                )
                zw_c0, zw_p5, _, zw_psr5 = _peak_and_psr(
                    _extract_lag_window(cz_w, max_lag), max_lag, peak_win=5
                )
                zw_map[z] = zw_c0
                feats.extend([zd_c0, zd_p5, zd_psr5, zw_c0, zw_p5, zw_psr5])

            z_stack = np.stack([zw_map["upstream"], zw_map["core"], zw_map["downstream"]], axis=-1)
            feats.extend(
                [
                    np.min(z_stack, axis=-1),
                    np.std(z_stack, axis=-1),
                    zw_map["core"] - zw_map["upstream"],
                ]
            )

            # 6. SVD eigen-promoter profiles
            if self.n_eigen > 0:
                ep = []
                for m in range(self.n_eigen):
                    cm = sp_fft.irfft(
                        np.sum(self.eigen_F_conj[m][None, :, :] * Fq, axis=1),
                        n=n_fft,
                        axis=-1,
                        workers=-1,
                    )
                    cm_lags = _extract_lag_window(cm, 15)
                    e_c0 = cm_lags[:, 15]
                    e_p10 = np.max(np.abs(cm_lags[:, 5:26]), axis=-1)
                    feats.extend([e_c0, e_p10])
                    ep.append(e_p10)
                feats.append(np.sum(np.stack(ep, axis=-1) ** 2, axis=-1))

            # 7. Spectral band power (3 biological bands)
            psd = Fq.real ** 2 + Fq.imag ** 2
            p_low = np.log1p(np.mean(psd[:, :, 1:11], axis=-1))
            p_hel = np.log1p(np.mean(psd[:, :, 80:121], axis=-1))
            p_high = np.log1p(np.mean(psd[:, :, 250:], axis=-1))
            for c in range(len(CHANNEL_NAMES)):
                feats.extend([p_low[:, c], p_hel[:, c], p_high[:, c]])

            out[start:end, :] = np.column_stack(feats).astype(np.float32)

        return out

    def predict_proba_from_features(self, F: np.ndarray) -> np.ndarray:
        F_std = (F.astype(np.float64) - self.scaler_mean) / self.scaler_scale
        logits = self.clf_intercept + F_std @ self.clf_coef
        return _sigmoid(logits).astype(np.float64)

    def predict_sequences(
        self,
        records: Sequence[Tuple[str, str]],
        prob_threshold: Optional[float] = None,
    ) -> Tuple[List[Dict[str, object]], int]:
        """Score (header, 300bp_seq) pairs and return rich diagnostic call records."""
        valid_ids: List[str] = []
        valid_seqs: List[str] = []
        skipped = 0
        for h, s in records:
            su = s.upper()
            if len(su) == self.seq_len and set(su).issubset(VALID_BASES):
                valid_ids.append(h.split()[0])
                valid_seqs.append(su)
            else:
                skipped += 1

        if not valid_seqs:
            return [], skipped

        X = encode_sequences(valid_seqs)
        F = self.transform(X)
        probs = self.predict_proba_from_features(F)
        thr = self.threshold if prob_threshold is None else prob_threshold

        idx = {
            k: self.feature_names.index(k)
            for k in (
                "white_total_c0",
                "white_total_peak5",
                "white_total_lag5",
                "white_total_psr5",
                "pos_energy_boost",
                "zone_upstream_white_c0",
                "zone_core_white_c0",
                "zone_downstream_white_c0",
            )
        }

        rows: List[Dict[str, object]] = []
        for i, sid in enumerate(valid_ids):
            w_c0 = float(F[i, idx["white_total_c0"]])
            p = float(probs[i])
            rows.append(
                {
                    "sequence_id": sid,
                    "call": "PROMOTER" if p >= thr else "NON-PROMOTER",
                    "signal_status": "BOOSTING" if w_c0 >= self.boost_midpoint else "DEPRESSING",
                    "probability": round(p, 4),
                    "whitened_boost_c0": round(w_c0, 5),
                    "whitened_peak5": round(float(F[i, idx["white_total_peak5"]]), 5),
                    "optimal_lag_bp": int(F[i, idx["white_total_lag5"]]),
                    "psr": round(float(F[i, idx["white_total_psr5"]]), 3),
                    "energy_boost_delta_E": round(float(F[i, idx["pos_energy_boost"]]), 3),
                    "upstream_boost": round(float(F[i, idx["zone_upstream_white_c0"]]), 5),
                    "core_boost": round(float(F[i, idx["zone_core_white_c0"]]), 5),
                    "downstream_boost": round(float(F[i, idx["zone_downstream_white_c0"]]), 5),
                }
            )
        return rows, skipped

    def query_xcorr_curves(self, sequences: Sequence[str], lag_radius: int = 100) -> np.ndarray:
        """Return whitened cross-correlation curves c(k) for k in [-lag_radius, +lag_radius]."""
        Xb = self.standardize(encode_sequences(sequences))
        Fq = sp_fft.rfft(Xb, n=self.n_fft, axis=-1, workers=-1).astype(np.complex64)
        c_w = sp_fft.irfft(
            np.sum(self.H_white_conj[None, :, :] * Fq, axis=1), n=self.n_fft, axis=-1, workers=-1
        )
        return _extract_lag_window(c_w, lag_radius)


def available_models() -> List[str]:
    """Return sorted list of bundled pretrained model keys (`<dataset>_<bg>`)."""
    models_pkg = resources.files("fft_pro").joinpath("models")
    return sorted(p.name[:-4] for p in models_pkg.iterdir() if p.name.endswith(".npz"))


def load_model(
    model: str = "human_tata",
    bg: str = "dinuc_shuffle",
    path: Optional[Path] = None,
) -> FFTProModel:
    """Load a bundled `.npz` FFT-Pro model (or a custom `.npz` file path)."""
    if path is not None:
        key = Path(path).stem
        data = np.load(path, allow_pickle=False)
    else:
        key = model if model.endswith(("_deepromoter", "_dinuc_shuffle")) else f"{model}_{bg}"
        res = resources.files("fft_pro").joinpath("models", f"{key}.npz")
        with resources.as_file(res) as fpath:
            if not fpath.exists():
                raise FileNotFoundError(
                    f"Unknown model '{key}'. Available: {', '.join(available_models())}"
                )
            data = np.load(fpath, allow_pickle=False)

    with data:
        zone_diff = {z: data[f"zone_{z}_F_diff_conj"] for z in ZONE_NAMES}
        zone_white = {z: data[f"zone_{z}_H_white_conj"] for z in ZONE_NAMES}
        spatial_k = data["spatial_kernel"] if "spatial_kernel" in data else None
        spatial_b = float(data["spatial_bias"]) if "spatial_bias" in data else 0.0

        return FFTProModel(
            name=key,
            dataset=str(data["dataset"]),
            neg_type=str(data["neg_type"]),
            n_fft=int(data["n_fft"]),
            max_lag=int(data["max_lag"]),
            seq_len=int(data["seq_len"]),
            n_eigen=int(data["n_eigen"]),
            ch_mean=data["ch_mean"],
            ch_std=data["ch_std"],
            S_pos_energy=float(data["S_pos_energy"]),
            F_pos_conj=data["F_pos_conj"],
            F_neg_conj=data["F_neg_conj"],
            F_diff_conj=data["F_diff_conj"],
            H_white_conj=data["H_white_conj"],
            zone_F_diff_conj=zone_diff,
            zone_H_white_conj=zone_white,
            eigen_F_conj=data["eigen_F_conj"],
            feature_names=[str(x) for x in data["feature_names"].tolist()],
            scaler_mean=data["scaler_mean"],
            scaler_scale=data["scaler_scale"],
            clf_coef=data["clf_coef"],
            clf_intercept=float(data["clf_intercept"]),
            threshold=float(data["threshold"]),
            boost_midpoint=float(data["boost_midpoint"]),
            ref_lags=data["ref_lags"],
            ref_white_pos=data["ref_white_pos"],
            ref_white_neg=data["ref_white_neg"],
            spatial_kernel=spatial_k,
            spatial_bias=spatial_b,
        )
