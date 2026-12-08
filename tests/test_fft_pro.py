"""Unit tests for FFT-Pro."""

from __future__ import annotations

import unittest
from pathlib import Path

from fft_pro import available_models, check_gtf, load_model, scan_contig, verify_fft_crosscorr
from fft_pro.encoding import encode_sequences, read_fasta, reverse_complement

REPO_ROOT = Path(__file__).resolve().parent.parent
TEST_DATA = REPO_ROOT / "test_data"


class TestFFTPro(unittest.TestCase):
    def test_fft_crosscorr_exactness(self) -> None:
        err = verify_fft_crosscorr()
        self.assertLess(err, 1e-10)

    def test_encoding_shape_and_rc(self) -> None:
        seq = "ACGT" * 75
        X = encode_sequences([seq])
        self.assertEqual(X.shape, (1, 10, 300))
        self.assertEqual(reverse_complement("AACGTT"), "AACGTT")
        self.assertEqual(reverse_complement("TATAAA"), "TTTATA")

    def test_bundled_models_present(self) -> None:
        models = available_models()
        self.assertEqual(len(models), 8)
        self.assertIn("human_tata_dinuc_shuffle", models)
        self.assertIn("mouse_non_tata_deepromoter", models)

    def test_predict_sample_fasta(self) -> None:
        model = load_model("human_tata", bg="dinuc_shuffle")
        records = read_fasta(TEST_DATA / "sample_promoters_300bp.fa")
        rows, skipped = model.predict_sequences(records)
        self.assertEqual(skipped, 0)
        self.assertEqual(len(rows), 10)
        prom_calls = [r for r in rows if r["sequence_id"].startswith("PROMOTER_")]
        neg_calls = [r for r in rows if r["sequence_id"].startswith("SHUFFLED_NEG_")]
        # Expect strong separation between real held-out promoters and exact dinuc-shuffled twins
        self.assertGreaterEqual(sum(r["call"] == "PROMOTER" for r in prom_calls), 4)
        self.assertGreaterEqual(sum(r["call"] == "NON-PROMOTER" for r in neg_calls), 4)

    def test_scan_sample_chr22(self) -> None:
        model = load_model("human_tata", bg="dinuc_shuffle")
        cid, seq = read_fasta(TEST_DATA / "sample_chr22_20kb.fa")[0]
        calls, track = scan_contig(seq, model=model, contig_id=cid, both_strands=True)
        self.assertIn("z_track", track)
        self.assertEqual(len(track["z_track"]), len(seq) - 300 + 1)
        self.assertIsInstance(calls, list)

    def test_check_gtf_sample(self) -> None:
        model = load_model("human_tata", bg="dinuc_shuffle")
        rows, skipped = check_gtf(
            TEST_DATA / "sample_chr22_20kb.gtf",
            TEST_DATA / "sample_chr22_20kb.fa",
            model=model,
        )
        self.assertEqual(skipped, 0)
        self.assertGreaterEqual(len(rows), 3)
        by_id = {r["transcript_id"]: r for r in rows}
        self.assertEqual(by_id["IGLL5_8_tx"]["call"], "PROMOTER")
        self.assertEqual(by_id["IGLL5_16_tx"]["call"], "PROMOTER")
        self.assertEqual(by_id["IGLL5_28_tx"]["call"], "PROMOTER")
        self.assertEqual(by_id["DECOY_1_tx"]["call"], "NON-PROMOTER")
        self.assertEqual(by_id["DECOY_2_tx"]["call"], "NON-PROMOTER")


if __name__ == "__main__":
    unittest.main()
