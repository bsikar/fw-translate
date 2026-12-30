# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Brighton Sikarskie
"""Offline stdlib unit tests for `tools/translate_models` (no Vela/TF/Torch required)."""

from __future__ import annotations

import struct
import sys
import unittest
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from build_translate_models import check_committed_artifacts  # noqa: E402
from goldens import QuantParams, preprocess_crop_rgb_to_u8_and_i8  # noqa: E402
from model_registry import (  # noqa: E402
    MODEL_SPECS,
    OCR_MODEL_CHINESE,
    OCR_MODEL_JAPANESE,
    OCR_MODEL_KOREAN,
    ROTATION_CCW_90,
    PreprocessSpec,
)
from qat_finetune import fake_quant_tensor_pure  # noqa: E402
from tchr_format import (  # noqa: E402
    DeterministicPrng,
    build_pruned_vocab,
    decode_tchr,
    embed_tchr_in_npub,
    encode_tchr,
    extract_tchr_from_npub,
)
from vela_compat_check import check_npub_bytes, fnv1a32  # noqa: E402

_EXPECTED_PATCH_I8_LEN = 12


class TranslateModelsTest(unittest.TestCase):
    """Offline tests covering TCHR wire format, script pruning, PRNG, and manifests."""

    def _check_eq(self, got: object, want: object) -> None:
        """Fail unittest case with readable diff if `got != want`."""
        if got != want:
            self.fail(f"{got!r} != {want!r}")

    def _check_true(self, *, cond: bool, msg: str) -> None:
        """Fail unittest case when required predicate is false."""
        if not cond:
            self.fail(msg)

    def _expect_value_error(self, fn: object, *args: object, **kwargs: object) -> None:
        """Fail unless invoking callable raises `ValueError`."""
        raised = False
        try:
            fn(*args, **kwargs)  # type: ignore[operator]
        except ValueError:
            raised = True
        self._check_true(cond=raised, msg=f"expected ValueError from {fn!r}")

    def test_tchr_roundtrip_and_crc_tamper_detection(self) -> None:
        """TCHR encodes canonical headers and detects single-bit payload tampering."""
        tokens = ["", "\u4eca", "\u5929", " "]
        raw = encode_tchr(tokens, ocr_model=OCR_MODEL_CHINESE)
        table = decode_tchr(raw)
        self._check_eq(table.ocr_model, OCR_MODEL_CHINESE)
        self._check_eq(table.blank_index, 0)
        self._check_eq(table.tokens, tuple(tokens))

        tampered = bytearray(raw)
        tampered[-1] ^= 0x01
        self._expect_value_error(decode_tchr, bytes(tampered))

    def test_tchr_rejects_bad_blank_or_header_magic(self) -> None:
        """TCHR encoder and decoder reject non-empty blank entries, bad magic, and OOB fields."""
        self._expect_value_error(encode_tchr, ["x", "y"], ocr_model=OCR_MODEL_KOREAN)
        raw = bytearray(encode_tchr(["", "a"], ocr_model=OCR_MODEL_KOREAN))
        struct.pack_into("<I", raw, 0, 0x12345678)
        self._expect_value_error(decode_tchr, bytes(raw))

        # Invalid ocr_model=9 with valid CRC must be rejected by decode_tchr.
        bad_ocr = bytearray(encode_tchr(["", "a"], ocr_model=OCR_MODEL_KOREAN))
        bad_ocr[16] = 9
        struct.pack_into("<I", bad_ocr, 12, 0)
        import zlib
        struct.pack_into("<I", bad_ocr, 12, zlib.crc32(bad_ocr) & 0xFFFFFFFF)
        self._expect_value_error(decode_tchr, bytes(bad_ocr))

        # Double-embedding TCHR into NPU1 or bogus region_count must raise ValueError.
        base_npub = TestVelaCompatAndQatHelpers._build_synthetic_npub()
        tchr_raw = encode_tchr(["", "a"], ocr_model=OCR_MODEL_KOREAN)
        merged = embed_tchr_in_npub(base_npub, tchr_raw)
        self._expect_value_error(embed_tchr_in_npub, merged, tchr_raw)

        bad_rc = bytearray(base_npub)
        struct.pack_into("<I", bad_rc, 12, 99)
        struct.pack_into("<I", bad_rc, 28, fnv1a32(bytes(bad_rc[32:])))
        self._expect_value_error(extract_tchr_from_npub, bytes(bad_rc))

    def test_script_pruning_keeps_core_characters(self) -> None:
        """Japanese, Korean, and Chinese pruning rules retain blank, space, and script chars."""
        raw_ja = ["\u3042", "\u30ab", "\u4eca", "\u9f8d", "a"]
        _, ids_ja, pruned_ja = build_pruned_vocab(raw_ja, len(raw_ja) + 2, "japanese_jis_l1")
        self._check_eq(pruned_ja[0], "")
        self._check_true(cond="\u3042" in pruned_ja, msg="missing hiragana in pruned_ja")
        self._check_true(cond="\u4eca" in pruned_ja, msg="missing JIS L1 kanji in pruned_ja")
        self._check_true(cond=" " in pruned_ja, msg="missing trailing space in pruned_ja")
        self._check_eq(len(ids_ja), len(pruned_ja))

        raw_ko = ["\uac00", "\ub098", "\u5929"]
        _, _, pruned_ko = build_pruned_vocab(raw_ko, len(raw_ko) + 2, "korean_ksx1001")
        self._check_eq(pruned_ko, ["", "\uac00", "\ub098", " "])

        raw_zh = ["\u4eca", "\u5929", "\u9580"]
        _, _, pruned_zh = build_pruned_vocab(raw_zh, len(raw_zh) + 2, "chinese_gb2312_big5")
        self._check_eq(pruned_zh, ["", "\u4eca", "\u5929", "\u9580", " "])

    def test_deterministic_prng_is_repeatable(self) -> None:
        """Deterministic SplitMix PRNG yields identical draws for matching seeds."""
        a = DeterministicPrng(42)
        b = DeterministicPrng(42)
        seq_a = [a.randint(1, 100) for _ in range(16)]
        seq_b = [b.randint(1, 100) for _ in range(16)]
        self._check_eq(seq_a, seq_b)

    def test_registry_specs_consistent(self) -> None:
        """All 4 pipeline specs record Apache-2.0 source and valid geometries."""
        self._check_eq(set(MODEL_SPECS.keys()), {"det", "ko", "zh", "ja"})
        self._check_eq(MODEL_SPECS["ja"].ocr_model_id, OCR_MODEL_JAPANESE)
        for spec in MODEL_SPECS.values():
            self._check_eq(spec.onnx_asset.license_id, "Apache-2.0")
            self._check_true(cond=spec.preprocess.width > 0, msg="width must be positive")
            self._check_true(cond=spec.preprocess.height > 0, msg="height must be positive")

    def test_q16_preprocess_and_ccw90_rotation(self) -> None:
        """Pure-Python Q16 crop+ccw_90+quantize matches half-pixel Zig geometry."""
        src = bytes([10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120])
        spec = PreprocessSpec(
            width=2,
            height=2,
            mean=(0.5, 0.5, 0.5),
            inv_std=(2.0, 2.0, 2.0),
            input_scale=1.0 / 255.0,
            rotation=ROTATION_CCW_90,
        )
        u8_bytes, i8_bytes = preprocess_crop_rgb_to_u8_and_i8(
            src,
            (2, 2),
            (0, 0, 2, 2),
            spec,
            QuantParams(scale=1.0 / 128.0, zero_point=0),
        )
        self._check_eq(list(u8_bytes), [40, 50, 60, 100, 110, 120, 10, 20, 30, 70, 80, 90])
        self._check_eq(len(i8_bytes), _EXPECTED_PATCH_I8_LEN)

    def test_committed_artifacts_valid_and_present(self) -> None:
        """Fail if model_manifests.json is missing and verify all committed artifacts."""
        gen_dir = Path(__file__).resolve().parents[1] / "generated"
        manifest = gen_dir / "model_manifests.json"
        self.assertTrue(manifest.is_file(), f"missing required manifest: {manifest}")
        self._check_eq(check_committed_artifacts(gen_dir), [])


_SCALE_TOL = 1e-5
_QUANT_TOL = 1e-4


def _expect(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


class TestVelaCompatAndQatHelpers(unittest.TestCase):
    """Tests for `vela_compat_check.py` and pure-Python `qat_finetune.py` helpers."""

    @staticmethod
    def _build_synthetic_npub(
        *,
        magic: int = 0x3155_504E,
        version: int = 1,
        corrupt_fnv: bool = False,
        include_stop: bool = True,
    ) -> bytes:
        stream_words = [0x0002] + ([0x0000] if include_stop else [])
        cop1 = struct.pack("<I", 0x3150_4F43)
        cop1 += struct.pack("<BBH", 2, 0, len(stream_words))
        cop1 += struct.pack(f"<{len(stream_words)}I", *stream_words)
        table_end = 32 + 16
        desc = struct.pack("<4I", 0, 1, len(cop1), table_end)
        body = desc + cop1
        digest = fnv1a32(body)
        if corrupt_fnv:
            digest ^= 0xDEAD_BEEF
        hdr = struct.pack(
            "<8I",
            magic,
            version,
            32 + len(body),
            1,
            table_end,
            len(cop1),
            256,
            digest,
        )
        return hdr + body

    def test_vela_compat_accepts_valid_npub(self) -> None:
        """Valid synthetic .npub passes FNV-1a, COP1, and OP_STOP validation."""
        blob = self._build_synthetic_npub()
        rep = check_npub_bytes(blob, sram_kib=1218.83, cpu_operators=0)
        _expect(rep.ok, f"unexpected errors: {rep.errors}")
        _expect(rep.fnv1a_ok, "fnv1a_ok should be True")
        _expect(rep.cop1_found, "cop1_found should be True")
        _expect(rep.has_stop, "has_stop should be True")

    def test_vela_compat_rejects_bad_magic_fnv_cpu_ops_and_sram(self) -> None:
        """Corrupt magic, FNV, missing OP_STOP, CPU fallback, or SRAM overflow fail."""
        _expect(
            not check_npub_bytes(self._build_synthetic_npub(magic=0xDEADBEEF)).ok,
            "bad magic should fail",
        )
        _expect(
            not check_npub_bytes(self._build_synthetic_npub(corrupt_fnv=True)).ok,
            "corrupt FNV should fail",
        )
        _expect(
            not check_npub_bytes(self._build_synthetic_npub(include_stop=False)).ok,
            "missing OP_STOP should fail",
        )
        _expect(
            not check_npub_bytes(self._build_synthetic_npub(), cpu_operators=2).ok,
            "CPU fallback operators should fail",
        )
        _expect(
            not check_npub_bytes(self._build_synthetic_npub(), sram_kib=1700.0).ok,
            "SRAM budget overflow should fail",
        )

    def test_embed_and_extract_tchr_in_npub(self) -> None:
        """Embedding TCHR as a BAKED role=other region preserves NPU1 validity and round-trips."""
        base_npub = self._build_synthetic_npub()
        tchr_raw = encode_tchr(["", "\u3042", "\u3044", "A"], ocr_model=2)
        merged = embed_tchr_in_npub(base_npub, tchr_raw)

        rep = check_npub_bytes(merged, sram_kib=512.0, cpu_operators=0)
        _expect(rep.ok, f"merged .npub failed check: {rep.errors}")
        _expect(rep.region_count == 2, f"expected 2 regions, got {rep.region_count}")
        _expect(rep.regions[1].role == 4, f"expected role=4 (other), got {rep.regions[1].role}")
        _expect(rep.regions[1].flags == 1, f"expected BAKED flag, got {rep.regions[1].flags}")

        extracted = extract_tchr_from_npub(merged)
        _expect(extracted.ocr_model == 2, f"ocr_model mismatch: {extracted.ocr_model}")
        _expect(
            extracted.tokens == ("", "\u3042", "\u3044", "A"),
            f"tokens mismatch: {extracted.tokens}",
        )

        with self.assertRaises(ValueError):
            extract_tchr_from_npub(base_npub)

    def test_qat_fake_quant_tensor_pure_clamps_and_scales(self) -> None:
        """Pure-Python symmetric INT8 fake quantization preserves scale and endpoints."""
        q, scale = fake_quant_tensor_pure([-12.7, 0.0, 6.35, 12.7], bits=8)
        _expect(abs(scale - 0.1) < _SCALE_TOL, f"scale mismatch: {scale}")
        _expect(abs(q[0] - (-12.7)) < _QUANT_TOL, f"q[0] mismatch: {q[0]}")
        _expect(abs(q[-1] - 12.7) < _QUANT_TOL, f"q[-1] mismatch: {q[-1]}")

        # build_ja_char_pool includes prolonged sound mark, vu, and iteration mark.
        from ja_vertical_adapt import build_ja_char_pool  # noqa: PLC0415

        pool = build_ja_char_pool(["", "\u30fc", "\u30f4", "\u3005", "\u3042"])
        _expect("\u30fc" in pool, "missing katakana prolonged sound mark U+30FC")
        _expect("\u30f4" in pool, "missing katakana vu U+30F4")
        _expect("\u3005" in pool, "missing kanji iteration mark U+3005")


if __name__ == "__main__":
    unittest.main()


class TestAuditRemediations(unittest.TestCase):
    """Regression tests for Sprint 4 audit fixes (RA8FW-2129, 2144, 2148, 2440, 2499)."""

    def test_load_vela_gen_resolves_bundled_module(self) -> None:
        import build_translate_models as btm  # noqa: PLC0415

        mod = btm._load_vela_gen()
        self.assertTrue(hasattr(mod, "distill_blob"))

    def test_cli_zero_args_returns_usage_code_2(self) -> None:
        import build_translate_models as btm  # noqa: PLC0415

        self.assertEqual(btm.main([]), 2)

    def test_find_vela_bin_supports_windows_vela_exe(self) -> None:
        import tempfile  # noqa: PLC0415
        import build_translate_models as btm  # noqa: PLC0415

        with tempfile.TemporaryDirectory() as td:
            fake_py = Path(td) / "python.exe"
            fake_vela = Path(td) / "vela.exe"
            fake_py.write_bytes(b"")
            fake_vela.write_bytes(b"")
            orig_which = btm.shutil.which
            try:
                btm.shutil.which = lambda _name: None  # type: ignore[assignment]
                self.assertEqual(btm._find_vela_bin(fake_py), fake_vela)
            finally:
                btm.shutil.which = orig_which

    def test_eval_phrases_disjoint_from_eval_corpus(self) -> None:
        import json  # noqa: PLC0415
        import build_translate_models as btm  # noqa: PLC0415
        from model_registry import MODEL_SPECS  # noqa: PLC0415

        corpus_path = Path(__file__).resolve().parents[2] / "translate_eval" / "corpus" / "eval_corpus.json"
        corpus = json.loads(corpus_path.read_text(encoding="utf-8"))
        corpus_texts = {
            b["source_text"]
            for page in corpus["pages"]
            for b in page["bubbles"]
        }
        dummy_fonts = Path("/nonexistent")
        for name in ("ko", "zh", "ja"):
            cases = btm._eval_cases_for_spec(MODEL_SPECS[name], dummy_fonts)
            for phrase, *_ in cases:
                self.assertNotIn(phrase, corpus_texts, f"{name} phrase leaked into eval_corpus.json: {phrase}")

    def test_vela_compat_handles_truncated_region_table_and_bad_flags(self) -> None:
        import struct  # noqa: PLC0415
        from vela_compat_check import check_npub_bytes, fnv1a32  # noqa: PLC0415

        # Truncated region table (region_count=4 but buffer only has 32B header).
        trunc_hdr = struct.pack("<8I", 0x3155_504E, 1, 32, 4, 32, 4, 256, fnv1a32(b""))
        rep = check_npub_bytes(trunc_hdr, path="trunc.npub")
        self.assertFalse(rep.ok)
        self.assertTrue(any("exceeds total_bytes" in e for e in rep.errors))

        # Region with both BAKED and ALIAS flags + forward alias.
        desc = struct.pack("<4I", 0, 0x3, 4, 1)
        body = desc + b"\x00\x00\x00\x00"
        hdr = struct.pack("<8I", 0x3155_504E, 1, 32 + len(body), 1, 48, 4, 256, fnv1a32(body))
        rep2 = check_npub_bytes(hdr + body, path="bad_flags.npub")
        self.assertFalse(rep2.ok)
        self.assertTrue(any("both BAKED and ALIAS" in e for e in rep2.errors))

    def test_ja_vertical_glyph_map_and_manga_kanji_strategy(self) -> None:
        from ja_vertical_adapt import map_vertical_glyph  # noqa: PLC0415
        from tchr_format import build_keep_set  # noqa: PLC0415

        self.assertEqual(map_vertical_glyph("\u300c"), "\ufe41")
        self.assertEqual(map_vertical_glyph("\u30fc"), "\ufe31")
        ks = build_keep_set("japanese_jis_l1_plus_manga_top500")
        assert ks is not None
        for ch in ("\u5486", "\u54ee", "\u6bb2", "\u6ec5", "\u7149", "\u7344", "\u65ac", "\u546a"):
            self.assertIn(ch, ks)
