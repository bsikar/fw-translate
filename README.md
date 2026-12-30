# fw_translate

[![CI](https://github.com/bsikar/fw-translate/actions/workflows/ci.yml/badge.svg)](https://github.com/bsikar/fw-translate/actions/workflows/ci.yml)
[![Zig 0.17.0](https://img.shields.io/badge/zig-0.17.0-f7a41d)](https://ziglang.org/download/)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

Standalone, freestanding, zero-heap Zig 0.17.0 offline manga/comic translation
runtime and companion model/evaluation tool suite (`ja`/`zh`/`ko` -> `en`, plus
extended `zh_hant`/`es`/`fr`/`de` language-pair routing), targeting embedded
Cortex-M85 / Ethos-U55 and host builds.

## Components

- `src/` -- Freestanding pure-Zig runtime library (`fw_translate`) built on **3 runtime binary containers (`NPU1`, `TMNT`, `TRN1`) + plain UTF-8 TSV**:
  - `TRN1` per-chapter translation sidecar & in-progress resumable checkpoint (`flag_in_progress`) codec
  - Plain UTF-8 TSV per-series glossary (`source\ttarget\n`, optional `#` comments), candidate extraction, and honorific masking/restoration
  - Q16 image crop/rotate/resize/quantize OCR preprocessor and tiled detector planner
  - DB text detector post-processing, bubble grouping, region-kind classification (`dialogue`/`narration`/`sfx`/`sign`), and Japanese-gated furigana suppression
  - Greedy CTC decoder loading `TCHR` charsets directly from `NPU1` (`.npub`) `BAKED` `role=other` regions (`CharsetView.openFromNpub`)
  - Unified `TMNT` quantized int8 Marian SSRU NMT engine (single, batched, and paged `TmntStreamView` / `streamMatVecI8` for SDRAM-constrained targets) embedding `TVOC` SentencePiece vocabulary (`vocabView`) and `TSLT` CSR shortlist (`shortlistView`)
  - Resumable chapter job scheduler (checkpointing directly to in-progress `TRN1` with batched checkpoint intervals and ENOSPC/I/O recovery) and bubble overlay fitter/renderer
- [`tools/translate_models/`](tools/translate_models/README.md) -- Offline Ethos-U Vela OCR/detector model pipeline (including bundled `vela_gen.py`) embedding `TCHR` charsets into `.npub` recognizer containers, plus golden tests.
- [`tools/translate_eval/`](tools/translate_eval/README.md) -- Synthetic MIT multilingual evaluation corpus, internal `TPAK` test harness fixture, and host/emulator accuracy + cycle benchmark harness.
- [`tools/marian_conv/`](tools/marian_conv/README.md) -- Mozilla Bergamot (`MPL-2.0`) Marian NMT converter emitting unified single-file `.tmnt` containers (weights + embedded `TVOC` + embedded `TSLT`) and Zig parity runner.
- [`docs/TMNT.md`](docs/TMNT.md), [`docs/TRN1.md`](docs/TRN1.md) -- Binary wire format specifications.

## Usage

Fetch in `build.zig.zon`:

```bash
zig fetch --save https://github.com/bsikar/fw-translate/archive/refs/tags/v0.2.0.tar.gz
```

Wire in `build.zig`:

```zig
const fw_translate = b.dependency("fw_translate", .{}).module("fw_translate");
exe.root_module.addImport("fw_translate", fw_translate);
```

Translate UTF-8 text from a unified `.tmnt` container (embedded `TVOC` vocabulary
+ quantized int8 Marian NMT, zero heap allocation).

> **Important (one-time open vs per-utterance decode):** Open `TmntView` **once**
> at model load time -- do **not** pass `marian.open_verify_payload` on every
> translation call, because a real Bergamot `.tmnt` is ~55 MiB and payload CRC-32
> scans the entire file. Use `marian.open_verify_payload` once on load (or
> `marian.open_fast` when media integrity was already verified), size `work_buf`
> and token ID buffers from `model.header.max_seq`, and reuse them across calls.
> On SDRAM-constrained MCUs where a ~55 MiB `.tmnt` cannot reside wholly in RAM,
> open the container via `marian.TmntStreamView.open(reader, meta_buf)` and stream
> weight rows through a small DMA/SD cache using `marian.streamMatVecI8` (see
> [`docs/TMNT.md`](docs/TMNT.md)).

```zig
const std = @import("std");
const fw_translate = @import("fw_translate");

pub const LoadedTranslator = struct {
    model: fw_translate.marian.TmntView,
    vocab: fw_translate.tokenizer.TvocView,
    min_work_bytes: usize,
    max_seq: usize,

    /// Call once at model load time (not per utterance).
    pub fn init(tmnt_bytes: []const u8, verify_payload: bool) fw_translate.TranslateError!LoadedTranslator {
        const flags: u8 = if (verify_payload)
            fw_translate.marian.open_verify_payload
        else
            fw_translate.marian.open_fast;
        const model = try fw_translate.marian.TmntView.open(tmnt_bytes, flags);
        const vocab = (try model.vocabView()) orelse return error.NotFound;
        const max_seq: usize = model.header.max_seq;
        const marian_work = try fw_translate.marian.minWorkBytes(model, max_seq, max_seq);
        const tok_work = try fw_translate.tokenizer.minWorkBufBytes(max_seq * 4, vocab.container.header.model_type);
        return .{
            .model = model,
            .vocab = vocab,
            .min_work_bytes = @max(marian_work, tok_work),
            .max_seq = max_seq,
        };
    }

    /// Per-utterance translation over caller-owned buffers (`src_ids.len >= max_seq`,
    /// `tgt_ids.len >= max_seq`, `work_buf.len >= min_work_bytes`).
    pub fn translate(
        self: LoadedTranslator,
        src_utf8: []const u8,
        src_ids: []u32,
        tgt_ids: []u32,
        work_buf: []u8,
        out_utf8: []u8,
    ) fw_translate.TranslateError![]const u8 {
        if (src_ids.len < self.max_seq or tgt_ids.len < self.max_seq or work_buf.len < self.min_work_bytes) {
            return error.InvalidSize;
        }
        const src_len = try self.vocab.encode(
            src_utf8,
            fw_translate.tokenizer.enc_add_eos,
            work_buf,
            src_ids[0..self.max_seq],
        );
        const stats = try fw_translate.marian.greedyDecode(
            self.model,
            src_ids[0..src_len],
            self.max_seq,
            work_buf,
            tgt_ids[0..self.max_seq],
        );
        const out_len = try self.vocab.decode(tgt_ids[0..stats.generated_tokens], out_utf8);
        return out_utf8[0..out_len];
    }
};
```

## Build & Test

### Prerequisites

- **Zig `0.17.0`** for core runtime tests, freestanding Cortex-M85 probe, and companion Zig tools.
- **Python `3.12+`** with **`numpy`** and **`pytest`** (`python3 -m pip install -r tools/marian_conv/requirements.txt`) for offline companion Python tests and manifest checks. Full model rebuilding additionally uses the optional dependencies in [`tools/translate_models/requirements.txt`](tools/translate_models/requirements.txt).

```bash
# Core runtime unit and integration tests
zig build test --summary all

# Freestanding Cortex-M85 cross-compile & non-lazy API/Helium MVE probe check
zig build check-freestanding

# Companion Zig tools
zig build --build-file tools/translate_models/build.zig test --summary all
zig build --build-file tools/translate_eval/build.zig test --summary all
zig build --build-file tools/marian_conv/zig_runner/build.zig test --summary all

# Companion Python offline tests & committed manifest verification
python3 -m unittest discover -s tools/translate_models/tests -v
python3 tools/translate_models/src/build_translate_models.py --check
pytest tools/marian_conv/tests/test_marian_conv.py
```

## License

First-party code and author-original evaluation corpora are licensed under **MIT** (see [LICENSE](LICENSE)).

Redistributed derivative test fixtures (`.tchr` charsets, `.i8`/`.rgb` inference dumps, and Bergamot `.json` reference goldens) incorporate or derive from third-party assets licensed under **Apache-2.0** (PaddleOCR / `RapidOCR` / `monkt`), **MPL-2.0** (Mozilla Bergamot / Firefox Translations), and **OFL-1.1** (Google Noto Sans CJK). Full license texts, provenance, and modification notices are provided in [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md) and [NOTICE](NOTICE).
