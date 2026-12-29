# fw_translate

Standalone, freestanding, zero-heap Zig 0.17.0 offline manga/comic translation
runtime and companion model/evaluation tool suite (`ja`/`zh`/`ko` -> `en`),
targeting embedded Cortex-M85 / Ethos-U55 and host builds.

## Components

- `src/` -- Freestanding pure-Zig runtime library (`fw_translate`) built on **3 runtime binary containers (`NPU1`, `TMNT`, `TRN1`) + plain UTF-8 TSV**:
  - `TRN1` per-chapter translation sidecar & in-progress resumable checkpoint (`flag_in_progress`) codec
  - Plain UTF-8 TSV per-series glossary (`source\ttarget\n`, optional `#` comments), candidate extraction, and honorific masking/restoration
  - Q16 image crop/rotate/resize/quantize OCR preprocessor
  - DB text detector post-processing, bubble grouping, and furigana suppression
  - Greedy CTC decoder loading `TCHR` charsets directly from `NPU1` (`.npub`) `BAKED` `role=other` regions (`CharsetView.openFromNpub`)
  - Unified `TMNT` quantized int8 Marian SSRU NMT engine (single and batched) embedding `TVOC` SentencePiece vocabulary (`vocabView`) and `TSLT` CSR shortlist (`shortlistView`)
  - Resumable chapter job scheduler (checkpointing directly to in-progress `TRN1`) and bubble overlay fitter/renderer
- `tools/translate_models/` -- Offline Ethos-U Vela OCR/detector model pipeline embedding `TCHR` charsets into `.npub` recognizer containers, plus golden tests.
- `tools/translate_eval/` -- Synthetic MIT multilingual evaluation corpus, internal `TPAK` test harness fixture, and host/emulator accuracy + cycle benchmark harness.
- `tools/marian_conv/` -- Mozilla Bergamot (`MPL-2.0`) Marian NMT converter emitting unified single-file `.tmnt` containers (weights + embedded `TVOC` + embedded `TSLT`) and Zig parity runner.
- `docs/TMNT.md`, `docs/TRN1.md` -- Binary wire format specifications.

## Usage

Fetch in `build.zig.zon`:

```bash
zig fetch --save https://github.com/bsikar/fw-translate/archive/refs/tags/v0.1.0.tar.gz
```

Wire in `build.zig`:

```zig
const fw_translate = b.dependency("fw_translate", .{}).module("fw_translate");
exe.root_module.addImport("fw_translate", fw_translate);
```

## Build & Test

```bash
# Core runtime unit and integration tests
zig build test --summary all

# Freestanding Cortex-M85 cross-compile check
zig build check-freestanding

# Companion Zig tools
zig build --build-file tools/translate_models/build.zig test --summary all
zig build --build-file tools/translate_eval/build.zig test --summary all
zig build --build-file tools/marian_conv/zig_runner/build.zig test --summary all

# Companion Python offline tests
python3 -m unittest discover -s tools/translate_models/tests -v
pytest tools/marian_conv/tests/test_marian_conv.py
```

## License

MIT. See [LICENSE](LICENSE).
