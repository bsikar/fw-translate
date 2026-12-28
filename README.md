# fw_translate

Standalone, freestanding, zero-heap Zig 0.17.0 offline manga/comic translation
runtime and companion model/evaluation tool suite (`ja`/`zh`/`ko` -> `en`),
targeting embedded Cortex-M85 / Ethos-U55 and host builds.

## Components

- `src/` -- Freestanding pure-Zig runtime library (`fw_translate`):
  - `TRN1` per-chapter translation sidecar codec and `TGL1` glossary codec
  - Q16 image crop/rotate/resize/quantize OCR preprocessor
  - DB text detector post-processing, bubble grouping, and furigana suppression
  - `TCHR` charset container and greedy CTC decoder
  - `TVOC` SentencePiece Unigram tokenizer
  - `TMNT` / `TSLT` quantized int8 Marian SSRU neural machine translation engine (single and batched)
  - `TRJC` resumable chapter job engine and bubble overlay fitter/renderer
- `tools/translate_models/` -- Offline Ethos-U Vela OCR/detector model pipeline, `.tchr` tables, and golden tests.
- `tools/translate_eval/` -- Synthetic MIT multilingual evaluation corpus and host/emulator accuracy + cycle benchmark harness.
- `tools/marian_conv/` -- Mozilla Bergamot (`MPL-2.0`) Marian NMT converter (`TMNT`/`TVOC`/`TSLT`) and Zig parity runner.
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
