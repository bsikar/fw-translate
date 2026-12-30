# fw_translate

[![CI](https://github.com/bsikar/fw-translate/actions/workflows/ci.yml/badge.svg)](https://github.com/bsikar/fw-translate/actions/workflows/ci.yml)
[![Zig 0.17.0](https://img.shields.io/badge/zig-0.17.0-f7a41d)](https://ziglang.org/download/)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

Standalone, freestanding, zero-heap Zig `0.17.0` offline manga/comic translation runtime (`ja`/`zh`/`ko` -> `en`, plus `zh_hant`/`es`/`fr`/`de` routing) and model/evaluation tools for Cortex-M85 / Ethos-U55 and host builds.

## Components

| Path | Description |
| :--- | :--- |
| `src/` | Freestanding Zig runtime (`fw_translate`): OCR preprocessing, detector post-processing, CTC decoding (`NPU1`/`TCHR`), quantized int8 Marian NMT (`TMNT`/`TVOC`/`TSLT`), UTF-8 TSV glossaries, resumable `TRN1` chapter jobs, and bubble overlays ([`docs/TMNT.md`](docs/TMNT.md), [`docs/TRN1.md`](docs/TRN1.md)) |
| [`tools/translate_models/`](tools/translate_models/README.md) | Offline Ethos-U Vela OCR/detector pipeline (`vela_gen.py`) embedding `TCHR` charsets into `.npub` containers |
| [`tools/translate_eval/`](tools/translate_eval/README.md) | Synthetic MIT multilingual evaluation corpus, `TPAK` test fixture, and host/emulator benchmark harness |
| [`tools/marian_conv/`](tools/marian_conv/README.md) | Mozilla Bergamot (`MPL-2.0`) Marian NMT converter emitting unified `.tmnt` containers and Zig parity runner |

## Usage

```bash
zig fetch --save https://github.com/bsikar/fw-translate/archive/refs/tags/v0.2.0.tar.gz
```

```zig
// build.zig
exe.root_module.addImport("fw_translate", b.dependency("fw_translate", .{}).module("fw_translate"));
```

Open a `.tmnt` model **once** at load time (`open_verify_payload` checks full-file CRC-32; use `open_fast` if already verified) and reuse caller-owned buffers sized from `minWorkBytes`/`minWorkBufBytes`. On SDRAM-constrained MCUs, stream weights with `marian.TmntStreamView` and `marian.streamMatVecI8` (see [docs/TMNT.md](docs/TMNT.md)):

```zig
const fw = @import("fw_translate");

pub fn translate(tmnt: []const u8, src: []const u8, work: []u8, src_ids: []u32, tgt_ids: []u32, out: []u8) ![]const u8 {
    const model = try fw.marian.TmntView.open(tmnt, fw.marian.open_verify_payload);
    const vocab = (try model.vocabView()) orelse return error.NotFound;
    const max_seq: usize = model.header.max_seq;
    const n = try vocab.encode(src, fw.tokenizer.enc_add_eos, work, src_ids[0..max_seq]);
    const stats = try fw.marian.greedyDecode(model, src_ids[0..n], max_seq, work, tgt_ids[0..max_seq]);
    const out_len = try vocab.decode(tgt_ids[0..stats.generated_tokens], out);
    return out[0..out_len];
}
```

## Build & Test

Requires Zig `0.17.0` (and Python `3.12+` with `numpy`/`pytest` via `tools/marian_conv/requirements.txt` for Python tests):

```bash
zig build test --summary all
zig build check-freestanding
zig build --build-file tools/translate_models/build.zig test --summary all
zig build --build-file tools/translate_eval/build.zig test --summary all
zig build --build-file tools/marian_conv/zig_runner/build.zig test --summary all
python3 -m unittest discover -s tools/translate_models/tests -v
python3 tools/translate_models/src/build_translate_models.py --check
pytest tools/marian_conv/tests/test_marian_conv.py
```

Part of the [RA8 ecosystem](https://github.com/search?q=user%3Absikar+topic%3Ara8&type=repositories).

## License

First-party code and evaluation corpora are licensed under MIT ([`LICENSE`](LICENSE)). Derivative test fixtures incorporate Apache-2.0, MPL-2.0, and OFL-1.1 assets; see [`THIRD_PARTY_LICENSES.md`](THIRD_PARTY_LICENSES.md) and [`NOTICE`](NOTICE).
