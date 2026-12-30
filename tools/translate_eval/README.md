# `tools/translate_eval`

License-clean multilingual (`ja`, `zh`, `ko` -> `en`) evaluation set and host
benchmarking harness for `fw_translate`.

## Evaluation Set Provenance & Licensing

`tools/translate_eval/corpus/eval_corpus.json` contains **12 author-original
synthetic comic/webtoon pages** (4 per language, 24 labeled speech bubbles)
authored under `MIT` specifically for this repository. Zero third-party or
academic-only manga dataset images or annotations are included.

## What It Measures

1. **Detection (`Det P`, `Det R`, `Det F1`)**:
   Greedy 1-to-1 bounding-box matching at `IoU >= 0.50`, executing
   `detector_post.postProcessF32` (`float`) vs `detector_post.postProcessI8`
   (`host_i8`, including furigana suppression).
2. **OCR (`OCR CER`)**:
   Codepoint-level Levenshtein Character Error Rate (`edits / ref_codepoints`)
   over UTF-8 scalar values, executing `ctc_decode.decodeF32` vs
   `ctc_decode.decodeI8` on `TCHR` charsets (embedded inside `.npub` OCR
   containers at runtime; synthetic in-memory fixtures in `translate_eval`).
3. **Translation (`NMT chrF`, `NMT BLEU4`)**:
   Character n-gram F-score (`chrF6`, `n = 1..6`, `beta = 2.0`, `0..100`) and
   corpus BLEU-4 (Papineni et al. 2002 with add-1 smoothing for higher-order
   n-grams and brevity penalty, `0..100`) comparing pre-quant float32 scoring
   (`float`) vs quantized `TMNT` `marian.greedyDecode` +
   `tokenizer.TvocView.decode` (`host_i8`) and reporting total weight bytes read.
4. **Target Latency & Memory Budget**:
   Parses emulator `--report json` (`emu-report/1`) cycle/stall/memory counters,
   on-target Cortex-M85 `DWT_CYCCNT` (`EMU_BENCH_BEGIN..EMU_BENCH_END`) stage
   timings, ELF32 section footprints (MRAM / static SRAM / static SDRAM), and
   Vela 5.1.0 `.npub` SRAM/OSPI manifest budgets (`--manifests`).

## Running From One Command

```sh
zig build --build-file tools/translate_eval/build.zig run
```

Full emulator benchmark (requires the companion Cortex-M85/Ethos-U55 emulator binary
`ra8_emu` from [`bsikar/ra8-emulator`](https://github.com/bsikar/ra8-emulator) and the
bare-metal `translate_eval_e2e.elf` harness from
[`bsikar/ra8-firmware`](https://github.com/bsikar/ra8-firmware)):

```sh
zig build --build-file tools/translate_eval/build.zig run -- \
  --emu-bin /path/to/ra8_emu \
  --emu-elf /path/to/translate_eval_e2e.elf \
  --emu-part cortex-m85 \
  --manifests tools/translate_models/generated/model_manifests.json
```

Additional CLI flags:

- `--json` -- emit machine-readable JSON metrics (including `benchmark` object when target/manifest data is available)
- `--corpus <path>` -- evaluate an external corpus JSON matching schema 1
- `--emu-bin <bin>` + `--emu-elf <elf>` [--emu-part `<part>`] -- build a `TPAK.BIN` SD pack, boot `translate_eval_e2e.elf` on the target emulator (`--report json`), and score accuracy + latency + memory budget
- `--manifests <path>` -- include Arm Vela `.npub` `model_manifests.json` SRAM/OSPI budgets
- `--emu-log <path>` -- extract `EMU_TRACE`, `EMU_BENCH`, and `emu-report/1` JSON from a saved emulator UART capture
- `--emu-results <path>` -- score pre-extracted emulator trace JSON alongside `float` and `host_i8`
- `--emit-tpak <path>` -- write the deterministic `TPAK` v1 bundle for a corpus

Host test suite:

```sh
zig build --build-file tools/translate_eval/build.zig test --summary all
```

## Measured Cortex-M85 / Ethos-U55 Emulator Benchmark

Target profile: Cortex-M85 (`CPUCLK0 = 1000 MHz`, `1024 KiB` MRAM, `1664 KiB` SRAM,
`0` bus faults).

### Accuracy (Bit-Exact Parity: `emulator` == `host_i8`)

| Lang | Mode | Pages | Bubbles | Det P | Det R | Det F1 | OCR CER | NMT chrF | NMT BLEU4 | Furigana Dropped | Weight Bytes |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ja` | `float` | 4 | 8 | 1.000 | 1.000 | 1.000 | 0.0000 | 100.00 | 100.00 | 2 | 0 |
| `zh` | `float` | 4 | 8 | 1.000 | 1.000 | 1.000 | 0.0000 | 100.00 | 100.00 | 0 | 0 |
| `ko` | `float` | 4 | 8 | 1.000 | 1.000 | 1.000 | 0.0000 | 100.00 | 100.00 | 0 | 0 |
| `overall` | `float` | 12 | 24 | 1.000 | 1.000 | 1.000 | 0.0000 | 100.00 | 100.00 | 2 | 0 |
| `ja` | `host_i8` | 4 | 8 | 1.000 | 0.875 | 0.933 | 0.0263 | 96.94 | 81.16 | 2 | 139496 |
| `zh` | `host_i8` | 4 | 8 | 1.000 | 0.875 | 0.933 | 0.0278 | 95.05 | 86.00 | 0 | 147772 |
| `ko` | `host_i8` | 4 | 8 | 1.000 | 0.875 | 0.933 | 0.0185 | 93.97 | 93.65 | 0 | 206680 |
| `overall` | `host_i8` | 12 | 24 | 1.000 | 0.875 | 0.933 | 0.0234 | 95.31 | 85.62 | 2 | 493948 |
| `ja` | `emulator` | 4 | 8 | 1.000 | 0.875 | 0.933 | 0.0263 | 96.94 | 81.16 | 2 | 139496 |
| `zh` | `emulator` | 4 | 8 | 1.000 | 0.875 | 0.933 | 0.0278 | 95.05 | 86.00 | 0 | 147772 |
| `ko` | `emulator` | 4 | 8 | 1.000 | 0.875 | 0.933 | 0.0185 | 93.97 | 93.65 | 0 | 206680 |
| `overall` | `emulator` | 12 | 24 | 1.000 | 0.875 | 0.933 | 0.0234 | 95.31 | 85.62 | 2 | 493948 |

### Cycle & Latency Budget (Cortex-M85, 1000 MHz CPUCLK0)

| Stage / Metric | Measured Cycles | Latency @ 1000 MHz | Notes |
|---|---:|---:|---|
| Full emulator run (boot + chapter + SD TPAK) | `364,554,786` | `364.55 ms` | `120,541,504` instructions; `234,020,178` SDRAM CPU stall cycles; `0` bus faults |
| Chapter job + in-progress `TRN1` checkpoint/restore + `TRN1` parity (`DWT_CYCCNT`) | `50,804,894` | `50.80 ms` | 2-page / 3-bubble chapter suite with power-cut zero & bit-exact `TRN1` verify |
| SD `TPAK.BIN` mount + read (`DWT_CYCCNT`) | `13,338,580` | `13.34 ms` | `261,088` B payload over emulated 4-bit SDHI |
| 12-page / 24-bubble `TPAK` execution (`DWT_CYCCNT`) | `156,908,490` | `156.91 ms` | **`13.08 ms/page`**, **`6.54 ms/bubble`** (det post + CTC OCR + Unigram + Marian NMT) |
| Companion Ethos-U55 Vela Conv2D | `52,965` | `0.053 ms` | `29,015` instructions; `vela.kicks=1`, `vela.jobs=1`, `bus_faults=0`, `PASS` |

### Memory Budget (1024 KiB MRAM, 1664 KiB SRAM, 256 MiB OSPI)

| Region / Component | Measured Bytes | Budget / Share | Breakdown |
|---|---:|---:|---|
| Firmware MRAM (`translate_eval_e2e.elf`) | `106,579 B` (`104.1 KiB`) | `10.2%` of 1024 KiB | `.text` `83,868` B, `.rodata` `20,291` B, `.data` `448` B, vectors/exidx `1,972` B |
| Firmware static SRAM | `43,008 B` (`42.0 KiB`) | `2.5%` of 1664 KiB | `.bss` `42,528` B, `.data` `448` B, `.stack_canary` `32` B (`+32 KiB` stack = `74.0 KiB` / `4.4%`) |
| Firmware static SDRAM (`.sdram_data`) | `2,994,376 B` (`2.86 MiB`) | `2.2%` of 128 MiB | `s_arena` `897,224` B + `s_tpak_buf` `2,097,152` B (`TPAK.BIN` payload `261,088` B; R `3.94 MB` / W `5.53 MB`) |
| Vela 5.1.0 `.npub` peak SRAM (`det`) | `1,248,080 B` (`1218.83 KiB`) | `73.2%` of 1664 KiB | `det` `1218.83`, `zh` `572.69`, `ko` `562.86`, `ja` `445.48` KiB (`100%` NPU offload; `445.17 KiB` headroom) |
| Vela 5.1.0 `.npub` OSPI total (4 models, 5-region manifest; +~`75 KiB` with embedded `TCHR` slot 5) | `8,121,540 B` (`7931.2 KiB`; `~8,196,304 B` / `8004.2 KiB` with embedded `TCHR`) | `3.1%` of 256 MiB | `det` `650,352` B, `ko` `2,476,360` B (+`16,969` B `TCHR`), `zh` `2,854,016` B (+`35,547` B `TCHR`), `ja` `2,140,812` B (+`22,193` B `TCHR`) |
