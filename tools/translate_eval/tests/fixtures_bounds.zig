//! SPDX-License-Identifier: MIT
//! Copyright (c) 2026 Brighton Sikarskie
//!
//! Bounds and NaN/Inf quantization regression tests for `translate_eval` fixtures.

const std = @import("std");
const eval = @import("eval");

test "quantizeF32ToI8 clamps out-of-range/Inf/NaN without trapping and buildNmtCase rejects >max_seq" {
    try std.testing.expectEqual(@as(i8, 0), eval.fixtures.quantizeF32ToI8(std.math.nan(f32), 0.1, 0));
    try std.testing.expectEqual(@as(i8, 127), eval.fixtures.quantizeF32ToI8(std.math.inf(f32), 0.1, 0));
    try std.testing.expectEqual(@as(i8, -128), eval.fixtures.quantizeF32ToI8(-std.math.inf(f32), 0.1, 0));
    try std.testing.expectEqual(@as(i8, 127), eval.fixtures.quantizeF32ToI8(1.0e20, 0.1, 0));
    try std.testing.expectEqual(@as(i8, -128), eval.fixtures.quantizeF32ToI8(-1.0e20, 0.1, 0));

    const long_bubble = eval.corpus.BubbleSpec{
        .x = 0,
        .y = 0,
        .w = 100,
        .h = 50,
        .orientation = "horizontal",
        .source_text = "hi",
        .english_ref = "w1 w2 w3 w4 w5 w6 w7 w8 w9 w10 w11 w12 w13 w14 w15 w16 w17",
        .ocr_margin = 0.2,
        .ocr_distractor_sub = "",
        .nmt_quant_margin = 0.2,
        .nmt_alt_token = "",
    };
    try std.testing.expectError(
        error.SequenceTooLong,
        eval.fixtures.buildNmtCase(std.testing.allocator, "ko", long_bubble),
    );
}

test "inspectElf32 rejects overflow section-header table and shstrtab bounds cleanly" {
    var bad_elf: [128]u8 = @splat(0);
    @memcpy(bad_elf[0..4], "\x7fELF");
    bad_elf[4] = 1; // ELFCLASS32
    bad_elf[5] = 1; // ELFDATA2LSB
    // Overflow e_shoff + e_shnum * e_shentsize
    std.mem.writeInt(u32, bad_elf[32..36], 0xFFFF_FFF0, .little);
    std.mem.writeInt(u16, bad_elf[46..48], 40, .little);
    std.mem.writeInt(u16, bad_elf[48..50], 1, .little);
    std.mem.writeInt(u16, bad_elf[50..52], 0, .little);
    try std.testing.expectError(error.InvalidElf, eval.bench.inspectElf32(&bad_elf));

    // Valid shdr table at offset 52, but shstrtab offset + size overflows u32 / exceeds file.
    std.mem.writeInt(u32, bad_elf[32..36], 52, .little);
    std.mem.writeInt(u32, bad_elf[52 + 16 ..][0..4], 0xFFFF_FFF0, .little);
    std.mem.writeInt(u32, bad_elf[52 + 20 ..][0..4], 0x40, .little);
    try std.testing.expectError(error.InvalidElf, eval.bench.inspectElf32(&bad_elf));
}

test "BleuAccum penalizes extra hypothesis n-grams when ref is shorter than n and bench escapes JSON part" {
    const score = try eval.metrics.computeBleu4(std.testing.allocator, "hello extra words here", "hello");
    // Unigram precision is 1/4, and bigrams/trigrams/4-grams must contribute rather than being ignored!
    try std.testing.expect(score < 45.0);

    var rep = eval.bench.EmuReportSummary{};
    const bad_part = "ra8\"d2\\test";
    @memcpy(rep.part_name_buf[0..bad_part.len], bad_part);
    rep.part_name_len = bad_part.len;
    var buf: [512]u8 = undefined;
    var w = std.Io.Writer.fixed(&buf);
    try eval.bench.writeJsonField(.{ .emu_report = rep }, &w);
    try std.testing.expect(std.mem.indexOf(u8, w.buffered(), "\"part\":\"ra8\\\"d2\\\\test\"") != null);
}
