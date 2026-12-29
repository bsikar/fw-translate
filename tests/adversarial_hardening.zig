//! SPDX-License-Identifier: MIT
//! Copyright (c) 2026 Brighton Sikarskie
//!
//! Adversarial bounds-checking, overflow, malformed UTF-8, NaN/Inf/subnormal,
//! container-header, and deterministic PRNG fuzz regression tests for `fw_translate`.

const std = @import("std");
const fw = @import("fw_translate");
const crc32 = fw.crc32;
const sidecar = fw.sidecar;
const glossary = fw.glossary;
const overlay = fw.overlay;
const ctc = fw.ctc_decode;
const det = fw.detector_post;
const det_grp = fw.detector_group;
const ckpt = fw.chapter_checkpoint;
const job = fw.chapter_job;
const vocab = fw.vocab;
const tok = fw.tokenizer;
const marian_ops = fw.marian_ops;
const marian_cont = fw.marian_container;
const gfx = @import("test_surface.zig");

const util = fw.util;

fn validSidecarKey(lang_id: u8) sidecar.SidecarKey {
    return .{
        .chapter_hash = @splat(0x33),
        .detector_model_version = 1,
        .ocr_model_version = 2,
        .nmt_model_version = 3,
        .glossary_revision = 4,
        .source_lang = lang_id,
        .reserved = .{ 0, 0, 0 },
    };
}

fn restampTrn1Crc(buf: []u8) void {
    const sum = crc32.crc32WithZeroWindow(buf, 12, 4);
    util.writeU32(buf, 12, sum);
}

fn fnv1a32(data: []const u8) u32 {
    var digest: u32 = 0x811C_9DC5;
    for (data) |b| {
        digest = (digest ^ @as(u32, b)) *% 0x0100_0193;
    }
    return digest;
}

fn buildMinimalNpub(out: []u8, baked_off: u32, baked_len: u32, baked_flags: u32, cmd_len: u32) usize {
    const table_end: usize = ctc.npub_header_bytes + ctc.npub_region_desc_bytes;
    const weights_off: usize = table_end;
    const weights_len: usize = 4;
    const cmd_off: usize = weights_off + weights_len;
    const actual_cmd_len: usize = @max(@as(usize, cmd_len), 4);
    const total: usize = cmd_off + actual_cmd_len;

    @memset(out[0..total], 0);
    util.writeU32(out, ctc.npub_header_bytes + 0, 0);
    util.writeU32(out, ctc.npub_header_bytes + 4, baked_flags);
    util.writeU32(out, ctc.npub_header_bytes + 8, baked_len);
    util.writeU32(out, ctc.npub_header_bytes + 12, baked_off);
    @memcpy(out[weights_off .. weights_off + 4], &[_]u8{ 1, 2, 3, 4 });

    const digest = fnv1a32(out[ctc.npub_header_bytes..total]);
    util.writeU32(out, 0, ctc.npub_magic);
    util.writeU32(out, 4, ctc.npub_version);
    util.writeU32(out, 8, @intCast(total));
    util.writeU32(out, 12, 1);
    util.writeU32(out, 16, @intCast(cmd_off));
    util.writeU32(out, 20, cmd_len);
    util.writeU32(out, 24, 256);
    util.writeU32(out, 28, digest);
    return total;
}

test "crc32WithZeroWindow saturates zero_start + zero_len without overflow" {
    const data = "123456789";
    const expected = crc32.crc32(data);
    try std.testing.expectEqual(
        expected,
        crc32.crc32WithZeroWindow(data, std.math.maxInt(usize) - 2, 16),
    );
    try std.testing.expectEqual(
        crc32.crc32(&[_]u8{ 0, 0, 0, 0 }),
        crc32.crc32WithZeroWindow("abcd", 0, std.math.maxInt(usize)),
    );
}

test "in-progress TRN1 rejects non-zero english_text_off or first_line_break on untranslated bubbles" {
    const key = validSidecarKey(2);
    const pages = [_]sidecar.PageEntry{
        .{ .page_index = 0, .bubble_count = 1, .first_bubble = 0, .page_width = 400, .page_height = 600 },
    };
    const good_bubbles = [_]sidecar.BubbleRecord{
        .{
            .x = 10,
            .y = 10,
            .w = 80,
            .h = 40,
            .shape = 0,
            .text_orientation = 0,
            .corner_radius = 0,
            .reading_order = 0,
            .ocr_confidence_bps = 9000,
            .font_size_px = 0,
            .line_count = 0,
            .first_line_break = 0,
            .source_text_off = 0,
            .source_text_len = 4,
            .english_text_off = 0,
            .english_text_len = 0,
        },
    };

    var wire: [256]u8 = undefined;
    const len = try sidecar.writeInProgressSidecar(&key, .{
        .total_page_count = 2,
        .pages_translated_done = 0,
        .stage = 1,
        .meta_bits = 0,
        .checkpoint_seq = 1,
    }, &pages, &good_bubbles, &.{}, "src0", "tail", &wire);

    // Writer rejects non-zero english_text_off on untranslated page.
    var bad_bubbles = good_bubbles;
    bad_bubbles[0].english_text_off = 0xFFFF_FFFF;
    try std.testing.expectError(
        error.ValidationFailed,
        sidecar.writeInProgressSidecar(&key, .{
            .total_page_count = 2,
            .pages_translated_done = 0,
            .stage = 1,
            .meta_bits = 0,
            .checkpoint_seq = 1,
        }, &pages, &bad_bubbles, &.{}, "src0", "tail", &wire),
    );

    // Tampering english_text_off = 0xFFFF_FFFF with valid CRC must be rejected on open
    // instead of allowing SidecarView.englishText(0) to panic out-of-bounds.
    const bub_off = sidecar.header_bytes + sidecar.page_bytes;
    var tampered = wire;
    util.writeU32(&tampered, bub_off + 32, 0xFFFF_FFFF);
    restampTrn1Crc(tampered[0..len]);
    try std.testing.expectError(error.ValidationFailed, sidecar.SidecarView.open(tampered[0..len]));

    // Tampering first_line_break != 0 on untranslated bubble must also be rejected.
    var tampered_lb = wire;
    util.writeU32(&tampered_lb, bub_off + 20, 7);
    restampTrn1Crc(tampered_lb[0..len]);
    try std.testing.expectError(error.ValidationFailed, sidecar.SidecarView.open(tampered_lb[0..len]));
}

test "glossary rejects OOB SubstitutionPlan.serialize, #-prefixed source keys, and revision wrap-to-zero" {
    var bad_plan = glossary.SubstitutionPlan{ .count = glossary.max_plan_items + 1 };
    var plan_out: [512]u8 = undefined;
    try std.testing.expectError(error.InvalidArg, bad_plan.serialize(&plan_out));

    var tbl = glossary.GlossaryTable.init(.japanese, std.math.maxInt(u32));
    try std.testing.expectError(error.InvalidArg, tbl.upsert("#comment_like", "Val"));
    try std.testing.expectEqual(@as(u16, 0), tbl.entry_count);

    // Upsert from maxInt(u32) revision must skip 0 so checkpoint sidecar_key stays valid.
    try tbl.upsert("alpha", "Alpha");
    try std.testing.expectEqual(@as(u32, 1), tbl.revision);
    tbl.revision = std.math.maxInt(u32);
    try tbl.upsert("alpha", "Alpha2");
    try std.testing.expectEqual(@as(u32, 1), tbl.revision);
}

test "overlay fitText reports non-zero total_height when clipped at max_lines" {
    var surf = try gfx.Surface.init(std.testing.allocator, 120, 120, 0xFFFFFF);
    defer surf.deinit(std.testing.allocator);
    const paint = gfx.paintTable(gfx.Surface, &surf, &gfx.Capabilities.desktop_argb8888);
    const style = overlay.Style{ .line_gap = 2 };
    const tiny = overlay.BubbleSpec{ .x = 4, .y = 4, .w = 24, .h = 24, .shape = .rect };

    var long_text: [400]u8 = undefined;
    for (&long_text, 0..) |*ch, idx| {
        ch.* = if (idx % 2 == 0) 'W' else ' ';
    }
    var breaks: [overlay.max_lines]u16 = undefined;
    const fit = try overlay.fitText(&paint, tiny, style, &long_text, &breaks);
    try std.testing.expect((fit.fit_flags & overlay.fit_flag_clipped) != 0);
    try std.testing.expectEqual(@as(u16, overlay.max_lines), fit.line_count);
    try std.testing.expect(fit.total_height > 0);
    try std.testing.expectEqual(@as(u16, long_text.len), breaks[fit.line_count - 1]);
}

test "ctc embedCharsetInNpub rejects overflow offsets, invalid flags, unaligned cmd, and double-embed" {
    const glyphs = [_][]const u8{ "", "A", "B" };
    var tchr_wire: [128]u8 = undefined;
    const tchr_len = try ctc.writeCharset(.{ .ocr_model = .japanese, .blank_index = 0 }, &glyphs, &tchr_wire);

    // 1. Existing BAKED region with data_off = 0xFFFF_FFF8 must not panic on data_off + 16 overflow.
    var bad_off_npub: [128]u8 = undefined;
    const bad_off_len = buildMinimalNpub(&bad_off_npub, 0xFFFF_FFF8, 4, ctc.npub_rflag_baked, 12);
    var out: [512]u8 = @splat(0x5A);
    try std.testing.expectError(
        error.InvalidSize,
        ctc.embedCharsetInNpub(bad_off_npub[0..bad_off_len], tchr_wire[0..tchr_len], &out),
    );
    try std.testing.expectEqual(@as(u8, 0x5A), out[0]);

    // 2. Existing region with invalid flags (BAKED | ALIAS) rejected without modifying `out`.
    var bad_flag_npub: [128]u8 = undefined;
    const bad_flag_len = buildMinimalNpub(&bad_flag_npub, 48, 4, ctc.npub_rflag_baked | ctc.npub_rflag_alias, 12);
    try std.testing.expectError(
        error.ValidationFailed,
        ctc.embedCharsetInNpub(bad_flag_npub[0..bad_flag_len], tchr_wire[0..tchr_len], &out),
    );
    try std.testing.expectEqual(@as(u8, 0x5A), out[0]);

    // 3. Unaligned cmd_len rejected.
    var bad_cmd_npub: [128]u8 = undefined;
    const bad_cmd_len = buildMinimalNpub(&bad_cmd_npub, 48, 4, ctc.npub_rflag_baked, 6);
    try std.testing.expectError(
        error.ValidationFailed,
        ctc.embedCharsetInNpub(bad_cmd_npub[0..bad_cmd_len], tchr_wire[0..tchr_len], &out),
    );

    // 4. Double-embedding TCHR into an NPU1 that already has TCHR fails cleanly.
    var good_npub: [128]u8 = undefined;
    const good_len = buildMinimalNpub(&good_npub, 48, 4, ctc.npub_rflag_baked, 12);
    var merged: [512]u8 = undefined;
    const merged_len = try ctc.embedCharsetInNpub(good_npub[0..good_len], tchr_wire[0..tchr_len], &merged);
    var merged2: [768]u8 = undefined;
    try std.testing.expectError(
        error.ValidationFailed,
        ctc.embedCharsetInNpub(merged[0..merged_len], tchr_wire[0..tchr_len], &merged2),
    );
}

test "detector_group handles u16-boundary coordinates without integer overflow" {
    var boxes = [_]det_grp.CompBox{
        .{
            .x = 60_000,
            .y = 60_000,
            .w = 10_000,
            .h = 10_000,
            .conf_bps = 9000,
            .orient = .horizontal,
            .dropped = false,
            .group_root = 0,
            .contour_idx = null,
        },
    };
    const active = [_]u16{0};
    var bubbles: [2]det_grp.BubbleAccum = undefined;
    var dsu: [2]u16 = undefined;
    var root_to_bub: [2]u16 = undefined;
    const n_bub = det_grp.groupIntoBubbles(&boxes, &active, &.{}, 150, &bubbles, &dsu, &root_to_bub);
    try std.testing.expectEqual(@as(usize, 1), n_bub);
    try std.testing.expectEqual(@as(u32, 70_000), bubbles[0].x1);
    try std.testing.expectEqual(@as(u32, 70_000), bubbles[0].y1);

    var order_idx = [_]u16{0};
    var out_lines: [1]det.DetLine = undefined;
    var out_bubbles: [1]det.DetBubble = undefined;
    det_grp.sortAndMaterialize(
        det.DetLine,
        det.DetBubble,
        &boxes,
        &active,
        bubbles[0..1],
        &order_idx,
        true,
        &out_lines,
        &out_bubbles,
    );
    try std.testing.expectEqual(@as(u16, 10_000), out_bubbles[0].w);
    try std.testing.expectEqual(@as(u16, 10_000), out_bubbles[0].h);
}

test "chapter_checkpoint rejects bad corner_radius, inconsistent stage progress, and oversized glossary" {
    // Non-rounded_rect bubble with non-zero corner_radius rejected by validateOcrBubbles.
    const bad_ocr = [_]ckpt.OcrBubble{
        .{
            .x = 10,
            .y = 10,
            .w = 50,
            .h = 30,
            .shape = .rect,
            .text_orientation = .horizontal,
            .corner_radius = 8,
            .reading_order = 0,
            .ocr_confidence_bps = 9000,
            .source_off = 0,
            .source_len = 2,
        },
    };
    try std.testing.expectError(error.ValidationFailed, ckpt.validateOcrBubbles(&bad_ocr, "hi", 200, 200));

    // Inconsistent stage: commit_sidecar with only 1 of 3 pages OCRed must fail restoreCheckpoint.
    const spec = ckpt.ChapterSpec{
        .sidecar_key = validSidecarKey(2),
        .title_id = 7,
        .chapter_order = 1,
        .page_count = 3,
        .lang_hint = .japanese,
        .unread = true,
        .trigger = .mdl_download,
    };
    const pages = [_]sidecar.PageEntry{
        .{ .page_index = 0, .bubble_count = 0, .first_bubble = 0, .page_width = 400, .page_height = 600 },
    };
    var wire: [1024]u8 = undefined;
    const wire_len = try ckpt.serializeCheckpoint(.{
        .chapter = &spec,
        .stage = .commit_sidecar,
        .resolved_lang = .japanese,
        .checkpoint_seq = 2,
        .pages_ocr_done = 1,
        .pages_translated_done = 1,
        .pages = &pages,
        .bubbles = &.{},
        .line_breaks = &.{},
        .text_pool = "",
        .glossary_tsv = "",
    }, &wire);

    var out_pages: [4]sidecar.PageEntry = undefined;
    var out_bubbles: [4]sidecar.BubbleRecord = undefined;
    var out_breaks: [4]u16 = undefined;
    var out_pool: [64]u8 = undefined;
    var out_tsv: [ckpt.max_glossary_bytes]u8 = undefined;
    const dst = ckpt.RestoreTarget{
        .pages = &out_pages,
        .bubbles = &out_bubbles,
        .line_breaks = &out_breaks,
        .text_pool = &out_pool,
        .glossary_tsv = &out_tsv,
    };
    try std.testing.expectError(error.ValidationFailed, ckpt.restoreCheckpoint(wire[0..wire_len], dst));

    // Glossary TSV with > glossary.max_entries (65 entries) rejected atomically before dst writes.
    var big_tsv: [1024]u8 = undefined;
    var cursor: usize = 0;
    var k: usize = 0;
    while (k < glossary.max_entries + 1) : (k += 1) {
        const line = std.fmt.bufPrint(big_tsv[cursor..], "k{d}\tv{d}\n", .{ k, k }) catch unreachable;
        cursor += line.len;
    }
    const spec1 = ckpt.ChapterSpec{
        .sidecar_key = validSidecarKey(2),
        .title_id = 7,
        .chapter_order = 1,
        .page_count = 1,
        .lang_hint = .japanese,
        .unread = true,
        .trigger = .mdl_download,
    };
    var wire_big: [2048]u8 = undefined;
    const big_len = try ckpt.serializeCheckpoint(.{
        .chapter = &spec1,
        .stage = .translate_fit,
        .resolved_lang = .japanese,
        .checkpoint_seq = 2,
        .pages_ocr_done = 1,
        .pages_translated_done = 0,
        .pages = &pages,
        .bubbles = &.{},
        .line_breaks = &.{},
        .text_pool = "",
        .glossary_tsv = big_tsv[0..cursor],
    }, &wire_big);
    out_pages[0].page_width = 0xBEEF;
    try std.testing.expectError(error.InvalidSize, ckpt.restoreCheckpoint(wire_big[0..big_len], dst));
    try std.testing.expectEqual(@as(u16, 0xBEEF), out_pages[0].page_width);
}

test "marian_ops sqrtF32 handles subnormals accurately and softmaxInPlace guards NaN/+Inf" {
    const subnormals = [_]f32{ 1.0e-45, 1.0e-42, 1.0e-39, 1.1754942e-38 };
    for (subnormals) |x| {
        const got = marian_ops.sqrtF32(x);
        const want = @sqrt(x);
        const rel_err = @abs(got - want) / want;
        try std.testing.expect(std.math.isFinite(got));
        try std.testing.expect(rel_err < 1e-5);
    }

    // Leading NaN must not poison finite scores.
    var s_nan = [_]f32{ std.math.nan(f32), 0.0, 0.0 };
    marian_ops.softmaxInPlace(&s_nan);
    try std.testing.expectEqual(@as(f32, 0.0), s_nan[0]);
    try std.testing.expectApproxEqAbs(@as(f32, 0.5), s_nan[1], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 0.5), s_nan[2], 1e-5);

    // Multiple +inf entries distribute probability mass uniformly without producing NaN.
    var s_inf = [_]f32{ std.math.inf(f32), 1.0, std.math.inf(f32), -std.math.inf(f32) };
    marian_ops.softmaxInPlace(&s_inf);
    try std.testing.expectApproxEqAbs(@as(f32, 0.5), s_inf[0], 1e-5);
    try std.testing.expectEqual(@as(f32, 0.0), s_inf[1]);
    try std.testing.expectApproxEqAbs(@as(f32, 0.5), s_inf[2], 1e-5);
    try std.testing.expectEqual(@as(f32, 0.0), s_inf[3]);

    // All NaN / -inf clears cleanly to 0.0.
    var s_all_bad = [_]f32{ std.math.nan(f32), -std.math.inf(f32) };
    marian_ops.softmaxInPlace(&s_all_bad);
    try std.testing.expectEqual(@as(f32, 0.0), s_all_bad[0]);
    try std.testing.expectEqual(@as(f32, 0.0), s_all_bad[1]);
}

test "TmntView.open rejects non-zero vocab_off or shortlist_off with zero length" {
    const opts = marian_cont.WriteOpts{
        .nmt_model = 1,
        .num_heads = 1,
        .num_enc_layers = 1,
        .num_dec_layers = 1,
        .d_model = 4,
        .d_ff = 4,
        .max_seq_len = 4,
        .vocab_size = 4,
    };
    const slots = comptime marian_cont.expectedTensorCount(1, 1);
    var inputs: [slots]marian_cont.TensorInput = @splat(.{});
    const w4x4: [16]i8 = @splat(1);
    const ones4: [4]f32 = @splat(1.0);
    const zeros4: [4]f32 = @splat(0.0);
    inputs[0] = .{ .dtype = .i8, .rows = 4, .cols = 4, .scale = 0.1, .i8_data = &w4x4 };
    inputs[2] = .{ .dtype = .i8, .rows = 4, .cols = 4, .scale = 0.1, .i8_data = &w4x4 };
    for ([_]usize{ 8, 24, 34 }) |b| {
        for (0..4) |p| {
            inputs[b + p * 2] = .{ .dtype = .i8, .rows = 4, .cols = 4, .scale = 0.1, .i8_data = &w4x4 };
        }
        inputs[b + 8] = .{ .dtype = .f32, .rows = 4, .cols = 1, .f32_data = &ones4 };
        inputs[b + 9] = .{ .dtype = .f32, .rows = 4, .cols = 1, .f32_data = &zeros4 };
    }
    for ([_]usize{ 18, 44 }) |b| {
        inputs[b + 0] = .{ .dtype = .i8, .rows = 4, .cols = 4, .scale = 0.1, .i8_data = &w4x4 };
        inputs[b + 2] = .{ .dtype = .i8, .rows = 4, .cols = 4, .scale = 0.1, .i8_data = &w4x4 };
        inputs[b + 4] = .{ .dtype = .f32, .rows = 4, .cols = 1, .f32_data = &ones4 };
        inputs[b + 5] = .{ .dtype = .f32, .rows = 4, .cols = 1, .f32_data = &zeros4 };
    }

    var buf: [4096]u8 = undefined;
    const total = try marian_cont.writeContainer(opts, &inputs, &buf);
    const valid = try marian_cont.TmntView.open(buf[0..total], marian_cont.open_verify_payload);
    const dir_end = marian_cont.header_bytes + slots * marian_cont.tensor_desc_bytes;

    // Set vocab_off = total (non-zero) with vocab_bytes = 0, restamp meta_crc32 -> must fail!
    var bad_vocab_off = buf;
    util.writeU32(&bad_vocab_off, 56, @intCast(valid.weights_off + valid.weights_bytes));
    util.writeU32(&bad_vocab_off, 60, 0);
    util.writeU32(&bad_vocab_off, 12, crc32.crc32WithZeroWindow(bad_vocab_off[0..dir_end], 12, 4));
    try std.testing.expectError(error.ValidationFailed, marian_cont.TmntView.open(bad_vocab_off[0..total], 0));

    // Set shortlist_off != 0 with shortlist_bytes = 0, restamp meta_crc32 -> must fail!
    var bad_sl_off = buf;
    util.writeU32(&bad_sl_off, 64, @intCast(valid.weights_off + valid.weights_bytes));
    util.writeU32(&bad_sl_off, 68, 0);
    util.writeU32(&bad_sl_off, 12, crc32.crc32WithZeroWindow(bad_sl_off[0..dir_end], 12, 4));
    try std.testing.expectError(error.ValidationFailed, marian_cont.TmntView.open(bad_sl_off[0..total], 0));
}

test "deterministic PRNG fuzz across all container parsers, tokenizer, and glossary never panics" {
    var prng = std.Random.DefaultPrng.init(0xF00D_1586_CAFE_BABE);
    const rand = prng.random();

    // Build small valid TVOC for tokenizer encode/decode fuzzing.
    const pieces = [_]vocab.PieceInput{
        .{ .text = "<unk>", .score = 0.0, .kind = .unknown },
        .{ .text = "<s>", .score = 0.0, .kind = .control },
        .{ .text = "</s>", .score = 0.0, .kind = .control },
        .{ .text = "\xe2\x96\x81", .score = -1.0 },
        .{ .text = "a", .score = -1.5 },
        .{ .text = "ab", .score = -0.5 },
        .{ .text = "<0x00>", .score = -5.0, .kind = .byte },
        .{ .text = "<0xFF>", .score = -5.0, .kind = .byte },
    };
    var tvoc_wire: [1024]u8 = undefined;
    const tvoc_len = try tok.writeVocab(.{
        .model_type = .unigram,
        .flags = tok.default_flags | vocab.flag_byte_fallback | tok.flag_norm_fullwidth,
        .unk_id = 0,
        .bos_id = 1,
        .eos_id = 2,
    }, &pieces, &tvoc_wire);
    const tvoc_view = try tok.TvocView.open(tvoc_wire[0..tvoc_len]);

    var raw_buf: [256]u8 = undefined;
    var tok_work: [8192]u8 = undefined;
    var tok_ids: [256]u32 = undefined;
    var dec_buf: [512]u8 = undefined;

    for (0..250) |iter| {
        const len = rand.intRangeAtMost(usize, 0, raw_buf.len);
        const slice = raw_buf[0..len];
        rand.bytes(slice);

        // Stamp magic headers on alternating iterations to push past magic checks into header/CRC logic.
        if (len >= 16) {
            switch (iter % 5) {
                0 => {
                    util.writeU32(slice, 0, sidecar.magic);
                    util.writeU32(slice, 8, @intCast(len));
                    restampTrn1Crc(slice);
                },
                1 => {
                    util.writeU32(slice, 0, vocab.magic);
                    util.writeU32(slice, 8, @intCast(len));
                    util.writeU32(slice, 12, crc32.crc32WithZeroWindow(slice, 12, 4));
                },
                2 => {
                    util.writeU32(slice, 0, ctc.magic);
                    util.writeU32(slice, 8, @intCast(len));
                    util.writeU32(slice, 12, crc32.crc32WithZeroWindow(slice, 12, 4));
                },
                3 => {
                    util.writeU32(slice, 0, marian_cont.magic);
                    util.writeU32(slice, 8, @intCast(len));
                },
                else => {
                    util.writeU32(slice, 0, marian_cont.shortlist_magic);
                },
            }
        }

        if (sidecar.SidecarView.open(slice)) |v| {
            if (v.header.bubble_count > 0) {
                _ = v.sourceText(0) catch {};
                _ = v.englishText(0) catch {};
            }
        } else |_| {}

        _ = vocab.VocabContainer.open(slice) catch {};
        _ = ctc.CharsetView.open(slice) catch {};
        _ = ctc.CharsetView.openFromNpub(slice) catch {};
        _ = marian_cont.TmntView.open(slice, 0) catch {};
        _ = marian_cont.ShortlistView.parse(slice, 16) catch {};
        _ = glossary.GlossaryView.open(slice) catch {};
        _ = glossary.SubstitutionPlan.deserialize(slice) catch {};
        _ = fw.lang.selectLanguage(.unknown, slice) catch {};

        // Tokenizer encode on arbitrary (mostly malformed UTF-8) bytes must reject or succeed cleanly.
        if (tvoc_view.encode(slice[0..@min(len, 64)], tok.enc_add_eos, &tok_work, &tok_ids)) |n_ids| {
            _ = tvoc_view.decode(tok_ids[0..n_ids], &dec_buf) catch {};
        } else |_| {}
    }

    // Verify chapter_job stays healthy when workspace is reused after failed restore.
    const work_bytes = job.requiredWorkBytes();
    const work = try std.testing.allocator.alloc(u8, work_bytes);
    defer std.testing.allocator.free(work);
    try job.init(work, &.{});
    try std.testing.expectError(error.InvalidSize, job.restoreCheckpoint(work, "short"));
    const st = try job.getStatus(work);
    try std.testing.expectEqual(job.State.idle, st.state);
}

test "C3 sinusoidal position matches half_d - 1 formula and zeros odd trailing dim" {
    var out5: [5]f32 = @splat(99.0);
    var br: u64 = 0;
    marian_ops.embedZeroToken(3, null, 5, &out5, &br);
    // half_d = 2 -> log_inc = ln(10000) / (2 - 1) = ln(10000)
    // pair 0: angle = 3 * 1.0 -> sin(3), cos(3)
    // pair 1: angle = 3 / 10000.0 -> sin(3e-4), cos(3e-4)
    // odd trailing dim index 4 must be 0.0.
    try std.testing.expectApproxEqAbs(@sin(@as(f32, 3.0)), out5[0], 1e-4);
    try std.testing.expectApproxEqAbs(@sin(@as(f32, 3.0e-4)), out5[1], 1e-4);
    try std.testing.expectApproxEqAbs(@cos(@as(f32, 3.0)), out5[2], 1e-4);
    try std.testing.expectApproxEqAbs(@cos(@as(f32, 3.0e-4)), out5[3], 1e-4);
    try std.testing.expectEqual(@as(f32, 0.0), out5[4]);
}

test "C4 writeContainer zeros inter-tensor alignment padding deterministically" {
    const opts = marian_cont.WriteOpts{
        .nmt_model = 1,
        .num_heads = 1,
        .num_enc_layers = 1,
        .num_dec_layers = 1,
        .d_model = 3,
        .d_ff = 3,
        .max_seq_len = 4,
        .vocab_size = 5,
    };
    const slots = comptime marian_cont.expectedTensorCount(1, 1);
    var inputs: [slots]marian_cont.TensorInput = @splat(.{});
    const w5x3: [15]i8 = @splat(1); // 15 bytes -> 1 byte alignment pad!
    const w3x3: [9]i8 = @splat(1); // 9 bytes -> 3 bytes alignment pad!
    const ones3: [3]f32 = @splat(1.0);
    const zeros3: [3]f32 = @splat(0.0);
    inputs[0] = .{ .dtype = .i8, .rows = 5, .cols = 3, .scale = 0.1, .i8_data = &w5x3 };
    inputs[2] = .{ .dtype = .i8, .rows = 5, .cols = 3, .scale = 0.1, .i8_data = &w5x3 };
    for ([_]usize{ 8, 24, 34 }) |b| {
        for (0..4) |p| {
            inputs[b + p * 2] = .{ .dtype = .i8, .rows = 3, .cols = 3, .scale = 0.1, .i8_data = &w3x3 };
        }
        inputs[b + 8] = .{ .dtype = .f32, .rows = 3, .cols = 1, .f32_data = &ones3 };
        inputs[b + 9] = .{ .dtype = .f32, .rows = 3, .cols = 1, .f32_data = &zeros3 };
    }
    for ([_]usize{ 18, 44 }) |b| {
        inputs[b + 0] = .{ .dtype = .i8, .rows = 3, .cols = 3, .scale = 0.1, .i8_data = &w3x3 };
        inputs[b + 2] = .{ .dtype = .i8, .rows = 3, .cols = 3, .scale = 0.1, .i8_data = &w3x3 };
        inputs[b + 4] = .{ .dtype = .f32, .rows = 3, .cols = 1, .f32_data = &ones3 };
        inputs[b + 5] = .{ .dtype = .f32, .rows = 3, .cols = 1, .f32_data = &zeros3 };
    }

    var buf_a: [4096]u8 = @splat(0xAA);
    var buf_b: [4096]u8 = @splat(0x55);
    const len_a = try marian_cont.writeContainer(opts, &inputs, &buf_a);
    const len_b = try marian_cont.writeContainer(opts, &inputs, &buf_b);
    try std.testing.expectEqual(len_a, len_b);
    try std.testing.expectEqualSlices(u8, buf_a[0..len_a], buf_b[0..len_b]);
}

test "C5 detector_group 2-pass tier sort handles staggered 3-line overlap without cycles" {
    // A: y=[0..30], x=100; B: y=[20..50], x=50; C: y=[40..70], x=10.
    // A overlaps B (>=1/3), B overlaps C (>=1/3), A does NOT overlap C (classic 3-cycle trap!).
    var boxes = [_]det_grp.CompBox{
        .{ .x = 100, .y = 0, .w = 20, .h = 30, .conf_bps = 9000, .orient = .horizontal, .dropped = false, .group_root = 0, .contour_idx = null },
        .{ .x = 50, .y = 20, .w = 20, .h = 30, .conf_bps = 9000, .orient = .horizontal, .dropped = false, .group_root = 0, .contour_idx = null },
        .{ .x = 10, .y = 40, .w = 20, .h = 30, .conf_bps = 9000, .orient = .horizontal, .dropped = false, .group_root = 0, .contour_idx = null },
    };
    const active = [_]u16{ 0, 1, 2 };
    var bubbles = [_]det_grp.BubbleAccum{.{
        .parent = 0,
        .x = 10,
        .y = 0,
        .x1 = 120,
        .y1 = 70,
        .conf_sum = 27000,
        .line_count = 3,
        .vert_votes = 0,
        .horiz_votes = 3,
        .from_bubble_map = false,
        .first_line = 0,
        .reading_order = 0,
    }};
    var order_idx = [_]u16{0};
    var out_lines: [3]det.DetLine = undefined;
    var out_bubbles: [1]det.DetBubble = undefined;
    det_grp.sortAndMaterialize(det.DetLine, det.DetBubble, &boxes, &active, &bubbles, &order_idx, false, &out_lines, &out_bubbles);
    try std.testing.expectEqual(@as(u16, 3), out_bubbles[0].line_count);
    for (out_lines, 0..) |ln, i| {
        try std.testing.expectEqual(@as(u16, @intCast(i)), ln.order_in_bubble);
    }
}

test "M2 glossary rejects duplicate TSV keys, handles self-slice upsert, and passes hallucinated placeholders" {
    try std.testing.expectError(error.InvalidArg, glossary.GlossaryView.open("dup\tOne\ndup\tTwo\n"));

    var tbl = glossary.GlossaryTable.init(.japanese, 1);
    try tbl.upsert("alpha", "One");
    try tbl.upsert("beta", "Two");
    // Self-slice aliasing: source_utf8 and english_utf8 both borrow from tbl.pool!
    const src0 = try tbl.sourceAt(0);
    const eng1 = try tbl.englishAt(1);
    try tbl.upsert(src0, eng1);
    try std.testing.expectEqualStrings("Two", tbl.lookup("alpha").?);
    try std.testing.expectEqualStrings("Two", tbl.lookup("beta").?);

    // Hallucinated out-of-range __G05__ placeholder passes through literally instead of aborting.
    var mask_buf: [64]u8 = undefined;
    const masked = try tbl.maskText("alpha", &mask_buf);
    var rest_buf: [64]u8 = undefined;
    const rlen = try tbl.restoreText(&masked.plan, "__G00__ meets __G05__!", &rest_buf);
    try std.testing.expectEqualStrings("Two meets __G05__!", rest_buf[0..rlen]);
}

test "M3 overlay clamps left-bleed on center and right aligned overflowing lines" {
    const Capture = struct {
        min_x: i32 = std.math.maxInt(i32),
        fn fillRect(_: *anyopaque, _: i32, _: i32, _: i32, _: i32, _: u32) void {}
        fn textSize(_: *anyopaque, str: []const u8) overlay.TextExtent {
            return .{ .w = @intCast(str.len * 10), .h = 12 };
        }
        fn drawText(ctx: *anyopaque, x: i32, _: i32, _: []const u8, _: u32, _: u32) void {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            if (x < self.min_x) self.min_x = x;
        }
    };
    const vt = overlay.Paint.VTable{
        .fill_rect = Capture.fillRect,
        .text_size = Capture.textSize,
        .draw_text = Capture.drawText,
    };
    const spec = overlay.BubbleSpec{ .x = 20, .y = 10, .w = 40, .h = 40, .shape = .rect };
    const breaks = [_]u16{12};
    for ([_]overlay.Alignment{ .center, .right }) |al| {
        var cap = Capture{};
        const paint = overlay.Paint{ .ctx = &cap, .vtable = &vt };
        const style = overlay.Style{ .pad = 4, .alignment = al };
        const safe = try overlay.safeTextRect(spec, style);
        _ = try overlay.renderBubble(&paint, spec, style, 12, "SuperLongTxt", &breaks);
        try std.testing.expect(cap.min_x >= safe.x);
    }
}

test "M4 tokenizer strips leading space when add_dummy_prefix without escape_ws and handles extreme scores" {
    const pieces = [_]vocab.PieceInput{
        .{ .text = "<unk>", .score = 0.0, .kind = .unknown },
        .{ .text = " hi", .score = -3.0e38, .kind = .normal },
        .{ .text = "!", .score = -3.0e38, .kind = .normal },
    };
    var wire: [512]u8 = undefined;
    const tvoc_len = try tok.writeVocab(.{
        .model_type = .unigram,
        .flags = vocab.flag_add_dummy_prefix | vocab.flag_remove_extra_ws,
        .unk_id = 0,
    }, &pieces, &wire);
    const view = try tok.TvocView.open(wire[0..tvoc_len]);

    const work_len = try tok.minWorkBufBytes(16, .unigram);
    var work: [4096]u8 = undefined;
    try std.testing.expect(work_len <= work.len);
    var ids: [16]u32 = undefined;
    const n = try view.encode("hi!", 0, work[0..work_len], &ids);
    try std.testing.expectEqualSlices(u32, &.{ 1, 2 }, ids[0..n]);

    var out: [32]u8 = undefined;
    const dec_len = try view.decode(ids[0..n], &out);
    try std.testing.expectEqualStrings("hi!", out[0..dec_len]);
}
