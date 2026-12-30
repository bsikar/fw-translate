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

    // Glossary TSV with > glossary.max_entries (257 entries) rejected atomically before dst writes.
    var big_tsv: [4096]u8 = undefined;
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
    var wire_big: [6144]u8 = undefined;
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

test "marian_ops layerNorm guards f32 variance overflow and NaN inputs; reluInPlace sanitizes NaN" {
    var bytes_read: u64 = 0;
    const gamma = [_]f32{ 1.0, 1.0, 1.0, 1.0 };
    const beta = [_]f32{ 0.5, -0.5, 0.25, -0.25 };

    // Extreme finite magnitude |v - mean| > 1.84e19 overflows f32 variance unless computed in f64 (RA8FW-2131).
    var huge = [_]f32{ 1.0e20, -1.0e20, 1.0e20, -1.0e20 };
    marian_ops.layerNorm(&huge, &gamma, &beta, 1.0e-5, &bytes_read);
    for (huge) |v| {
        try std.testing.expect(std.math.isFinite(v));
    }
    try std.testing.expectApproxEqAbs(@as(f32, 1.5), huge[0], 1e-3);
    try std.testing.expectApproxEqAbs(@as(f32, -1.5), huge[1], 1e-3);

    // Upstream NaN must never poison the entire vector with +Inf or NaN.
    var poisoned = [_]f32{ std.math.nan(f32), 2.0, 4.0, 6.0 };
    marian_ops.layerNorm(&poisoned, &gamma, &beta, 1.0e-5, &bytes_read);
    for (poisoned) |v| {
        try std.testing.expect(std.math.isFinite(v));
    }

    var r = [_]f32{ std.math.nan(f32), -std.math.inf(f32), std.math.inf(f32), -1.0, 3.0 };
    marian_ops.reluInPlace(&r);
    try std.testing.expectEqual(@as(f32, 0.0), r[0]);
    try std.testing.expectEqual(@as(f32, 0.0), r[1]);
    try std.testing.expect(std.math.isFinite(r[2]) and r[2] > 0.0);
    try std.testing.expectEqual(@as(f32, 0.0), r[3]);
    try std.testing.expectEqual(@as(f32, 3.0), r[4]);
}

test "marian_ops scaledMatmulAcc avoids +inf * 0.0 NaN on extreme scales (RA8FW-2133)" {
    const z = marian_ops.scaledMatmulAcc(0.25, 1.0e25, 1.0e25, 0);
    try std.testing.expect(std.math.isFinite(z));
    try std.testing.expectApproxEqAbs(@as(f32, 0.25), z, 1e-6);

    const pos = marian_ops.scaledMatmulAcc(0.0, 1.0e25, 1.0e25, 5);
    try std.testing.expect(std.math.isFinite(pos));
    try std.testing.expectEqual(std.math.floatMax(f32), pos);
}

test "marian_batch_step advanceBeamSlot rejects NaN/+Inf logits and preserves EOS early stopping (RA8FW-2132)" {
    const cont = fw.marian_container;
    const bp = fw.marian_batch_plan;
    const bstep = fw.marian_batch_step;

    var mem_logits = [_]f32{ std.math.nan(f32), 1.0, 5.0, std.math.nan(f32) };
    var beam_hist: [16]u32 = @splat(0);
    var hist_scratch: [16]u32 = @splat(0);
    var finished_toks: [16]u32 = @splat(0);
    var dummy_f32: [4]f32 = @splat(0);
    var dummy_i32: [4]i32 = @splat(0);
    var dummy_u32: [4]u32 = @splat(0);
    var dummy_i8: [4]i8 = @splat(0);
    var dummy_u8: [4]u8 = @splat(0);
    var dummy_slots: [1]bp.SlotState = .{.{}};
    var dummy_lanes: [2]bp.LaneRef = @splat(.{ .slot = 0, .beam = 0 });

    const plan = bp.BatchPlan{
        .batch_size = 1,
        .beam_k = 2,
        .max_lanes = 2,
        .max_src = 4,
        .max_tgt = 4,
        .d_model = 4,
        .d_ff = 4,
        .max_dim = 4,
        .num_enc = 1,
        .num_dec = 1,
        .is_ssru = false,
        .vocab_size = 4,
        .use_shortlist = false,
        .max_sl_cap = 0,
        .cand_cap = 4,
        .enc_seq_elems = 4,
        .cross_slot_elems = 4,
        .self_lane_elems = 4,
        .ssru_lane_elems = 0,
        .ssru_scratch_elems = 0,
        .total_f32 = 4,
        .total_u32 = 4,
        .total_i32 = 1,
        .total_i8 = 4,
        .total_u8 = 4,
        .total_bytes = 64,
    };
    const mem = bp.BatchMem{
        .enc_x = &dummy_f32,
        .enc_sub = &dummy_f32,
        .enc_k = &dummy_f32,
        .enc_v = &dummy_f32,
        .cross_k = &dummy_f32,
        .cross_v = &dummy_f32,
        .self_k = &dummy_f32,
        .self_v = &dummy_f32,
        .ssru_cell = &dummy_f32,
        .ssru_scratch = &dummy_f32,
        .bat_x = &dummy_f32,
        .bat_in = &dummy_f32,
        .bat_q = &dummy_f32,
        .bat_kv_k = &dummy_f32,
        .bat_kv_v = &dummy_f32,
        .bat_ctx = &dummy_f32,
        .bat_out = &dummy_f32,
        .bat_ffn = &dummy_f32,
        .bat_scales = &dummy_f32,
        .f32_tmp_a = &dummy_f32,
        .f32_tmp_b = &dummy_f32,
        .attn_scores = &dummy_f32,
        .beam_logits = &mem_logits,
        .best_scores = &dummy_f32,
        .bat_zp_corrs = &dummy_i32,
        .shortlist_ids = &dummy_u32,
        .beam_hist = &beam_hist,
        .hist_scratch = &hist_scratch,
        .finished_toks = &finished_toks,
        .best_toks = &dummy_u32,
        .q_tmp_batch = &dummy_i8,
        .kv_parent = &dummy_u8,
        .trace_buf = &dummy_u8,
        .has_best = &dummy_u8,
        .slots = &dummy_slots,
        .lanes = &dummy_lanes,
    };
    const hdr = cont.MarianHeader{
        .total_bytes = 0,
        .meta_crc32 = 0,
        .payload_crc32 = 0,
        .vocab_size = 4,
        .unk_id = 0,
        .bos_id = 1,
        .eos_id = 2,
        .pad_id = 3,
        .vocab_off = 0,
        .vocab_bytes = 0,
        .shortlist_off = 0,
        .shortlist_bytes = 0,
        .ln_eps = 1e-5,
        .version = 1,
        .model_flags = 0,
        .d_model = 4,
        .d_ff = 4,
        .max_seq = 4,
        .nmt_model = 1,
        .num_heads = 1,
        .num_enc_layers = 1,
        .num_dec_layers = 1,
        .reserved = .{ 0, 0, 0, 0, 0, 0 },
    };
    var slot = bp.SlotState{
        .active = true,
        .job_idx = 0,
        .src_len = 1,
        .tgt_limit = 4,
        .dec_pos = 0,
        .alive_beams = 1,
    };
    const adv = bstep.advanceBeamSlot(hdr, plan, &mem, 0, &slot, 0, 4);
    try std.testing.expect(adv.done);
    try std.testing.expect(adv.stopped_eos);
    try std.testing.expectEqual(@as(u32, 2), finished_toks[0]);
}

test "glossary rejects embedded CR and supports raised 256-entry capacity and JP/ZH honorifics (RA8FW-2140, RA8FW-2440)" {
    try std.testing.expectError(error.InvalidArg, glossary.GlossaryView.open("abc\rdef\txyz\n"));

    var tbl = glossary.GlossaryTable{};
    tbl.reset(.japanese, 1);
    try tbl.upsert("\xe5\xa4\xaa\xe9\x83\x8e", "Taro");
    var masked_buf: [128]u8 = undefined;
    var restored_buf: [128]u8 = undefined;
    const m = try tbl.maskText("\xe5\xa4\xaa\xe9\x83\x8e\xe5\x90\x9b\xe3\x81\xa8\xe5\xa4\xaa\xe9\x83\x8e\xe6\xae\xbf\xe3\x81\xa8\xe5\xa4\xaa\xe9\x83\x8e\xe6\xb0\x8f", &masked_buf);
    try std.testing.expectEqual(@as(usize, 3), m.plan.count);
    const rlen = try tbl.restoreText(&m.plan, masked_buf[0..m.masked_len], &restored_buf);
    try std.testing.expectEqualStrings("Taro-kun\xe3\x81\xa8Taro-dono\xe3\x81\xa8Taro-shi", restored_buf[0..rlen]);

    var zh_tbl = glossary.GlossaryTable{};
    zh_tbl.reset(.chinese, 1);
    try zh_tbl.upsert("\xe6\x9d\x8e\xe7\x99\xbd", "Li Bai");
    const mz = try zh_tbl.maskText("\xe6\x9d\x8e\xe7\x99\xbd\xe5\xb8\x88\xe5\x85\x84\xe5\x92\x8c\xe6\x9d\x8e\xe7\x99\xbd\xe5\x89\x8d\xe8\xbe\x88", &masked_buf);
    try std.testing.expectEqual(@as(usize, 2), mz.plan.count);
    const rz = try zh_tbl.restoreText(&mz.plan, masked_buf[0..mz.masked_len], &restored_buf);
    try std.testing.expectEqualStrings("Li Bai-shixiong\xe5\x92\x8cLi Bai-qianbei", restored_buf[0..rz]);
}

test "detector_post u64 score_sum avoids saturation on large components and tiles u32 webtoon heights (RA8FW-2137, 2438, 2439)" {
    var tiles: [16]det.TileRect = undefined;
    const n_tiles = try det.planVerticalTiles(800, 70000, 12000, 200, &tiles);
    try std.testing.expect(n_tiles >= 6);
    try std.testing.expectEqual(@as(u32, 70000), tiles[n_tiles - 1].y + tiles[n_tiles - 1].h);

    const raw_b = [_]det.TiledDetBubble{
        .{ .x = 100, .y = 66000, .w = 200, .h = 100, .confidence_bps = 8000 },
        .{ .x = 105, .y = 66005, .w = 200, .h = 100, .confidence_bps = 9500 },
    };
    var merged: [4]det.TiledDetBubble = undefined;
    const kept = try det.mergeTiledBubblesNms(&raw_b, 5000, &merged);
    try std.testing.expectEqual(@as(usize, 1), kept);
    try std.testing.expectEqual(@as(u16, 9500), merged[0].confidence_bps);

    try std.testing.expectEqual(
        fw.ocr_preprocess.Rotation.none,
        fw.ocr_preprocess.suggestRotationForLine(.horizontal),
    );
    try std.testing.expectEqual(
        fw.ocr_preprocess.Rotation.ccw_90,
        fw.ocr_preprocess.suggestRotationForLine(.vertical_rl),
    );
}

test "lang parseLanguageTag and nmtModelForPair cover extended reader language pairs (RA8FW-2552)" {
    const lang_mod = fw.lang;
    try std.testing.expectEqual(sidecar.Language.chinese_trad, lang_mod.parseLanguageTag("zh-Hant"));
    try std.testing.expectEqual(sidecar.Language.chinese_trad, lang_mod.parseLanguageTag("zh_TW"));
    try std.testing.expectEqual(sidecar.Language.spanish, lang_mod.parseLanguageTag("es-MX"));
    try std.testing.expectEqual(sidecar.Language.french, lang_mod.parseLanguageTag("fr"));
    try std.testing.expectEqual(sidecar.Language.german, lang_mod.parseLanguageTag("de-DE"));
    try std.testing.expectEqual(lang_mod.NmtModel.es_en, lang_mod.nmtModelForPair(.spanish, .english));
    try std.testing.expectEqual(lang_mod.NmtModel.en_ja, lang_mod.nmtModelForPair(.english, .japanese));
}

test "detector_post u64 CompAccum.score_sum does not saturate above u32 max on 700x700 component (RA8FW-2137)" {
    const w: u16 = 700;
    const h: u16 = 700;
    const n: usize = @as(usize, w) * @as(usize, h);
    const prob = try std.testing.allocator.alloc(i8, n);
    defer std.testing.allocator.free(prob);
    // 700x700 = 490,000 px at p_bps = 10,000 => sum = 4.9e9 > maxInt(u32) (4.29e9).
    @memset(prob, 127);

    const work_bytes = try det.minWorkBytes(w, det.max_comps);
    const work = try std.testing.allocator.alloc(u8, work_bytes);
    defer std.testing.allocator.free(work);

    var lines: [8]det.DetLine = undefined;
    var bubbles: [8]det.DetBubble = undefined;
    const cfg = det.DetCfg{
        .map_width = w,
        .map_height = h,
        .page_width = w,
        .page_height = h,
        .flags = 0,
    };
    const res = try det.postProcessI8(prob, 1.0 / 127.0, 0, null, 0.0, 0, cfg, work, &lines, &bubbles);
    try std.testing.expectEqual(@as(u16, 1), res.bubble_count);
    try std.testing.expectEqual(@as(u16, 10_000), bubbles[0].confidence_bps);
}

test "marian TmntStreamView paged row reader matches in-memory matVecI8 and verifies payload CRC (RA8FW-2506)" {
    const SliceReader = struct {
        data: []const u8,
        fn readAt(ctx: *anyopaque, offset: u64, dst: []u8) fw.TranslateError!usize {
            const self: *const @This() = @ptrCast(@alignCast(ctx));
            const off: usize = std.math.cast(usize, offset) orelse return error.InvalidSize;
            if (off > self.data.len or dst.len > self.data.len - off) return error.InvalidSize;
            @memcpy(dst, self.data[off .. off + dst.len]);
            return dst.len;
        }
    };

    const marian = fw.marian;
    const opts = marian_cont.WriteOpts{
        .nmt_model = 1,
        .model_flags = marian_cont.flag_tied_embed,
        .num_heads = 1,
        .num_enc_layers = 1,
        .num_dec_layers = 1,
        .d_model = 4,
        .d_ff = 4,
        .max_seq_len = 4,
        .vocab_size = 4,
        .unk_id = 0,
        .bos_id = 1,
        .eos_id = 2,
        .pad_id = 3,
        .ln_eps = 1e-5,
    };
    const n_slots = marian_cont.expectedTensorCount(opts.num_enc_layers, opts.num_dec_layers);
    const specs = try std.testing.allocator.alloc(marian_cont.TensorInput, n_slots);
    defer std.testing.allocator.free(specs);
    var f32_ones = [_]f32{ 1, 1, 1, 1 };
    var f32_zeros = [_]f32{ 0, 0, 0, 0 };
    var w_4x4 = [_]i8{
        10,  -20, 30,  -40,
        -5,  15,  25,  35,
        40,  10,  -10, 5,
        -30, 20,  -15, 45,
    };
    for (specs) |*s| s.* = .{ .dtype = .none };
    specs[0] = .{ .dtype = .i8, .rows = 4, .cols = 4, .scale = 0.05, .i8_data = &w_4x4 };
    specs[2] = .{ .dtype = .i8, .rows = 4, .cols = 4, .scale = 0.05, .i8_data = &w_4x4, .alias_slot = 0 };
    const enc_base = marian_cont.global_tensor_count;
    for ([_]usize{ 0, 2, 4, 6, 10, 12 }) |rel| {
        specs[enc_base + rel] = .{ .dtype = .i8, .rows = 4, .cols = 4, .scale = 0.05, .i8_data = &w_4x4 };
    }
    for ([_]usize{ 8, 14 }) |rel| {
        specs[enc_base + rel] = .{ .dtype = .f32, .rows = 4, .cols = 1, .scale = 1.0, .f32_data = &f32_ones };
        specs[enc_base + rel + 1] = .{ .dtype = .f32, .rows = 4, .cols = 1, .scale = 1.0, .f32_data = &f32_zeros };
    }
    const dec_base = enc_base + marian_cont.enc_layer_tensor_count;
    for ([_]usize{ 0, 2, 4, 6, 10, 12, 14, 16, 20, 22 }) |rel| {
        specs[dec_base + rel] = .{ .dtype = .i8, .rows = 4, .cols = 4, .scale = 0.05, .i8_data = &w_4x4 };
    }
    for ([_]usize{ 8, 18, 24 }) |rel| {
        specs[dec_base + rel] = .{ .dtype = .f32, .rows = 4, .cols = 1, .scale = 1.0, .f32_data = &f32_ones };
        specs[dec_base + rel + 1] = .{ .dtype = .f32, .rows = 4, .cols = 1, .scale = 1.0, .f32_data = &f32_zeros };
    }

    var buf: [4096]u8 = undefined;
    const written = try marian_cont.writeContainer(opts, specs, &buf);
    const view = try marian.TmntView.open(buf[0..written], marian.open_verify_payload);

    var sr_state = SliceReader{ .data = buf[0..written] };
    const reader = marian.StreamReader{ .ctx = &sr_state, .read_at = SliceReader.readAt, .total_bytes = written };
    const meta_need = try marian.TmntStreamView.requiredMetaBytes(opts.num_enc_layers, opts.num_dec_layers, opts.model_flags);
    const meta_buf = try std.testing.allocator.alloc(u8, meta_need);
    defer std.testing.allocator.free(meta_buf);
    const sview = try marian.TmntStreamView.open(reader, meta_buf);

    var crc_chunk: [128]u8 = undefined;
    try sview.verifyPayloadCrc(&crc_chunk);

    const x = [_]f32{ 0.5, -1.25, 0.75, 2.0 };
    var y_mem: [4]f32 = undefined;
    var y_stream: [4]f32 = undefined;
    var qx: [4]i8 = undefined;
    const d0 = try view.tensorAt(0);
    var mem_br: u64 = 0;
    marian_ops.matVecI8(&x, try view.i8Slice(d0), d0.rows, d0.cols, d0.scale, d0.zero_point, null, &qx, &y_mem, &mem_br);

    var row_chunk: [8]i8 = undefined; // holds only 2 rows at a time => forces 2 paged reads
    var io_tmp: [64]u8 = undefined;
    var bytes_read: u64 = 0;
    try marian.streamMatVecI8(sview, 0, null, &x, &qx, &row_chunk, &io_tmp, &y_stream, &bytes_read);
    try std.testing.expectEqual(@as(u64, 16), bytes_read);

    for (y_mem, y_stream) |a, b| {
        try std.testing.expectApproxEqAbs(a, b, 1e-6);
    }
}
