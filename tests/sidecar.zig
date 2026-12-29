//! SPDX-License-Identifier: MIT
//! Copyright (c) 2026 Brighton Sikarskie
//!
//! Host unit tests for `fw_translate.sidecar`.

const std = @import("std");
const test_sut = @import("fw_translate").sidecar;

fn testKey(lang: test_sut.Language) test_sut.SidecarKey {
    var key = test_sut.SidecarKey{
        .chapter_hash = undefined,
        .detector_model_version = 1,
        .ocr_model_version = 2,
        .nmt_model_version = 3,
        .glossary_revision = 4,
        .source_lang = @backingInt(lang),
        .reserved = .{ 0, 0, 0 },
    };
    for (&key.chapter_hash, 0..) |*slot, i| {
        slot.* = @intCast(i + 1);
    }
    return key;
}

test "worked example round-trips through writeSidecarFromInputs and SidecarView" {
    const key = testKey(.korean);
    const pages = [_]test_sut.PageEntry{
        .{ .page_index = 0, .bubble_count = 1, .first_bubble = 0, .page_width = 800, .page_height = 1200 },
    };
    const breaks = [_]u16{ 3, 8 };
    const bubbles = [_]test_sut.BubbleInput{
        .{
            .x = 20,
            .y = 40,
            .w = 200,
            .h = 80,
            .shape = .rounded_rect,
            .text_orientation = .horizontal,
            .corner_radius = 12,
            .reading_order = 0,
            .ocr_confidence_bps = 9450,
            .font_size_px = 20,
            .bubble_flags = test_sut.bflag_glossary,
            .line_breaks = &breaks,
            .source_text = "hello_ko",
            .english_text = "Hi there",
        },
    };

    const need = try test_sut.requiredBytesForInputs(&pages, &bubbles);
    try std.testing.expectEqual(@as(usize, 172), need);

    var buf: [256]u8 = undefined;
    const written = try test_sut.writeSidecarFromInputs(&key, &pages, &bubbles, &buf);
    try std.testing.expectEqual(@as(usize, 172), written);
    try std.testing.expectEqualSlices(u8, "TRN1", buf[0..4]);

    const view = try test_sut.SidecarView.open(buf[0..written]);
    try std.testing.expect(!view.isInProgress());
    try std.testing.expectEqual(@as(u32, 172), view.header.total_bytes);
    try std.testing.expectEqual(@as(u16, 1), view.header.page_count);
    try std.testing.expectEqual(@as(u32, 1), view.header.bubble_count);
    try std.testing.expectEqual(@as(u32, 2), view.header.line_break_count);
    try std.testing.expectEqual(@as(u32, 16), view.header.text_pool_bytes);
    try std.testing.expect(try view.matchesKey(&key));

    const p0 = try view.pageAt(0);
    try std.testing.expectEqual(@as(u16, 800), p0.page_width);
    try std.testing.expectEqual(@as(u16, 1200), p0.page_height);

    const b0 = try view.bubbleAt(0);
    try std.testing.expectEqual(@as(u16, 9450), b0.ocr_confidence_bps);
    try std.testing.expectEqual(@as(u16, 20), b0.font_size_px);
    try std.testing.expectEqual(@as(u8, test_sut.bflag_glossary), b0.bubble_flags);
    try std.testing.expectEqualStrings("hello_ko", try view.sourceText(0));
    try std.testing.expectEqualStrings("Hi there", try view.englishText(0));

    var out_breaks: [4]u16 = undefined;
    const got_breaks = try view.lineBreaks(0, &out_breaks);
    try std.testing.expectEqual(@as(u16, 2), got_breaks);
    try std.testing.expectEqualSlices(u16, &breaks, out_breaks[0..got_breaks]);
}

test "in-progress TRN1 checkpoint carries resume metadata, partial pages, and trailer" {
    const key = testKey(.japanese);
    const pages = [_]test_sut.PageEntry{
        .{ .page_index = 0, .bubble_count = 1, .first_bubble = 0, .page_width = 600, .page_height = 800 },
        .{ .page_index = 1, .bubble_count = 1, .first_bubble = 1, .page_width = 600, .page_height = 800 },
    };
    const pool = "src0Hi!src1";
    const breaks = [_]u16{3};
    const bubbles = [_]test_sut.BubbleRecord{
        .{
            .x = 10,
            .y = 10,
            .w = 100,
            .h = 40,
            .shape = 0,
            .text_orientation = 0,
            .corner_radius = 0,
            .reading_order = 0,
            .ocr_confidence_bps = 9200,
            .font_size_px = 16,
            .line_count = 1,
            .first_line_break = 0,
            .source_text_off = 0,
            .source_text_len = 4,
            .english_text_off = 4,
            .english_text_len = 3,
        },
        .{
            .x = 20,
            .y = 20,
            .w = 120,
            .h = 50,
            .shape = 0,
            .text_orientation = 0,
            .corner_radius = 0,
            .reading_order = 0,
            .ocr_confidence_bps = 9100,
            .font_size_px = 0,
            .line_count = 0,
            .first_line_break = 0,
            .source_text_off = 7,
            .source_text_len = 4,
            .english_text_off = 0,
            .english_text_len = 0,
        },
    };
    const trailer = "meta_tail";
    var buf: [512]u8 = undefined;
    const written = try test_sut.writeInProgressSidecar(&key, .{
        .total_page_count = 4,
        .pages_translated_done = 1,
        .stage = 3,
        .meta_bits = 0x12,
        .checkpoint_seq = 5,
    }, &pages, &bubbles, &breaks, pool, trailer, &buf);

    try std.testing.expectEqualSlices(u8, "TRN1", buf[0..4]);
    const view = try test_sut.SidecarView.open(buf[0..written]);
    try std.testing.expect(view.isInProgress());
    try std.testing.expectEqual(@as(u16, 2), view.header.page_count);
    try std.testing.expectEqual(@as(u16, 4), view.header.resume_meta.total_page_count);
    try std.testing.expectEqual(@as(u16, 1), view.header.resume_meta.pages_translated_done);
    try std.testing.expectEqual(@as(u8, 3), view.header.resume_meta.stage);
    try std.testing.expectEqual(@as(u32, 5), view.header.resume_meta.checkpoint_seq);
    try std.testing.expectEqualStrings("Hi!", try view.englishText(0));
    try std.testing.expectEqualStrings("src1", try view.sourceText(1));
    try std.testing.expectEqualStrings(trailer, view.resumeTrailer());
}

test "multi-page non-linear reading order, empty pages, and shared pool round-trip" {
    const key = testKey(.japanese);
    const pages = [_]test_sut.PageEntry{
        .{ .page_index = 0, .bubble_count = 2, .first_bubble = 0, .page_width = 1000, .page_height = 1400 },
        .{ .page_index = 1, .bubble_count = 0, .first_bubble = 2, .page_width = 1000, .page_height = 1400 },
        .{ .page_index = 2, .bubble_count = 1, .first_bubble = 2, .page_width = 900, .page_height = 1300 },
    };
    const pool = "SFX!";
    const breaks = [_]u16{ 2, 4 };
    const bubbles = [_]test_sut.BubbleRecord{
        .{
            .x = 500,
            .y = 20,
            .w = 120,
            .h = 300,
            .shape = @backingInt(test_sut.Shape.cloud),
            .text_orientation = @backingInt(test_sut.TextOrientation.vertical_rl),
            .corner_radius = 0,
            .reading_order = 1,
            .ocr_confidence_bps = 10000,
            .font_size_px = 18,
            .line_count = 2,
            .first_line_break = 0,
            .source_text_off = 0,
            .source_text_len = 4,
            .english_text_off = 0,
            .english_text_len = 4,
        },
        .{
            .x = 40,
            .y = 40,
            .w = 100,
            .h = 100,
            .shape = @backingInt(test_sut.Shape.ellipse),
            .text_orientation = @backingInt(test_sut.TextOrientation.vertical_lr),
            .corner_radius = 0,
            .reading_order = 0,
            .ocr_confidence_bps = 0,
            .font_size_px = 0,
            .line_count = 0,
            .first_line_break = 2,
            .source_text_off = 0,
            .source_text_len = 0,
            .english_text_off = 0,
            .english_text_len = 0,
        },
        .{
            .x = 10,
            .y = 10,
            .w = 200,
            .h = 80,
            .shape = @backingInt(test_sut.Shape.rect),
            .text_orientation = @backingInt(test_sut.TextOrientation.horizontal),
            .corner_radius = 0,
            .reading_order = 0,
            .ocr_confidence_bps = 8125,
            .font_size_px = 16,
            .line_count = 1,
            .first_line_break = 2,
            .source_text_off = 0,
            .source_text_len = 4,
            .english_text_off = 0,
            .english_text_len = 4,
        },
    };
    const all_breaks = [_]u16{ breaks[0], breaks[1], 4 };

    var buf: [512]u8 = undefined;
    const written = try test_sut.writeSidecar(&key, &pages, &bubbles, &all_breaks, pool, &buf);
    const view = try test_sut.SidecarView.open(buf[0..written]);

    try std.testing.expectEqual(@as(u16, 3), view.header.page_count);
    try std.testing.expectEqual(@as(u32, 3), view.header.bubble_count);
    try std.testing.expectEqualStrings("", try view.sourceText(1));
    try std.testing.expectEqualStrings("", try view.englishText(1));
    try std.testing.expectEqualStrings("SFX!", try view.englishText(2));
    try std.testing.expectError(error.OutOfRange, view.pageAt(3));
    try std.testing.expectError(error.OutOfRange, view.bubbleAt(3));
}

test "cache invalidation key detects hash, model versions, glossary, and language drift" {
    const key = testKey(.chinese);
    var buf: [128]u8 = undefined;
    const written = try test_sut.writeSidecar(&key, &.{}, &.{}, &.{}, "", &buf);
    const view = try test_sut.SidecarView.open(buf[0..written]);

    var key_hash = key;
    key_hash.chapter_hash[0] ^= 0xFF;
    try std.testing.expect(!try view.matchesKey(&key_hash));

    var key_det = key;
    key_det.detector_model_version += 1;
    try std.testing.expect(!try view.matchesKey(&key_det));

    var key_ocr = key;
    key_ocr.ocr_model_version += 1;
    try std.testing.expect(!try view.matchesKey(&key_ocr));

    var key_nmt = key;
    key_nmt.nmt_model_version += 1;
    try std.testing.expect(!try view.matchesKey(&key_nmt));

    var key_gloss = key;
    key_gloss.glossary_revision += 1;
    try std.testing.expect(!try view.matchesKey(&key_gloss));

    var key_lang = key;
    key_lang.source_lang = @backingInt(test_sut.Language.korean);
    try std.testing.expect(!try view.matchesKey(&key_lang));
}

test "reader rejects corrupt headers, CRC mismatch, UTF-8 boundary split, and bad tables" {
    const key = testKey(.korean);
    const pages = [_]test_sut.PageEntry{
        .{ .page_index = 0, .bubble_count = 1, .first_bubble = 0, .page_width = 400, .page_height = 600 },
    };
    const breaks = [_]u16{ 3, 4 };
    const bubbles = [_]test_sut.BubbleInput{
        .{
            .x = 0,
            .y = 0,
            .w = 100,
            .h = 50,
            .shape = .rect,
            .text_orientation = .horizontal,
            .reading_order = 0,
            .ocr_confidence_bps = 9000,
            .font_size_px = 14,
            .line_breaks = &breaks,
            .source_text = "src",
            .english_text = "a\xc3\xa9b",
        },
    };

    var buf: [256]u8 = undefined;
    const written = try test_sut.writeSidecarFromInputs(&key, &pages, &bubbles, &buf);

    try std.testing.expectError(error.InvalidSize, test_sut.SidecarView.open(buf[0 .. written - 1]));

    var bad_magic = buf;
    bad_magic[0] = 'X';
    try std.testing.expectError(error.InvalidArg, test_sut.SidecarView.open(bad_magic[0..written]));

    var bad_ver = buf;
    bad_ver[4] = 2;
    try std.testing.expectError(error.NotSupported, test_sut.SidecarView.open(bad_ver[0..written]));

    var bad_crc = buf;
    bad_crc[written - 1] ^= 0x01;
    try std.testing.expectError(error.CrcMismatch, test_sut.SidecarView.open(bad_crc[0..written]));

    const split_breaks = [_]u16{ 2, 4 };
    const split_bubbles = [_]test_sut.BubbleInput{
        .{
            .x = 0,
            .y = 0,
            .w = 100,
            .h = 50,
            .shape = .rect,
            .text_orientation = .horizontal,
            .reading_order = 0,
            .ocr_confidence_bps = 9000,
            .font_size_px = 14,
            .line_breaks = &split_breaks,
            .source_text = "src",
            .english_text = "a\xc3\xa9b",
        },
    };
    try std.testing.expectError(
        error.InvalidArg,
        test_sut.writeSidecarFromInputs(&key, &pages, &split_bubbles, &buf),
    );
}

test "writer preserves output buffer on capacity failure and rejects duplicate reading order" {
    const key = testKey(.korean);
    var tiny = [_]u8{ 0xAA, 0xBB, 0xCC, 0xDD };
    try std.testing.expectError(
        error.InvalidSize,
        test_sut.writeSidecar(&key, &.{}, &.{}, &.{}, "", &tiny),
    );
    try std.testing.expectEqualSlices(u8, &.{ 0xAA, 0xBB, 0xCC, 0xDD }, &tiny);

    const pages = [_]test_sut.PageEntry{
        .{ .page_index = 0, .bubble_count = 2, .first_bubble = 0, .page_width = 400, .page_height = 600 },
    };
    const breaks = [_]u16{2};
    const dup_bubbles = [_]test_sut.BubbleInput{
        .{
            .x = 0,
            .y = 0,
            .w = 50,
            .h = 50,
            .shape = .rect,
            .text_orientation = .horizontal,
            .reading_order = 0,
            .ocr_confidence_bps = 8000,
            .font_size_px = 12,
            .line_breaks = &breaks,
            .source_text = "s0",
            .english_text = "hi",
        },
        .{
            .x = 60,
            .y = 0,
            .w = 50,
            .h = 50,
            .shape = .rect,
            .text_orientation = .horizontal,
            .reading_order = 0,
            .ocr_confidence_bps = 8000,
            .font_size_px = 12,
            .line_breaks = &breaks,
            .source_text = "s1",
            .english_text = "yo",
        },
    };
    var buf: [512]u8 = undefined;
    @memset(&buf, 0x5A);
    try std.testing.expectError(
        error.InvalidArg,
        test_sut.writeSidecarFromInputs(&key, &pages, &dup_bubbles, &buf),
    );
    try std.testing.expectEqual(@as(u8, 0x5A), buf[0]);
}

test "requiredBytes catches u32 size overflow safely" {
    try std.testing.expectError(
        error.InvalidSize,
        test_sut.requiredBytes(1, 0x4000_0000, 0, 0),
    );
    try std.testing.expectEqual(
        @as(usize, 96),
        try test_sut.requiredBytes(0, 0, 0, 0),
    );
}
