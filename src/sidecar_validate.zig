//! SPDX-License-Identifier: MIT
//! Copyright (c) 2026 Brighton Sikarskie
//!
//! Internal validation routines for `TRN1` sidecar tables, boxes, reading-order
//! permutations, UTF-8 text spans, and line-break tables.

const std = @import("std");
const err_mod = @import("err.zig");
const sidecar = @import("sidecar.zig");
const util = @import("util.zig");

const Error = err_mod.TranslateError;
const PageEntry = sidecar.PageEntry;
const BubbleRecord = sidecar.BubbleRecord;
const BubbleInput = sidecar.BubbleInput;
const Sections = sidecar.Sections;
const Shape = sidecar.Shape;
const TextOrientation = sidecar.TextOrientation;
const max_page_bubbles = sidecar.max_page_bubbles;
const max_confidence_bps = sidecar.max_confidence_bps;
const bflag_glossary = sidecar.bflag_glossary;
const page_bytes = sidecar.page_bytes;
const bubble_bytes = sidecar.bubble_bytes;
const allZero = util.allZero;
const readU16Le = util.readU16Le;
const readU32Le = util.readU32Le;

pub fn readPageEntry(bytes: []const u8, table_off: usize, index: u16) PageEntry {
    const p = bytes[table_off + @as(usize, index) * page_bytes ..][0..page_bytes];
    return .{
        .page_index = readU16Le(p[0..2]),
        .bubble_count = readU16Le(p[2..4]),
        .first_bubble = readU32Le(p[4..8]),
        .page_width = readU16Le(p[8..10]),
        .page_height = readU16Le(p[10..12]),
    };
}

pub fn readBubbleRecord(bytes: []const u8, table_off: usize, index: u32) BubbleRecord {
    const r = bytes[table_off + @as(usize, index) * bubble_bytes ..][0..bubble_bytes];
    return .{
        .x = readU16Le(r[0..2]),
        .y = readU16Le(r[2..4]),
        .w = readU16Le(r[4..6]),
        .h = readU16Le(r[6..8]),
        .shape = r[8],
        .text_orientation = r[9],
        .corner_radius = readU16Le(r[10..12]),
        .reading_order = readU16Le(r[12..14]),
        .ocr_confidence_bps = readU16Le(r[14..16]),
        .font_size_px = readU16Le(r[16..18]),
        .line_count = readU16Le(r[18..20]),
        .first_line_break = readU32Le(r[20..24]),
        .source_text_off = readU32Le(r[24..28]),
        .source_text_len = readU32Le(r[28..32]),
        .english_text_off = readU32Le(r[32..36]),
        .english_text_len = readU32Le(r[36..40]),
        .bubble_flags = r[40],
        .reserved = .{ r[41], r[42], r[43] },
    };
}

pub fn validateInputPageAndBubbleOrder(pages: []const PageEntry, bubbles: []const BubbleInput) Error!void {
    var expected_bubble: u64 = 0;
    for (pages, 0..) |page, pi| {
        try validatePageHeader(page, pi);
        if (@as(u64, page.first_bubble) != expected_bubble) return Error.InvalidArg;
        if (expected_bubble > bubbles.len or page.bubble_count > bubbles.len - expected_bubble) return Error.InvalidArg;

        var seen: [16]u64 = @splat(0);
        var local: usize = 0;
        while (local < page.bubble_count) : (local += 1) {
            const b = bubbles[@as(usize, page.first_bubble) + local];
            if (b.line_breaks.len > std.math.maxInt(u16)) return Error.InvalidSize;
            try validateBoxAndFlags(
                b.x,
                b.y,
                b.w,
                b.h,
                page.page_width,
                page.page_height,
                @backingInt(b.shape),
                @backingInt(b.text_orientation),
                b.corner_radius,
                b.ocr_confidence_bps,
                b.font_size_px,
                b.bubble_flags,
                &.{ 0, 0, 0 },
                b.english_text.len,
            );
            try markReadingOrder(&seen, page.bubble_count, b.reading_order);
            try validateTextAndLineBreaks(b.source_text, b.english_text, b.line_breaks);
        }
        expected_bubble += page.bubble_count;
    }
    if (expected_bubble != bubbles.len) return Error.InvalidArg;
}

pub fn validateFlatTables(
    pages: []const PageEntry,
    translated_pages: u16,
    bubbles: []const BubbleRecord,
    line_breaks: []const u16,
    text_pool: []const u8,
) Error!void {
    var expected_bubble: u64 = 0;
    var expected_lb: u64 = 0;
    for (pages, 0..) |page, pi| {
        try validatePageHeader(page, pi);
        if (@as(u64, page.first_bubble) != expected_bubble) return Error.InvalidArg;
        if (expected_bubble > bubbles.len or page.bubble_count > bubbles.len - expected_bubble) return Error.InvalidArg;

        const is_translated = pi < translated_pages;
        var seen: [16]u64 = @splat(0);
        var local: usize = 0;
        while (local < page.bubble_count) : (local += 1) {
            const b = bubbles[@as(usize, page.first_bubble) + local];
            if (is_translated) {
                if (@as(u64, b.first_line_break) != expected_lb) return Error.InvalidArg;
                if (expected_lb > line_breaks.len or b.line_count > line_breaks.len - expected_lb) return Error.InvalidArg;
                try validateOneFlatBubble(page, b, line_breaks[@intCast(expected_lb)..][0..b.line_count], text_pool);
                expected_lb += b.line_count;
            } else {
                try validateUntranslatedBubble(page, b, text_pool);
            }
            try markReadingOrder(&seen, page.bubble_count, b.reading_order);
        }
        expected_bubble += page.bubble_count;
    }
    if (expected_bubble != bubbles.len or expected_lb != line_breaks.len) return Error.InvalidArg;
}

pub fn validateWireTables(
    bytes: []const u8,
    page_count: u16,
    translated_pages: u16,
    bubble_count: u32,
    line_break_count: u32,
    sections: Sections,
) Error!void {
    const text_pool = bytes[sections.text_pool_off..][0..sections.text_pool_bytes];
    var expected_bubble: u64 = 0;
    var expected_lb: u64 = 0;
    var pi: u16 = 0;
    while (pi < page_count) : (pi += 1) {
        const page = readPageEntry(bytes, sections.page_table_off, pi);
        try validatePageHeader(page, pi);
        if (@as(u64, page.first_bubble) != expected_bubble) return Error.InvalidArg;
        if (expected_bubble > bubble_count or page.bubble_count > bubble_count - expected_bubble) return Error.InvalidArg;

        const is_translated = pi < translated_pages;
        var seen: [16]u64 = @splat(0);
        var local: u16 = 0;
        while (local < page.bubble_count) : (local += 1) {
            const b = readBubbleRecord(bytes, sections.bubble_table_off, page.first_bubble + local);
            try validateBoxAndFlags(
                b.x,
                b.y,
                b.w,
                b.h,
                page.page_width,
                page.page_height,
                b.shape,
                b.text_orientation,
                b.corner_radius,
                b.ocr_confidence_bps,
                b.font_size_px,
                b.bubble_flags,
                &b.reserved,
                b.english_text_len,
            );
            try markReadingOrder(&seen, page.bubble_count, b.reading_order);

            const src = try sliceTextPool(text_pool, b.source_text_off, b.source_text_len);
            if (!std.unicode.utf8ValidateSlice(src)) return Error.InvalidArg;

            if (is_translated) {
                if (@as(u64, b.first_line_break) != expected_lb) return Error.InvalidArg;
                if (expected_lb > line_break_count or b.line_count > line_break_count - expected_lb) return Error.InvalidArg;
                const eng = try sliceTextPool(text_pool, b.english_text_off, b.english_text_len);
                if (!std.unicode.utf8ValidateSlice(eng)) return Error.InvalidArg;
                try validateWireLineBreaks(
                    bytes[sections.line_break_table_off..][@as(usize, b.first_line_break) * 2 ..][0 .. @as(usize, b.line_count) * 2],
                    b.line_count,
                    eng,
                );
                expected_lb += b.line_count;
            } else if (b.line_count != 0 or b.first_line_break != 0 or
                b.english_text_off != 0 or b.english_text_len != 0 or b.font_size_px != 0)
            {
                return Error.ValidationFailed;
            }
        }
        expected_bubble += page.bubble_count;
    }
    if (expected_bubble != bubble_count or expected_lb != line_break_count) return Error.InvalidArg;
}

fn validateOneFlatBubble(
    page: PageEntry,
    b: BubbleRecord,
    breaks: []const u16,
    text_pool: []const u8,
) Error!void {
    try validateBoxAndFlags(
        b.x,
        b.y,
        b.w,
        b.h,
        page.page_width,
        page.page_height,
        b.shape,
        b.text_orientation,
        b.corner_radius,
        b.ocr_confidence_bps,
        b.font_size_px,
        b.bubble_flags,
        &b.reserved,
        b.english_text_len,
    );
    const src = try sliceTextPool(text_pool, b.source_text_off, b.source_text_len);
    const eng = try sliceTextPool(text_pool, b.english_text_off, b.english_text_len);
    try validateTextAndLineBreaks(src, eng, breaks);
}

fn validateUntranslatedBubble(page: PageEntry, b: BubbleRecord, text_pool: []const u8) Error!void {
    try validateBoxAndFlags(
        b.x,
        b.y,
        b.w,
        b.h,
        page.page_width,
        page.page_height,
        b.shape,
        b.text_orientation,
        b.corner_radius,
        b.ocr_confidence_bps,
        b.font_size_px,
        b.bubble_flags,
        &b.reserved,
        b.english_text_len,
    );
    if (b.line_count != 0 or b.first_line_break != 0 or
        b.english_text_off != 0 or b.english_text_len != 0 or b.font_size_px != 0)
    {
        return Error.ValidationFailed;
    }
    const src = try sliceTextPool(text_pool, b.source_text_off, b.source_text_len);
    if (!std.unicode.utf8ValidateSlice(src)) return Error.InvalidArg;
}

fn validatePageHeader(page: PageEntry, expected_index: usize) Error!void {
    if (@as(usize, page.page_index) != expected_index) return Error.InvalidArg;
    if (page.bubble_count > max_page_bubbles) return Error.InvalidArg;
    if (page.page_width == 0 or page.page_height == 0) return Error.InvalidArg;
}

fn validateBoxAndFlags(
    x: u16,
    y: u16,
    w: u16,
    h: u16,
    page_w: u16,
    page_h: u16,
    shape_raw: u8,
    orient_raw: u8,
    corner_radius: u16,
    confidence_bps: u16,
    font_size_px: u16,
    bubble_flags: u8,
    reserved: *const [3]u8,
    english_text_len: usize,
) Error!void {
    if (w == 0 or h == 0) return Error.InvalidArg;
    if (@as(u32, x) + w > page_w or @as(u32, y) + h > page_h) return Error.InvalidArg;
    const shape = Shape.fromRaw(shape_raw) orelse return Error.InvalidArg;
    if (shape != .rounded_rect and corner_radius != 0) return Error.InvalidArg;
    if (TextOrientation.fromRaw(orient_raw) == null) return Error.InvalidArg;
    if (confidence_bps > max_confidence_bps) return Error.InvalidArg;
    if (english_text_len > 0 and font_size_px == 0) return Error.InvalidArg;
    if ((bubble_flags & ~sidecar.bflag_valid_mask) != 0) return Error.InvalidArg;
    if (!allZero(reserved)) return Error.InvalidArg;
}

fn markReadingOrder(seen: *[16]u64, page_bubbles: u16, reading_order: u16) Error!void {
    if (reading_order >= page_bubbles) return Error.InvalidArg;
    const word: usize = reading_order >> 6;
    const mask: u64 = @as(u64, 1) << @as(u6, @truncate(reading_order));
    if ((seen[word] & mask) != 0) return Error.InvalidArg;
    seen[word] |= mask;
}

fn sliceTextPool(text_pool: []const u8, off: u32, length: u32) Error![]const u8 {
    const end_u64 = @as(u64, off) + @as(u64, length);
    if (end_u64 > text_pool.len) return Error.InvalidSize;
    return text_pool[@intCast(off)..@intCast(end_u64)];
}

fn validateTextAndLineBreaks(src: []const u8, eng: []const u8, breaks: []const u16) Error!void {
    if (!std.unicode.utf8ValidateSlice(src) or !std.unicode.utf8ValidateSlice(eng)) {
        return Error.InvalidArg;
    }
    if (eng.len == 0) {
        if (breaks.len != 0) return Error.InvalidArg;
        return;
    }
    if (eng.len > std.math.maxInt(u16)) return Error.InvalidSize;
    if (breaks.len == 0) return Error.InvalidArg;
    var prev: u16 = 0;
    for (breaks) |cur| {
        if (cur <= prev or cur > eng.len) return Error.InvalidArg;
        if (cur < eng.len and (eng[cur] & 0xC0) == 0x80) return Error.InvalidArg;
        prev = cur;
    }
    if (prev != eng.len) return Error.InvalidArg;
}

fn validateWireLineBreaks(raw_breaks: []const u8, count: u16, eng: []const u8) Error!void {
    if (eng.len == 0) {
        if (count != 0) return Error.InvalidArg;
        return;
    }
    if (eng.len > std.math.maxInt(u16)) return Error.InvalidSize;
    if (count == 0) return Error.InvalidArg;
    var prev: u16 = 0;
    var i: usize = 0;
    while (i < count) : (i += 1) {
        const cur = readU16Le(raw_breaks[i * 2 ..][0..2]);
        if (cur <= prev or cur > eng.len) return Error.InvalidArg;
        if (cur < eng.len and (eng[cur] & 0xC0) == 0x80) return Error.InvalidArg;
        prev = cur;
    }
    if (prev != eng.len) return Error.InvalidArg;
}
