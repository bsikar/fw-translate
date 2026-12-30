//! SPDX-License-Identifier: MIT
//! Copyright (c) 2026 Brighton Sikarskie
//!
//! Freestanding `TRN1` per-chapter translation sidecar reader and writer.
//! Supports both finalized chapter sidecars (`flags == 0`) and in-progress
//! resumable checkpoints (`flags & flag_in_progress != 0`). Performs zero
//! heap allocations, validates all section bounds, CRC-32, reading-order
//! permutations, line breaks, and UTF-8 spans before publishing.

const std = @import("std");
const crc32 = @import("crc32.zig");
const err_mod = @import("err.zig");
const validate = @import("sidecar_validate.zig");
const util = @import("util.zig");

pub const Error = err_mod.TranslateError;

pub const magic: u32 = 0x314E5254; // Little-endian "TRN1".
pub const version: u16 = 1;
pub const header_bytes: usize = 96;
pub const page_bytes: usize = 12;
pub const bubble_bytes: usize = 44;
pub const max_page_bubbles: u16 = 1024;
pub const max_confidence_bps: u16 = 10000;
pub const chapter_hash_bytes: usize = 32;
pub const bflag_glossary: u8 = 1 << 0;
/// 2-bit `RegionKind` packed in bits 1..2 of `BubbleRecord.bubble_flags`.
pub const bflag_region_kind_shift: u3 = 1;
pub const bflag_region_kind_mask: u8 = 0x06;
pub const bflag_valid_mask: u8 = bflag_glossary | bflag_region_kind_mask;

/// Semantic region class of a detected bubble/text box (2-bit wire encoding in `bubble_flags[2:1]`).
pub const RegionKind = enum(u2) {
    dialogue = 0,
    narration = 1,
    sfx = 2,
    sign = 3,

    pub fn fromFlags(bubble_flags: u8) RegionKind {
        return @fromBackingInt(@intCast(@as(u2, @truncate((bubble_flags & bflag_region_kind_mask) >> bflag_region_kind_shift))));
    }

    pub fn packIntoFlags(self: RegionKind, base_flags: u8) u8 {
        return (base_flags & ~bflag_region_kind_mask) | (@as(u8, @backingInt(self)) << bflag_region_kind_shift);
    }
};

/// Header flag indicating an in-progress resumable chapter checkpoint rather
/// than a finalized translation sidecar.
pub const flag_in_progress: u16 = 1 << 0;
pub const flag_valid_mask: u16 = flag_in_progress;

/// Translation source / target language identifier (wire-compatible with `TRN1` v1 `0..3` + extended pairs).
pub const Language = enum(u8) {
    unknown = 0,
    korean = 1,
    japanese = 2,
    chinese = 3,
    chinese_trad = 4,
    english = 5,
    spanish = 6,
    french = 7,
    german = 8,

    /// Decode a raw wire byte safely without panicking on unknown discriminants.
    pub fn fromRaw(raw: u8) ?Language {
        return switch (raw) {
            0 => .unknown,
            1 => .korean,
            2 => .japanese,
            3 => .chinese,
            4 => .chinese_trad,
            5 => .english,
            6 => .spanish,
            7 => .french,
            8 => .german,
            else => null,
        };
    }
};

/// Speech or narration bubble contour shape.
pub const Shape = enum(u8) {
    rect = 0,
    ellipse = 1,
    rounded_rect = 2,
    cloud = 3,

    /// Decode a raw wire byte safely without panicking on unknown discriminants.
    pub fn fromRaw(raw: u8) ?Shape {
        return switch (raw) {
            0 => .rect,
            1 => .ellipse,
            2 => .rounded_rect,
            3 => .cloud,
            else => null,
        };
    }
};

/// Source OCR text orientation.
pub const TextOrientation = enum(u8) {
    horizontal = 0,
    vertical_rl = 1,
    vertical_lr = 2,

    /// Decode a raw wire byte safely without panicking on unknown discriminants.
    pub fn fromRaw(raw: u8) ?TextOrientation {
        return switch (raw) {
            0 => .horizontal,
            1 => .vertical_rl,
            2 => .vertical_lr,
            else => null,
        };
    }
};

/// Cache invalidation key.
pub const SidecarKey = struct {
    chapter_hash: [chapter_hash_bytes]u8 = @splat(0),
    detector_model_version: u32 = 0,
    ocr_model_version: u32 = 0,
    nmt_model_version: u32 = 0,
    glossary_revision: u32 = 0,
    source_lang: u8 = 0,
    reserved: [3]u8 = .{ 0, 0, 0 },
};

/// Resume progress metadata carried in the `TRN1` header when `flag_in_progress` is set.
/// All fields must be zero in finalized (`flags == 0`) sidecars.
pub const ResumeMeta = struct {
    /// Total pages in the target chapter (`>= page_count` when in progress).
    total_page_count: u16 = 0,
    /// Number of leading pages `[0 .. pages_translated_done)` already translated and fitted
    /// (also the `next_page_index` to translate when resuming `translate_fit`).
    pages_translated_done: u16 = 0,
    /// Active job pipeline stage (`1..4`).
    stage: u8 = 0,
    /// Packed job hint bits (bits 0..1 = lang_hint, bits 2..3 = trigger, bit 4 = unread).
    meta_bits: u8 = 0,
    /// Monotonic checkpoint sequence number (`> 0` when in progress).
    checkpoint_seq: u32 = 0,
    /// Byte length of optional trailing resume metadata immediately after `text_pool`.
    trailer_bytes: u32 = 0,
};

/// Validated `TRN1` header view.
pub const SidecarHeader = struct {
    flags: u16 = 0,
    total_bytes: u32,
    file_crc32: u32,
    key: SidecarKey,
    page_count: u16,
    resume_meta: ResumeMeta = .{},
    bubble_count: u32,
    line_break_count: u32,
    text_pool_bytes: u32,
};

/// Per-page descriptor.
pub const PageEntry = struct {
    page_index: u16,
    bubble_count: u16,
    first_bubble: u32,
    page_width: u16,
    page_height: u16,
};

/// Per-bubble metadata record.
pub const BubbleRecord = struct {
    x: u16,
    y: u16,
    w: u16,
    h: u16,
    shape: u8,
    text_orientation: u8,
    corner_radius: u16,
    reading_order: u16,
    ocr_confidence_bps: u16,
    font_size_px: u16,
    line_count: u16,
    first_line_break: u32,
    source_text_off: u32,
    source_text_len: u32,
    english_text_off: u32,
    english_text_len: u32,
    bubble_flags: u8 = 0,
    reserved: [3]u8 = .{ 0, 0, 0 },
};

/// Rich Zig-native bubble descriptor used by `writeSidecarFromInputs`.
pub const BubbleInput = struct {
    x: u16,
    y: u16,
    w: u16,
    h: u16,
    shape: Shape,
    text_orientation: TextOrientation,
    corner_radius: u16 = 0,
    reading_order: u16,
    ocr_confidence_bps: u16,
    font_size_px: u16,
    bubble_flags: u8 = 0,
    line_breaks: []const u16,
    source_text: []const u8,
    english_text: []const u8,
};

/// Computed byte offsets of all variable sections in a `TRN1` container.
pub const Sections = struct {
    page_table_off: usize,
    bubble_table_off: usize,
    line_break_table_off: usize,
    text_pool_off: usize,
    text_pool_bytes: usize,
    trailer_off: usize,
    trailer_bytes: usize,
    total_bytes: usize,
};

/// Validated zero-allocation view over an immutable serialized `TRN1` buffer.
pub const SidecarView = struct {
    bytes: []const u8,
    header: SidecarHeader,
    sections: Sections,

    /// Validate every header field, whole-file CRC-32, tables, and UTF-8 spans.
    pub fn open(bytes: []const u8) Error!SidecarView {
        if (bytes.len < header_bytes) return Error.InvalidSize;
        if (readU32Le(bytes[0..4]) != magic) return Error.InvalidArg;
        if (readU16Le(bytes[4..6]) != version) return Error.NotSupported;

        const flags = readU16Le(bytes[6..8]);
        if ((flags & ~flag_valid_mask) != 0) return Error.NotSupported;

        const total_u32 = readU32Le(bytes[8..12]);
        if (@as(u64, total_u32) != @as(u64, bytes.len)) return Error.InvalidSize;

        const stored_crc = readU32Le(bytes[12..16]);
        if (crc32.crc32WithZeroWindow(bytes, 12, 4) != stored_crc) return Error.CrcMismatch;

        var key = SidecarKey{
            .chapter_hash = undefined,
            .detector_model_version = readU32Le(bytes[0x30..0x34]),
            .ocr_model_version = readU32Le(bytes[0x34..0x38]),
            .nmt_model_version = readU32Le(bytes[0x38..0x3C]),
            .glossary_revision = readU32Le(bytes[0x3C..0x40]),
            .source_lang = bytes[0x40],
            .reserved = .{ bytes[0x41], bytes[0x42], bytes[0x43] },
        };
        @memcpy(&key.chapter_hash, bytes[0x10..0x30]);
        try validateKey(&key);

        const page_count = readU16Le(bytes[0x44..0x46]);
        const bubble_count = readU32Le(bytes[0x48..0x4C]);
        const line_break_count = readU32Le(bytes[0x4C..0x50]);
        const text_pool_bytes = readU32Le(bytes[0x50..0x54]);

        var resume_meta = ResumeMeta{};
        const in_progress = (flags & flag_in_progress) != 0;
        if (in_progress) {
            resume_meta = .{
                .total_page_count = readU16Le(bytes[0x46..0x48]),
                .pages_translated_done = readU16Le(bytes[0x54..0x56]),
                .stage = bytes[0x56],
                .meta_bits = bytes[0x57],
                .checkpoint_seq = readU32Le(bytes[0x58..0x5C]),
                .trailer_bytes = readU32Le(bytes[0x5C..0x60]),
            };
            try validateResumeMeta(resume_meta, page_count);
        } else {
            if (readU16Le(bytes[0x46..0x48]) != 0) return Error.InvalidArg;
            if (!allZero(bytes[0x54..0x60])) return Error.InvalidArg;
        }

        const sections = try computeSectionsWithTrailer(
            page_count,
            bubble_count,
            line_break_count,
            text_pool_bytes,
            resume_meta.trailer_bytes,
        );
        if (sections.total_bytes != bytes.len) return Error.InvalidSize;

        const translated_pages = if (in_progress) resume_meta.pages_translated_done else page_count;
        try validate.validateWireTables(bytes, page_count, translated_pages, bubble_count, line_break_count, sections);

        return .{
            .bytes = bytes,
            .header = .{
                .flags = flags,
                .total_bytes = total_u32,
                .file_crc32 = stored_crc,
                .key = key,
                .page_count = page_count,
                .resume_meta = resume_meta,
                .bubble_count = bubble_count,
                .line_break_count = line_break_count,
                .text_pool_bytes = text_pool_bytes,
            },
            .sections = sections,
        };
    }

    /// Return true when this `TRN1` represents an in-progress resumable checkpoint.
    pub fn isInProgress(self: SidecarView) bool {
        return (self.header.flags & flag_in_progress) != 0;
    }

    /// Borrow optional trailing resume metadata bytes (empty slice for finalized `TRN1`).
    pub fn resumeTrailer(self: SidecarView) []const u8 {
        return self.bytes[self.sections.trailer_off..][0..self.sections.trailer_bytes];
    }

    /// Borrow raw UTF-8 text pool slice directly inside `self.bytes`.
    pub fn textPool(self: SidecarView) []const u8 {
        return self.bytes[self.sections.text_pool_off..][0..self.sections.text_pool_bytes];
    }

    /// Return true iff chapter hash, model versions, glossary revision, and language match.
    pub fn matchesKey(self: SidecarView, expected: *const SidecarKey) Error!bool {
        return keysMatch(&self.header.key, expected);
    }

    /// Decode page record at `page_index`.
    pub fn pageAt(self: SidecarView, page_index: u16) Error!PageEntry {
        if (page_index >= self.header.page_count) return Error.OutOfRange;
        return validate.readPageEntry(self.bytes, self.sections.page_table_off, page_index);
    }

    /// Decode bubble record at `bubble_index`.
    pub fn bubbleAt(self: SidecarView, bubble_index: u32) Error!BubbleRecord {
        if (bubble_index >= self.header.bubble_count) return Error.OutOfRange;
        return validate.readBubbleRecord(self.bytes, self.sections.bubble_table_off, bubble_index);
    }

    /// Decode `u16` line break entry at global index `index`.
    pub fn lineBreakAt(self: SidecarView, index: u32) Error!u16 {
        if (index >= self.header.line_break_count) return Error.OutOfRange;
        return readU16Le(self.bytes[self.sections.line_break_table_off + @as(usize, index) * 2 ..][0..2]);
    }

    /// Borrow UTF-8 source text slice directly inside `self.bytes`.
    pub fn sourceText(self: SidecarView, bubble_index: u32) Error![]const u8 {
        const bubble = try self.bubbleAt(bubble_index);
        const start = self.sections.text_pool_off + @as(usize, bubble.source_text_off);
        const length = @as(usize, bubble.source_text_len);
        return self.bytes[start .. start + length];
    }

    /// Borrow UTF-8 English text slice directly inside `self.bytes`.
    pub fn englishText(self: SidecarView, bubble_index: u32) Error![]const u8 {
        const bubble = try self.bubbleAt(bubble_index);
        const start = self.sections.text_pool_off + @as(usize, bubble.english_text_off);
        const length = @as(usize, bubble.english_text_len);
        return self.bytes[start .. start + length];
    }

    /// Copy fitted `u16` line-break end offsets into caller slice `out`.
    pub fn lineBreaks(self: SidecarView, bubble_index: u32, out: []u16) Error!u16 {
        const bubble = try self.bubbleAt(bubble_index);
        if (out.len < bubble.line_count) return Error.InvalidSize;
        var idx: usize = 0;
        while (idx < bubble.line_count) : (idx += 1) {
            const lb_index = @as(usize, bubble.first_line_break) + idx;
            out[idx] = readU16Le(self.bytes[self.sections.line_break_table_off + lb_index * 2 ..][0..2]);
        }
        return bubble.line_count;
    }
};

/// Compare two validated sidecar keys field-by-field.
pub fn keysMatch(actual: *const SidecarKey, expected: *const SidecarKey) Error!bool {
    try validateKey(actual);
    try validateKey(expected);
    return std.mem.eql(u8, &actual.chapter_hash, &expected.chapter_hash) and
        actual.detector_model_version == expected.detector_model_version and
        actual.ocr_model_version == expected.ocr_model_version and
        actual.nmt_model_version == expected.nmt_model_version and
        actual.glossary_revision == expected.glossary_revision and
        actual.source_lang == expected.source_lang;
}

/// Validate cache invalidation key constraints (non-zero models, valid enum, zero padding).
pub fn validateKey(key: *const SidecarKey) Error!void {
    if (key.detector_model_version == 0 or
        key.ocr_model_version == 0 or
        key.nmt_model_version == 0)
    {
        return Error.InvalidArg;
    }
    if (Language.fromRaw(key.source_lang) == null) return Error.InvalidArg;
    if (!allZero(&key.reserved)) return Error.InvalidArg;
}

fn validateResumeMeta(meta: ResumeMeta, page_count: u16) Error!void {
    if (meta.total_page_count == 0 or page_count > meta.total_page_count) {
        return Error.ValidationFailed;
    }
    if (meta.pages_translated_done > page_count) {
        return Error.ValidationFailed;
    }
    if (meta.stage == 0 or meta.stage > 4) return Error.InvalidArg;
    if (meta.checkpoint_seq == 0) return Error.InvalidArg;
    if ((meta.meta_bits & 0xE0) != 0) return Error.InvalidArg;
}

/// Compute exact section layout with overflow protection.
pub fn computeSections(
    page_count: u16,
    bubble_count: u32,
    line_break_count: u32,
    text_pool_bytes: u32,
) Error!Sections {
    return computeSectionsWithTrailer(page_count, bubble_count, line_break_count, text_pool_bytes, 0);
}

/// Compute exact section layout including optional in-progress resume trailer bytes.
pub fn computeSectionsWithTrailer(
    page_count: u16,
    bubble_count: u32,
    line_break_count: u32,
    text_pool_bytes: u32,
    trailer_bytes: u32,
) Error!Sections {
    const pages_bytes: u64 = @as(u64, page_count) * page_bytes;
    const bubbles_bytes: u64 = @as(u64, bubble_count) * bubble_bytes;
    const breaks_bytes: u64 = @as(u64, line_break_count) * 2;

    const b_off: u64 = @as(u64, header_bytes) + pages_bytes;
    const lb_off: u64 = b_off + bubbles_bytes;
    const tp_off: u64 = lb_off + breaks_bytes;
    const tr_off: u64 = tp_off + @as(u64, text_pool_bytes);
    const total_u64: u64 = tr_off + @as(u64, trailer_bytes);

    if (total_u64 > std.math.maxInt(u32) or total_u64 > std.math.maxInt(usize)) {
        return Error.InvalidSize;
    }
    return .{
        .page_table_off = header_bytes,
        .bubble_table_off = @intCast(b_off),
        .line_break_table_off = @intCast(lb_off),
        .text_pool_off = @intCast(tp_off),
        .text_pool_bytes = @intCast(text_pool_bytes),
        .trailer_off = @intCast(tr_off),
        .trailer_bytes = @intCast(trailer_bytes),
        .total_bytes = @intCast(total_u64),
    };
}

/// Compute exact required output bytes for flat-table sidecar serialization.
pub fn requiredBytes(
    page_count: u16,
    bubble_count: u32,
    line_break_count: u32,
    text_pool_bytes: u32,
) Error!usize {
    const sections = try computeSections(page_count, bubble_count, line_break_count, text_pool_bytes);
    return sections.total_bytes;
}

/// Compute exact required output bytes for rich Zig `BubbleInput` descriptors.
pub fn requiredBytesForInputs(pages: []const PageEntry, bubbles: []const BubbleInput) Error!usize {
    if (pages.len > std.math.maxInt(u16)) return Error.InvalidSize;
    if (bubbles.len > std.math.maxInt(u32)) return Error.InvalidSize;
    var lb_count: u64 = 0;
    var pool_bytes: u64 = 0;
    for (bubbles) |b| {
        lb_count += b.line_breaks.len;
        pool_bytes += b.source_text.len;
        pool_bytes += b.english_text.len;
        if (lb_count > std.math.maxInt(u32) or pool_bytes > std.math.maxInt(u32)) {
            return Error.InvalidSize;
        }
    }
    return requiredBytes(
        @intCast(pages.len),
        @intCast(bubbles.len),
        @intCast(lb_count),
        @intCast(pool_bytes),
    );
}

/// Serialize a finalized `TRN1` sidecar from rich Zig `BubbleInput` descriptors into `out_buf`.
pub fn writeSidecarFromInputs(
    key: *const SidecarKey,
    pages: []const PageEntry,
    bubbles: []const BubbleInput,
    out_buf: []u8,
) Error!usize {
    try validateKey(key);
    if (pages.len > std.math.maxInt(u16)) return Error.InvalidSize;
    if (bubbles.len > std.math.maxInt(u32)) return Error.InvalidSize;

    var total_breaks_u64: u64 = 0;
    var total_pool_u64: u64 = 0;
    for (bubbles) |b| {
        if (b.line_breaks.len > std.math.maxInt(u16)) return Error.InvalidSize;
        if (b.source_text.len > std.math.maxInt(u32)) return Error.InvalidSize;
        if (b.english_text.len > std.math.maxInt(u32)) return Error.InvalidSize;
        total_breaks_u64 += b.line_breaks.len;
        total_pool_u64 += b.source_text.len;
        total_pool_u64 += b.english_text.len;
        if (total_breaks_u64 > std.math.maxInt(u32) or total_pool_u64 > std.math.maxInt(u32)) {
            return Error.InvalidSize;
        }
    }

    const page_count: u16 = @intCast(pages.len);
    const bubble_count: u32 = @intCast(bubbles.len);
    const break_count: u32 = @intCast(total_breaks_u64);
    const pool_bytes: u32 = @intCast(total_pool_u64);
    const sections = try computeSections(page_count, bubble_count, break_count, pool_bytes);
    if (out_buf.len < sections.total_bytes) return Error.InvalidSize;

    try validate.validateInputPageAndBubbleOrder(pages, bubbles);

    writeHeaderBytes(out_buf[0..header_bytes], 0, key, .{}, page_count, bubble_count, break_count, pool_bytes, sections.total_bytes);

    var pi: usize = 0;
    while (pi < pages.len) : (pi += 1) {
        writePageEntry(out_buf[sections.page_table_off + pi * page_bytes ..][0..page_bytes], pages[pi]);
    }

    var next_lb: u32 = 0;
    var next_pool_off: u32 = 0;
    var bi: usize = 0;
    while (bi < bubbles.len) : (bi += 1) {
        const b = bubbles[bi];
        const src_off = next_pool_off;
        const src_len: u32 = @intCast(b.source_text.len);
        next_pool_off += src_len;
        const eng_off = next_pool_off;
        const eng_len: u32 = @intCast(b.english_text.len);
        next_pool_off += eng_len;

        if (src_len > 0) @memcpy(out_buf[sections.text_pool_off + src_off ..][0..src_len], b.source_text);
        if (eng_len > 0) @memcpy(out_buf[sections.text_pool_off + eng_off ..][0..eng_len], b.english_text);

        for (b.line_breaks, 0..) |brk, k| {
            const lb_off = sections.line_break_table_off + (@as(usize, next_lb) + k) * 2;
            writeU16Le(out_buf[lb_off..][0..2], brk);
        }

        const rec = BubbleRecord{
            .x = b.x,
            .y = b.y,
            .w = b.w,
            .h = b.h,
            .shape = @backingInt(b.shape),
            .text_orientation = @backingInt(b.text_orientation),
            .corner_radius = b.corner_radius,
            .reading_order = b.reading_order,
            .ocr_confidence_bps = b.ocr_confidence_bps,
            .font_size_px = b.font_size_px,
            .line_count = @intCast(b.line_breaks.len),
            .first_line_break = next_lb,
            .source_text_off = src_off,
            .source_text_len = src_len,
            .english_text_off = eng_off,
            .english_text_len = eng_len,
            .bubble_flags = b.bubble_flags,
            .reserved = .{ 0, 0, 0 },
        };
        writeBubbleRecord(out_buf[sections.bubble_table_off + bi * bubble_bytes ..][0..bubble_bytes], rec);
        next_lb += @intCast(b.line_breaks.len);
    }

    const crc = crc32.crc32WithZeroWindow(out_buf[0..sections.total_bytes], 12, 4);
    writeU32Le(out_buf[12..16], crc);
    return sections.total_bytes;
}

/// Serialize a finalized `TRN1` sidecar from flat caller tables into `out_buf` with no partial writes on failure.
pub fn writeSidecar(
    key: *const SidecarKey,
    pages: []const PageEntry,
    bubbles: []const BubbleRecord,
    line_breaks: []const u16,
    text_pool: []const u8,
    out_buf: []u8,
) Error!usize {
    return writeFlatSidecarImpl(0, key, .{}, pages, bubbles, line_breaks, text_pool, &.{}, &.{}, out_buf);
}

/// Serialize an in-progress resumable `TRN1` checkpoint (`flag_in_progress` set) from flat tables.
pub fn writeInProgressSidecar(
    key: *const SidecarKey,
    resume_meta_in: ResumeMeta,
    pages: []const PageEntry,
    bubbles: []const BubbleRecord,
    line_breaks: []const u16,
    text_pool: []const u8,
    trailer: []const u8,
    out_buf: []u8,
) Error!usize {
    return writeInProgressSidecarParts(key, resume_meta_in, pages, bubbles, line_breaks, text_pool, trailer, &.{}, out_buf);
}

/// Serialize an in-progress resumable `TRN1` checkpoint with a two-part trailing payload
/// (e.g. fixed resume header + UTF-8 TSV glossary) without extra stack staging buffers.
pub fn writeInProgressSidecarParts(
    key: *const SidecarKey,
    resume_meta_in: ResumeMeta,
    pages: []const PageEntry,
    bubbles: []const BubbleRecord,
    line_breaks: []const u16,
    text_pool: []const u8,
    trailer_head: []const u8,
    trailer_tail: []const u8,
    out_buf: []u8,
) Error!usize {
    const total_trailer = std.math.add(usize, trailer_head.len, trailer_tail.len) catch return Error.InvalidSize;
    if (total_trailer > std.math.maxInt(u32)) return Error.InvalidSize;
    var meta = resume_meta_in;
    meta.trailer_bytes = @intCast(total_trailer);
    return writeFlatSidecarImpl(
        flag_in_progress,
        key,
        meta,
        pages,
        bubbles,
        line_breaks,
        text_pool,
        trailer_head,
        trailer_tail,
        out_buf,
    );
}

fn writeFlatSidecarImpl(
    flags: u16,
    key: *const SidecarKey,
    resume_meta: ResumeMeta,
    pages: []const PageEntry,
    bubbles: []const BubbleRecord,
    line_breaks: []const u16,
    text_pool: []const u8,
    trailer_head: []const u8,
    trailer_tail: []const u8,
    out_buf: []u8,
) Error!usize {
    try validateKey(key);
    if (pages.len > std.math.maxInt(u16)) return Error.InvalidSize;
    if (bubbles.len > std.math.maxInt(u32)) return Error.InvalidSize;
    if (line_breaks.len > std.math.maxInt(u32)) return Error.InvalidSize;
    if (text_pool.len > std.math.maxInt(u32)) return Error.InvalidSize;

    const page_count: u16 = @intCast(pages.len);
    const in_progress = (flags & flag_in_progress) != 0;
    if (in_progress) {
        try validateResumeMeta(resume_meta, page_count);
    }

    const sections = try computeSectionsWithTrailer(
        page_count,
        @intCast(bubbles.len),
        @intCast(line_breaks.len),
        @intCast(text_pool.len),
        if (in_progress) resume_meta.trailer_bytes else 0,
    );
    if (out_buf.len < sections.total_bytes) return Error.InvalidSize;

    const translated_pages = if (in_progress) resume_meta.pages_translated_done else page_count;
    try validate.validateFlatTables(pages, translated_pages, bubbles, line_breaks, text_pool);

    writeHeaderBytes(
        out_buf[0..header_bytes],
        flags,
        key,
        resume_meta,
        page_count,
        @intCast(bubbles.len),
        @intCast(line_breaks.len),
        @intCast(text_pool.len),
        sections.total_bytes,
    );

    for (pages, 0..) |p, pi| {
        writePageEntry(out_buf[sections.page_table_off + pi * page_bytes ..][0..page_bytes], p);
    }
    for (bubbles, 0..) |b, bi| {
        writeBubbleRecord(out_buf[sections.bubble_table_off + bi * bubble_bytes ..][0..bubble_bytes], b);
    }
    for (line_breaks, 0..) |brk, li| {
        writeU16Le(out_buf[sections.line_break_table_off + li * 2 ..][0..2], brk);
    }
    if (text_pool.len > 0) {
        @memcpy(out_buf[sections.text_pool_off..][0..text_pool.len], text_pool);
    }
    if (trailer_head.len > 0) {
        @memcpy(out_buf[sections.trailer_off..][0..trailer_head.len], trailer_head);
    }
    if (trailer_tail.len > 0) {
        @memcpy(out_buf[sections.trailer_off + trailer_head.len ..][0..trailer_tail.len], trailer_tail);
    }

    const crc = crc32.crc32WithZeroWindow(out_buf[0..sections.total_bytes], 12, 4);
    writeU32Le(out_buf[12..16], crc);
    return sections.total_bytes;
}

fn writeHeaderBytes(
    hdr: *[header_bytes]u8,
    flags: u16,
    key: *const SidecarKey,
    resume_meta: ResumeMeta,
    page_count: u16,
    bubble_count: u32,
    line_break_count: u32,
    text_pool_bytes: u32,
    total_bytes: usize,
) void {
    @memset(hdr, 0);
    writeU32Le(hdr[0..4], magic);
    writeU16Le(hdr[4..6], version);
    writeU16Le(hdr[6..8], flags);
    writeU32Le(hdr[8..12], @intCast(total_bytes));
    @memcpy(hdr[0x10..0x30], &key.chapter_hash);
    writeU32Le(hdr[0x30..0x34], key.detector_model_version);
    writeU32Le(hdr[0x34..0x38], key.ocr_model_version);
    writeU32Le(hdr[0x38..0x3C], key.nmt_model_version);
    writeU32Le(hdr[0x3C..0x40], key.glossary_revision);
    hdr[0x40] = key.source_lang;
    writeU16Le(hdr[0x44..0x46], page_count);
    writeU32Le(hdr[0x48..0x4C], bubble_count);
    writeU32Le(hdr[0x4C..0x50], line_break_count);
    writeU32Le(hdr[0x50..0x54], text_pool_bytes);
    if ((flags & flag_in_progress) != 0) {
        writeU16Le(hdr[0x46..0x48], resume_meta.total_page_count);
        writeU16Le(hdr[0x54..0x56], resume_meta.pages_translated_done);
        hdr[0x56] = resume_meta.stage;
        hdr[0x57] = resume_meta.meta_bits;
        writeU32Le(hdr[0x58..0x5C], resume_meta.checkpoint_seq);
        writeU32Le(hdr[0x5C..0x60], resume_meta.trailer_bytes);
    }
}

fn writePageEntry(dst: *[page_bytes]u8, p: PageEntry) void {
    writeU16Le(dst[0..2], p.page_index);
    writeU16Le(dst[2..4], p.bubble_count);
    writeU32Le(dst[4..8], p.first_bubble);
    writeU16Le(dst[8..10], p.page_width);
    writeU16Le(dst[10..12], p.page_height);
}

fn writeBubbleRecord(dst: *[bubble_bytes]u8, b: BubbleRecord) void {
    writeU16Le(dst[0..2], b.x);
    writeU16Le(dst[2..4], b.y);
    writeU16Le(dst[4..6], b.w);
    writeU16Le(dst[6..8], b.h);
    dst[8] = b.shape;
    dst[9] = b.text_orientation;
    writeU16Le(dst[10..12], b.corner_radius);
    writeU16Le(dst[12..14], b.reading_order);
    writeU16Le(dst[14..16], b.ocr_confidence_bps);
    writeU16Le(dst[16..18], b.font_size_px);
    writeU16Le(dst[18..20], b.line_count);
    writeU32Le(dst[20..24], b.first_line_break);
    writeU32Le(dst[24..28], b.source_text_off);
    writeU32Le(dst[28..32], b.source_text_len);
    writeU32Le(dst[32..36], b.english_text_off);
    writeU32Le(dst[36..40], b.english_text_len);
    dst[40] = b.bubble_flags;
    dst[41] = b.reserved[0];
    dst[42] = b.reserved[1];
    dst[43] = b.reserved[2];
}

const allZero = util.allZero;
const readU16Le = util.readU16Le;
const readU32Le = util.readU32Le;
const writeU16Le = util.writeU16Le;
const writeU32Le = util.writeU32Le;
