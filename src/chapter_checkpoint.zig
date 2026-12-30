//! SPDX-License-Identifier: MIT
//! Copyright (c) 2026 Brighton Sikarskie
//!
//! Resumable background chapter checkpoint adapter backed directly by
//! in-progress `TRN1` (`sidecar.flag_in_progress`) containers and plain
//! UTF-8 TSV glossaries. Zero dynamic memory allocation and zero duplicate
//! wire table codecs.

const std = @import("std");
const err_mod = @import("err.zig");
const glossary = @import("glossary.zig");
const sidecar = @import("sidecar.zig");
const util = @import("util.zig");

pub const Error = err_mod.TranslateError;

pub const max_queue: usize = 16;
pub const max_pages: usize = 128;
pub const max_bubbles: usize = 1024;
pub const max_page_bubbles: usize = 128;
pub const max_line_breaks: usize = 4096;
pub const max_text_pool: usize = 65536;
pub const max_batch: usize = 16;
pub const default_batch: usize = 8;
pub const default_batt_pct: u8 = 25;
pub const default_ckpt_interval_pages: u16 = 4;
pub const max_glossary_bytes: usize = 18432;

const resume_trailer_header_bytes: usize = 8; // [title_id: u32, chapter_order: u32]

/// Source trigger that enqueued a chapter job.
pub const Trigger = enum(u8) {
    mdl_download = 1,
    user_request = 2,

    pub fn fromRaw(raw: u8) ?Trigger {
        return switch (raw) {
            1 => .mdl_download,
            2 => .user_request,
            else => null,
        };
    }
};

/// Scheduler operational state.
pub const State = enum(u8) {
    idle = 0,
    running = 1,
    yielded = 2,
    paused_battery = 3,
    completed = 4,
    failed = 5,
    paused_low_space = 6,
};

/// Active chapter pipeline stage.
pub const Stage = enum(u8) {
    none = 0,
    detect_ocr = 1,
    lang_glossary = 2,
    translate_fit = 3,
    commit_sidecar = 4,
    done = 5,

    pub fn fromRaw(raw: u8) ?Stage {
        return switch (raw) {
            0 => .none,
            1 => .detect_ocr,
            2 => .lang_glossary,
            3 => .translate_fit,
            4 => .commit_sidecar,
            5 => .done,
            else => null,
        };
    }
};

/// Pause reason reported when scheduler yields or enters low-battery wait.
pub const PauseReason = enum(u8) {
    none = 0,
    reader_active = 1,
    display_busy = 2,
    low_battery = 3,
    low_storage = 4,
};

/// Per-chapter status exposed to reader UI.
pub const ChapterState = enum(u8) {
    none = 0,
    queued = 1,
    translating = 2,
    paused = 3,
    failed = 4,
};

/// Power, foreground contention, and optional timing sample for EWMA ETA estimation.
pub const EnvState = struct {
    battery_pct: u8 = 100,
    charging: bool = false,
    reader_active: bool = false,
    display_busy: bool = false,
    step_elapsed_ms: u32 = 0,
};

/// OCR page-detector output item.
pub const OcrBubble = struct {
    x: u16,
    y: u16,
    w: u16,
    h: u16,
    shape: sidecar.Shape,
    text_orientation: sidecar.TextOrientation,
    corner_radius: u16,
    reading_order: u16,
    ocr_confidence_bps: u16,
    source_off: u32,
    source_len: u32,
};

/// Byte span within flat batch translation buffers.
pub const Span = struct {
    off: u32 = 0,
    len: u32 = 0,
};

/// Observable scheduler snapshot.
pub const Status = struct {
    active_title_id: u32 = 0,
    active_chapter_order: u32 = 0,
    checkpoint_seq: u32 = 0,
    queued_count: u16 = 0,
    page_count: u16 = 0,
    pages_ocr_done: u16 = 0,
    pages_translated_done: u16 = 0,
    last_error: ?Error = null,
    state: State = .idle,
    stage: Stage = .none,
    pause_reason: PauseReason = .none,
    resolved_lang: sidecar.Language = .unknown,
    has_active: bool = false,
    elapsed_ms: u64 = 0,
    ewma_page_ms: u32 = 0,
    eta_ms: u64 = 0,
};

/// Validate detected OCR bubbles for one page before appending to active state.
/// Uses a bounded bitset supporting up to `sidecar.max_page_bubbles` (1024) bubbles/page (RA8FW-2438).
pub fn validateOcrBubbles(items: []const OcrBubble, text_buf: []const u8, pw: u16, ph: u16) Error!u32 {
    if (items.len > sidecar.max_page_bubbles) return Error.InvalidSize;
    var seen_bits: [(sidecar.max_page_bubbles + 7) / 8]u8 = @splat(0);
    var extra_pool: u32 = 0;
    for (items) |b| {
        if (b.w == 0 or b.h == 0) return Error.ValidationFailed;
        if (@as(u32, b.x) + b.w > pw or @as(u32, b.y) + b.h > ph) return Error.ValidationFailed;
        if (b.shape != .rounded_rect and b.corner_radius != 0) return Error.ValidationFailed;
        if (b.ocr_confidence_bps > sidecar.max_confidence_bps) return Error.ValidationFailed;
        if (b.reading_order >= items.len) return Error.ValidationFailed;
        const byte_idx: usize = @as(usize, b.reading_order) >> 3;
        const bit_mask: u8 = @as(u8, 1) << @intCast(b.reading_order & 7);
        if ((seen_bits[byte_idx] & bit_mask) != 0) return Error.ValidationFailed;
        seen_bits[byte_idx] |= bit_mask;

        const end_u64: u64 = @as(u64, b.source_off) + b.source_len;
        if (end_u64 > text_buf.len) return Error.ValidationFailed;
        if (!std.unicode.utf8ValidateSlice(text_buf[b.source_off..][0..b.source_len])) return Error.ValidationFailed;
        extra_pool = std.math.add(u32, extra_pool, b.source_len) catch return Error.InvalidSize;
    }
    return extra_pool;
}

/// Chapter descriptor.
pub const ChapterSpec = struct {
    sidecar_key: sidecar.SidecarKey = .{
        .chapter_hash = @splat(0),
        .detector_model_version = 0,
        .ocr_model_version = 0,
        .nmt_model_version = 0,
        .glossary_revision = 0,
        .source_lang = 0,
        .reserved = .{ 0, 0, 0 },
    },
    title_id: u32 = 0,
    chapter_order: u32 = 0,
    page_count: u16 = 0,
    lang_hint: sidecar.Language = .unknown,
    unread: bool = false,
    trigger: Trigger = .mdl_download,
};

/// Immutable view over active workspace state to persist into an in-progress `TRN1` container.
pub const SerializeInput = struct {
    chapter: *const ChapterSpec,
    stage: Stage,
    resolved_lang: sidecar.Language,
    checkpoint_seq: u32,
    pages_ocr_done: u16,
    pages_translated_done: u16,
    pages: []const sidecar.PageEntry,
    bubbles: []const sidecar.BubbleRecord,
    line_breaks: []const u16,
    text_pool: []const u8,
    glossary_tsv: []const u8,
};

/// Caller-owned target slices filled atomically when restoring an in-progress `TRN1` checkpoint.
pub const RestoreTarget = struct {
    pages: []sidecar.PageEntry,
    bubbles: []sidecar.BubbleRecord,
    line_breaks: []u16,
    text_pool: []u8,
    glossary_tsv: []u8,
};

/// Restored scalar metadata returned by `restoreCheckpoint`.
pub const RestoredMeta = struct {
    chapter: ChapterSpec,
    stage: Stage,
    resolved_lang: sidecar.Language,
    checkpoint_seq: u32,
    pages_ocr_done: u16,
    pages_translated_done: u16,
    bubble_count: u16,
    line_break_count: u32,
    text_pool_bytes: u32,
    glossary_len: u32,
};

/// Validate a chapter descriptor for enqueueing or checkpoint loading.
pub fn validateChapterSpec(spec: *const ChapterSpec) Error!void {
    if (spec.page_count == 0 or spec.page_count > max_pages) return Error.InvalidSize;
    try validateSidecarKey(&spec.sidecar_key);
}

fn validateSidecarKey(key: *const sidecar.SidecarKey) Error!void {
    try sidecar.validateKey(key);
}

fn packMetaBits(chapter: *const ChapterSpec) u8 {
    const raw_lang: u8 = @backingInt(chapter.lang_hint);
    const lang_lo: u8 = raw_lang & 0x03;
    const lang_hi: u8 = ((raw_lang >> 2) & 0x07) << 5;
    const trig_bits: u8 = (@backingInt(chapter.trigger) & 0x03) << 2;
    const unread_bit: u8 = @as(u8, @intFromBool(chapter.unread)) << 4;
    return lang_lo | trig_bits | unread_bit | lang_hi;
}

fn unpackLangHint(meta_bits: u8) ?sidecar.Language {
    const raw_lang: u8 = (meta_bits & 0x03) | (((meta_bits >> 5) & 0x07) << 2);
    return sidecar.Language.fromRaw(raw_lang);
}

/// Encode `input` into a CRC-32-protected in-progress `TRN1` container inside `out_buf`.
pub fn serializeCheckpoint(input: SerializeInput, out_buf: []u8) Error!usize {
    try validateChapterSpec(input.chapter);
    if (input.pages.len > max_pages or input.bubbles.len > max_bubbles) return Error.InvalidSize;
    if (input.line_breaks.len > max_line_breaks or input.text_pool.len > max_text_pool) return Error.InvalidSize;
    if (input.glossary_tsv.len > max_glossary_bytes) return Error.InvalidSize;
    if (input.pages.len != input.pages_ocr_done) return Error.InvalidArg;
    if (input.stage == .none or input.stage == .done) return Error.InvalidArg;

    var key = input.chapter.sidecar_key;
    if (input.resolved_lang != .unknown) {
        key.source_lang = @backingInt(input.resolved_lang);
    }

    const trailer_hdr = encodeTrailerHeader(input.chapter.title_id, input.chapter.chapter_order);
    return sidecar.writeInProgressSidecarParts(
        &key,
        .{
            .total_page_count = input.chapter.page_count,
            .pages_translated_done = input.pages_translated_done,
            .stage = @backingInt(input.stage),
            .meta_bits = packMetaBits(input.chapter),
            .checkpoint_seq = input.checkpoint_seq,
        },
        input.pages,
        input.bubbles,
        input.line_breaks,
        input.text_pool,
        &trailer_hdr,
        input.glossary_tsv,
        out_buf,
    );
}

/// Validate an in-progress `TRN1` checkpoint blob strictly before populating `dst` atomically.
pub fn restoreCheckpoint(bytes: []const u8, dst: RestoreTarget) Error!RestoredMeta {
    const view = try sidecar.SidecarView.open(bytes);
    if (!view.isInProgress()) return Error.InvalidArg;

    const rm = view.header.resume_meta;
    const stage = Stage.fromRaw(rm.stage) orelse return Error.InvalidArg;
    if (stage == .none or stage == .done) return Error.InvalidArg;

    const resolved_lang = sidecar.Language.fromRaw(view.header.key.source_lang) orelse return Error.InvalidArg;
    const lang_hint = unpackLangHint(rm.meta_bits) orelse return Error.InvalidArg;
    const trigger = Trigger.fromRaw((rm.meta_bits >> 2) & 0x03) orelse return Error.InvalidArg;
    const unread = ((rm.meta_bits >> 4) & 0x01) != 0;

    const trailer = view.resumeTrailer();
    if (trailer.len < resume_trailer_header_bytes) return Error.InvalidSize;
    const title_id = readU32Le(trailer[0..4]);
    const chapter_order = readU32Le(trailer[4..8]);
    const glossary_slice = trailer[resume_trailer_header_bytes..];

    const chapter = ChapterSpec{
        .sidecar_key = view.header.key,
        .title_id = title_id,
        .chapter_order = chapter_order,
        .page_count = rm.total_page_count,
        .lang_hint = lang_hint,
        .unread = unread,
        .trigger = trigger,
    };
    try validateChapterSpec(&chapter);
    try validateStageProgress(stage, chapter.page_count, view.header.page_count, rm.pages_translated_done);

    if (view.header.page_count > max_pages or
        view.header.bubble_count > max_bubbles or
        view.header.line_break_count > max_line_breaks or
        view.header.text_pool_bytes > max_text_pool or
        glossary_slice.len > max_glossary_bytes)
    {
        return Error.InvalidSize;
    }

    var check_pi: u16 = 0;
    while (check_pi < view.header.page_count) : (check_pi += 1) {
        const p = try view.pageAt(check_pi);
        if (p.bubble_count > max_page_bubbles) return Error.InvalidSize;
    }

    if (glossary_slice.len > 0) {
        const gview = try glossary.GlossaryView.open(glossary_slice);
        if (gview.entry_count > glossary.max_entries or gview.pool_bytes > glossary.max_pool_bytes) {
            return Error.InvalidSize;
        }
        if (resolved_lang != .unknown and gview.source_lang != .unknown and gview.source_lang != resolved_lang) {
            return Error.ValidationFailed;
        }
    }

    if (dst.pages.len < view.header.page_count or
        dst.bubbles.len < view.header.bubble_count or
        dst.line_breaks.len < view.header.line_break_count or
        dst.text_pool.len < view.header.text_pool_bytes or
        dst.glossary_tsv.len < glossary_slice.len)
    {
        return Error.InvalidSize;
    }

    var pi: u16 = 0;
    while (pi < view.header.page_count) : (pi += 1) {
        dst.pages[pi] = try view.pageAt(pi);
    }
    var bi: u32 = 0;
    while (bi < view.header.bubble_count) : (bi += 1) {
        dst.bubbles[bi] = try view.bubbleAt(bi);
    }
    var li: u32 = 0;
    while (li < view.header.line_break_count) : (li += 1) {
        dst.line_breaks[li] = try view.lineBreakAt(li);
    }
    const pool = view.textPool();
    if (pool.len > 0) @memcpy(dst.text_pool[0..pool.len], pool);
    if (glossary_slice.len > 0) @memcpy(dst.glossary_tsv[0..glossary_slice.len], glossary_slice);

    return .{
        .chapter = chapter,
        .stage = stage,
        .resolved_lang = resolved_lang,
        .checkpoint_seq = rm.checkpoint_seq,
        .pages_ocr_done = view.header.page_count,
        .pages_translated_done = rm.pages_translated_done,
        .bubble_count = @intCast(view.header.bubble_count),
        .line_break_count = view.header.line_break_count,
        .text_pool_bytes = view.header.text_pool_bytes,
        .glossary_len = @intCast(glossary_slice.len),
    };
}

fn validateStageProgress(
    stage: Stage,
    total_pages: u16,
    pages_ocr_done: u16,
    pages_translated_done: u16,
) Error!void {
    switch (stage) {
        .detect_ocr => {
            if (pages_translated_done != 0) return Error.ValidationFailed;
        },
        .lang_glossary => {
            if (pages_ocr_done != total_pages or pages_translated_done != 0) {
                return Error.ValidationFailed;
            }
        },
        .translate_fit => {
            if (pages_ocr_done != total_pages or pages_translated_done > total_pages) {
                return Error.ValidationFailed;
            }
        },
        .commit_sidecar => {
            if (pages_ocr_done != total_pages or pages_translated_done != total_pages) {
                return Error.ValidationFailed;
            }
        },
        .none, .done => return Error.InvalidArg,
    }
}

fn encodeTrailerHeader(title_id: u32, chapter_order: u32) [resume_trailer_header_bytes]u8 {
    var out: [resume_trailer_header_bytes]u8 = undefined;
    writeU32Le(out[0..4], title_id);
    writeU32Le(out[4..8], chapter_order);
    return out;
}

pub const allZero = util.allZero;
const writeU32Le = util.writeU32Le;
const readU32Le = util.readU32Le;
