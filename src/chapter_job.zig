//! SPDX-License-Identifier: MIT
//! Copyright (c) 2026 Brighton Sikarskie
//!
//! Freestanding, zero-allocation background chapter translation scheduler
//! tying together NPU detect+OCR, script language selection, per-series
//! UTF-8 TSV glossary extraction/masking/restoration, batched NMT translation,
//! overlay typesetting, battery/reader/display yield gating, unread-first queue
//! ordering, and CRC-32 per-page in-progress `TRN1` checkpoint recovery.

const std = @import("std");
const ckpt = @import("chapter_checkpoint.zig");
const err_mod = @import("err.zig");
const glossary = @import("glossary.zig");
const lang = @import("lang.zig");
const overlay = @import("overlay.zig");
const sidecar = @import("sidecar.zig");

pub const Error = err_mod.TranslateError;

pub const Trigger = ckpt.Trigger;
pub const State = ckpt.State;
pub const Stage = ckpt.Stage;
pub const PauseReason = ckpt.PauseReason;
pub const ChapterState = ckpt.ChapterState;
pub const ChapterSpec = ckpt.ChapterSpec;

const max_queue = ckpt.max_queue;
const max_pages = ckpt.max_pages;
const max_bubbles = ckpt.max_bubbles;
const max_page_bubbles = ckpt.max_page_bubbles;
const max_line_breaks = ckpt.max_line_breaks;
const max_text_pool = ckpt.max_text_pool;
pub const max_batch = ckpt.max_batch;
pub const default_batch = ckpt.default_batch;
pub const max_glossary_bytes = ckpt.max_glossary_bytes;

const workspace_magic: u32 = 0x574A5254; // Little-endian "TRJW".

/// Scheduler policy configuration.
pub const Policy = struct {
    battery_min_pct: u8 = ckpt.default_batt_pct,
    battery_hysteresis_pct: u8 = 0,
    nmt_batch_max: u8 = ckpt.default_batch,
    /// Emit in-progress `TRN1` checkpoints every N completed pages (plus page 1 and stage boundaries).
    /// Reduces microSD/flash write amplification from 2*N+1 down to ~(2*N/interval)+2 (RA8FW-2518).
    checkpoint_interval_pages: u16 = ckpt.default_ckpt_interval_pages,
    yield_to_reader: bool = true,
    yield_to_display: bool = true,
    overlay_style: overlay.Style = .{},
};

/// Power and foreground contention sample.
pub const EnvState = ckpt.EnvState;
/// OCR page-detector output item.
pub const OcrBubble = ckpt.OcrBubble;
/// Byte span within flat batch translation buffers.
pub const Span = ckpt.Span;
/// Observable scheduler snapshot.
pub const Status = ckpt.Status;

/// OCR page callback output summary.
pub const OcrPageResult = struct {
    page_w: u16,
    page_h: u16,
    bubble_count: u16,
    text_len: usize,
};

/// Injected pipeline callbacks.
pub const Hooks = struct {
    ctx: *anyopaque,
    vtable: *const VTable,
    paint: ?*const overlay.Paint = null,

    /// Callback table bridging chapter pipeline stages to NPU and storage backends.
    pub const VTable = struct {
        ocr_page: ?*const fn (
            ctx: *anyopaque,
            chapter: *const ChapterSpec,
            page_index: u16,
            out_bubbles: []OcrBubble,
            out_text_buf: []u8,
        ) Error!OcrPageResult = null,
        translate_term: ?*const fn (
            ctx: *anyopaque,
            source_lang: sidecar.Language,
            src_utf8: []const u8,
            out_eng_utf8: []u8,
        ) Error!usize = null,
        translate_batch: ?*const fn (
            ctx: *anyopaque,
            nmt_model: lang.NmtModel,
            src_buf: []const u8,
            src_spans: []const Span,
            out_eng_buf: []u8,
            out_eng_spans: []Span,
        ) Error!void = null,
        load_glossary: ?*const fn (
            ctx: *anyopaque,
            title_id: u32,
            out_tsv_buf: []u8,
        ) Error!usize = null,
        save_checkpoint: ?*const fn (
            ctx: *anyopaque,
            trn1_ckpt_bytes: []const u8,
        ) Error!void = null,
        commit_chapter: ?*const fn (
            ctx: *anyopaque,
            chapter: *const ChapterSpec,
            trn1_bytes: []const u8,
            glossary_tsv_bytes: []const u8,
        ) Error!void = null,
    };
};

const QueueItem = struct {
    spec: ChapterSpec = .{},
    seq: u64 = 0,
};

const io_buf_bytes: usize = 163840;
const stage_buf_bytes: usize = 4096;

/// Caller-owned workspace holding all scheduler state and bounded scratch pools.
const Workspace = struct {
    magic: u32 = workspace_magic,
    policy: Policy = .{},
    queue: [max_queue]QueueItem = @splat(QueueItem{}),
    queue_len: u16 = 0,
    next_enqueue_seq: u64 = 1,

    has_active: bool = false,
    battery_paused: bool = false,
    retry_clear_checkpoint: bool = false,
    ckpt_dirty: bool = false,
    state: State = .idle,
    stage: Stage = .none,
    pause_reason: PauseReason = .none,
    last_error: ?Error = null,
    resolved_lang: sidecar.Language = .unknown,
    last_failed_title_id: u32 = 0,
    last_failed_chapter_order: u32 = 0,

    active: ChapterSpec = .{},
    checkpoint_seq: u32 = 0,
    pages_ocr_done: u16 = 0,
    pages_translated_done: u16 = 0,
    bubble_count: u16 = 0,
    line_break_count: u32 = 0,
    text_pool_bytes: u32 = 0,
    glossary_len: u32 = 0,
    elapsed_ms: u64 = 0,
    ewma_page_ms: u32 = 0,

    pages: [max_pages]sidecar.PageEntry = undefined,
    bubbles: [max_bubbles]sidecar.BubbleRecord = undefined,
    line_breaks: [max_line_breaks]u16 = undefined,
    text_pool: [max_text_pool]u8 = undefined,
    glossary_buf: [max_glossary_bytes]u8 = undefined,
    glossary_tbl: glossary.GlossaryTable = .{},

    io_buf: [io_buf_bytes]u8 = undefined,
    stage_text_a: [stage_buf_bytes]u8 = undefined,
    stage_text_b: [stage_buf_bytes]u8 = undefined,
    stage_restore: [stage_buf_bytes]u8 = undefined,
    stage_ocr_bubbles: [max_page_bubbles]OcrBubble = undefined,
    stage_plans: [max_batch]glossary.SubstitutionPlan = undefined,
    slice_ptrs: [max_bubbles][]const u8 = undefined,
    candidates: [glossary.max_candidates]glossary.Candidate = undefined,
};

/// Total byte size caller must supply for `work_buf`, including alignment margin.
pub fn requiredWorkBytes() usize {
    return @sizeOf(Workspace) + (@alignOf(Workspace) - 1);
}

fn bindMut(work_buf: []u8) Error!*Workspace {
    if (work_buf.len < requiredWorkBytes()) return Error.InvalidSize;
    const align_n = @alignOf(Workspace);
    const addr = @intFromPtr(work_buf.ptr);
    const off = (align_n - (addr & (align_n - 1))) & (align_n - 1);
    const ptr: *Workspace = @ptrCast(@alignCast(work_buf.ptr + off));
    return ptr;
}

fn bindInitializedMut(work_buf: []u8) Error!*Workspace {
    const ws = try bindMut(work_buf);
    if (ws.magic != workspace_magic) return Error.InvalidArg;
    return ws;
}

fn bindInitializedConst(work_buf: []const u8) Error!*const Workspace {
    if (work_buf.len < requiredWorkBytes()) return Error.InvalidSize;
    const align_n = @alignOf(Workspace);
    const addr = @intFromPtr(work_buf.ptr);
    const off = (align_n - (addr & (align_n - 1))) & (align_n - 1);
    const ws: *const Workspace = @ptrCast(@alignCast(work_buf.ptr + off));
    if (ws.magic != workspace_magic) return Error.InvalidArg;
    return ws;
}

fn validatePolicy(p: *const Policy) Error!void {
    if (p.battery_min_pct == 0 or p.battery_min_pct > 100) return Error.InvalidArg;
    if (p.battery_hysteresis_pct > 50) return Error.InvalidArg;
    if (p.nmt_batch_max > max_batch) return Error.InvalidArg;
    try overlay.validateStyle(p.overlay_style);
}

/// Initialize caller-owned workspace with validated scheduler policy.
pub fn init(work_buf: []u8, policy: *const Policy) Error!void {
    try validatePolicy(policy);
    const ws = try bindMut(work_buf);
    ws.magic = workspace_magic;
    ws.policy = policy.*;
    ws.queue_len = 0;
    ws.next_enqueue_seq = 1;
    ws.has_active = false;
    ws.battery_paused = false;
    ws.retry_clear_checkpoint = false;
    ws.ckpt_dirty = false;
    ws.last_failed_title_id = 0;
    ws.last_failed_chapter_order = 0;
    ws.elapsed_ms = 0;
    ws.ewma_page_ms = 0;
    ws.state = .idle;
    ws.stage = .none;
    ws.pause_reason = .none;
    ws.last_error = null;
    ws.resolved_lang = .unknown;
    ws.active = .{};
    ws.checkpoint_seq = 0;
    ws.pages_ocr_done = 0;
    ws.pages_translated_done = 0;
    ws.bubble_count = 0;
    ws.line_break_count = 0;
    ws.text_pool_bytes = 0;
    ws.glossary_len = 0;
}

/// Add a chapter request or coalesce cleanly if `(title_id, chapter_order)` matches existing entry.
pub fn enqueue(work_buf: []u8, chapter: *const ChapterSpec) Error!void {
    const ws = try bindInitializedMut(work_buf);
    try ckpt.validateChapterSpec(chapter);

    if (ws.has_active and sameChapter(&ws.active, chapter)) {
        if (chapter.unread) ws.active.unread = true;
        return;
    }
    var i: usize = 0;
    while (i < ws.queue_len) : (i += 1) {
        if (sameChapter(&ws.queue[i].spec, chapter)) {
            if (chapter.unread) ws.queue[i].spec.unread = true;
            ws.queue[i].spec.trigger = chapter.trigger;
            ws.queue[i].spec.sidecar_key = chapter.sidecar_key;
            ws.queue[i].spec.page_count = chapter.page_count;
            ws.queue[i].spec.lang_hint = chapter.lang_hint;
            return;
        }
    }
    if (ws.queue_len >= max_queue) return Error.InvalidSize;
    ws.queue[ws.queue_len] = .{
        .spec = chapter.*,
        .seq = ws.next_enqueue_seq,
    };
    ws.queue_len += 1;
    ws.next_enqueue_seq += 1;
}

/// Cancel a queued or active chapter, clearing active NV checkpoint via `hooks` if provided.
/// In-memory active state is cleared even if the checkpoint-clear callback fails; the
/// failure is recorded in `Status.last_error` and propagated so callers can retry or surface it.
pub fn cancel(work_buf: []u8, title_id: u32, chapter_order: u32, hooks: ?*const Hooks) Error!void {
    const ws = try bindInitializedMut(work_buf);
    if (ws.has_active and ws.active.title_id == title_id and ws.active.chapter_order == chapter_order) {
        clearActiveChapter(ws);
        if (hooks) |h| {
            if (h.vtable.save_checkpoint) |save_fn| {
                save_fn(h.ctx, &.{}) catch |e| {
                    ws.retry_clear_checkpoint = true;
                    ws.last_error = e;
                    return e;
                };
                ws.retry_clear_checkpoint = false;
            }
        }
        return;
    }

    var i: usize = 0;
    while (i < ws.queue_len) : (i += 1) {
        const q = ws.queue[i].spec;
        if (q.title_id == title_id and q.chapter_order == chapter_order) {
            var j: usize = i + 1;
            while (j < ws.queue_len) : (j += 1) {
                ws.queue[j - 1] = ws.queue[j];
            }
            ws.queue_len -= 1;
            return;
        }
    }
    return Error.NotFound;
}

/// Restore interrupted active chapter state from a CRC-32-checked in-progress `TRN1` checkpoint.
pub fn restoreCheckpoint(work_buf: []u8, ckpt_bytes: []const u8) Error!void {
    const ws = try bindInitializedMut(work_buf);
    const meta = try ckpt.restoreCheckpoint(ckpt_bytes, .{
        .pages = &ws.pages,
        .bubbles = &ws.bubbles,
        .line_breaks = &ws.line_breaks,
        .text_pool = &ws.text_pool,
        .glossary_tsv = &ws.glossary_buf,
    });

    if (meta.glossary_len > 0) {
        try ws.glossary_tbl.load(ws.glossary_buf[0..meta.glossary_len]);
    } else {
        ws.glossary_tbl.reset(meta.resolved_lang, meta.chapter.sidecar_key.glossary_revision);
    }

    ws.active = meta.chapter;
    ws.has_active = true;
    ws.stage = meta.stage;
    ws.resolved_lang = meta.resolved_lang;
    ws.checkpoint_seq = meta.checkpoint_seq;
    ws.pages_ocr_done = meta.pages_ocr_done;
    ws.pages_translated_done = meta.pages_translated_done;
    ws.bubble_count = meta.bubble_count;
    ws.line_break_count = meta.line_break_count;
    ws.text_pool_bytes = meta.text_pool_bytes;
    ws.glossary_len = meta.glossary_len;
    ws.state = .running;
    ws.pause_reason = .none;
    ws.last_error = null;
    ws.retry_clear_checkpoint = false;
    ws.ckpt_dirty = false;
    ws.elapsed_ms = 0;
    ws.ewma_page_ms = 0;
    removeMatchingQueueEntry(ws, &ws.active);
}

/// Inspect scheduler snapshot without mutating state.
pub fn getStatus(work_buf: []const u8) Error!Status {
    const ws = try bindInitializedConst(work_buf);
    return buildStatus(ws, ws.state);
}

/// Query queued/active state of `(title_id, chapter_order)` for reader UI badges.
pub fn queryChapter(work_buf: []const u8, title_id: u32, chapter_order: u32) Error!ChapterState {
    const ws = try bindInitializedConst(work_buf);
    if (ws.has_active and ws.active.title_id == title_id and ws.active.chapter_order == chapter_order) {
        return switch (ws.state) {
            .yielded, .paused_battery, .paused_low_space => .paused,
            .failed => .failed,
            else => .translating,
        };
    }
    var i: usize = 0;
    while (i < ws.queue_len) : (i += 1) {
        if (ws.queue[i].spec.title_id == title_id and ws.queue[i].spec.chapter_order == chapter_order) {
            return .queued;
        }
    }
    if (ws.state == .failed and ws.last_failed_title_id == title_id and ws.last_failed_chapter_order == chapter_order) {
        return .failed;
    }
    return .none;
}

fn isTransientStorageError(e: Error) bool {
    return e == Error.NoSpace or e == Error.IoError;
}

fn flushPendingCheckpointClear(ws: *Workspace, hooks: *const Hooks) void {
    if (!ws.retry_clear_checkpoint) return;
    if (hooks.vtable.save_checkpoint) |save_fn| {
        save_fn(hooks.ctx, &.{}) catch return;
    }
    ws.retry_clear_checkpoint = false;
}

/// Advance at most one scheduling decision or per-page pipeline increment.
pub fn step(
    work_buf: []u8,
    env: *const EnvState,
    hooks: *const Hooks,
) Error!Status {
    const ws = try bindInitializedMut(work_buf);
    if (env.battery_pct > 100) {
        return Error.InvalidArg;
    }

    // Retry any previously failed NV checkpoint deletion (e.g. after SD card pull during cancel/commit).
    if (!ws.has_active) {
        flushPendingCheckpointClear(ws, hooks);
    }

    if (ws.state == .failed and ws.has_active) {
        return ws.last_error orelse Error.InvalidState;
    }

    if (applyPowerAndYieldGate(ws, env)) {
        if (ws.has_active and ws.ckpt_dirty) {
            emitCheckpoint(ws, hooks) catch {};
        }
        return buildStatus(ws, ws.state);
    }

    if (!ws.has_active) {
        if (ws.queue_len == 0) {
            ws.state = .idle;
            ws.stage = .none;
            ws.pause_reason = .none;
            return buildStatus(ws, .idle);
        }
        activateNextQueued(ws);
    }

    ws.state = .running;
    ws.pause_reason = .none;
    if (env.step_elapsed_ms > 0) {
        ws.elapsed_ms +|= env.step_elapsed_ms;
        if (ws.ewma_page_ms == 0) {
            ws.ewma_page_ms = env.step_elapsed_ms;
        } else {
            ws.ewma_page_ms = @intCast((@as(u64, ws.ewma_page_ms) * 3 + env.step_elapsed_ms) / 4);
        }
    }
    advanceActiveStage(ws, hooks) catch |e| {
        if (isTransientStorageError(e)) {
            // Transient ENOSPC / I/O error: pause resumable without losing progress or wedging forever.
            ws.state = .paused_low_space;
            ws.pause_reason = .low_storage;
            ws.last_error = e;
            return buildStatus(ws, .paused_low_space);
        }
        // Permanent chapter error: record failure metadata and dequeue cleanly so subsequent chapters proceed.
        ws.last_failed_title_id = ws.active.title_id;
        ws.last_failed_chapter_order = ws.active.chapter_order;
        ws.has_active = false;
        ws.stage = .none;
        ws.state = .failed;
        ws.last_error = e;
        ws.ckpt_dirty = false;
        if (hooks.vtable.save_checkpoint) |save_fn| {
            save_fn(hooks.ctx, &.{}) catch {
                ws.retry_clear_checkpoint = true;
            };
        }
        return e;
    };

    if (!ws.has_active and ws.stage == .done) {
        const snap = buildCompletedSnapshot(ws);
        ws.stage = .none;
        ws.state = .idle;
        ws.active = .{};
        return snap;
    }

    return buildStatus(ws, ws.state);
}

fn applyPowerAndYieldGate(ws: *Workspace, env: *const EnvState) bool {
    if (ws.policy.yield_to_reader and env.reader_active) {
        ws.state = .yielded;
        ws.pause_reason = .reader_active;
        return true;
    }
    if (ws.policy.yield_to_display and env.display_busy) {
        ws.state = .yielded;
        ws.pause_reason = .display_busy;
        return true;
    }
    if (!env.charging) {
        const thresh: u16 = if (ws.battery_paused)
            @min(@as(u16, 100), @as(u16, ws.policy.battery_min_pct) + ws.policy.battery_hysteresis_pct)
        else
            ws.policy.battery_min_pct;
        if (env.battery_pct < thresh) {
            ws.battery_paused = true;
            ws.state = .paused_battery;
            ws.pause_reason = .low_battery;
            return true;
        }
    }
    ws.battery_paused = false;
    return false;
}

fn activateNextQueued(ws: *Workspace) void {
    var best_idx: usize = 0;
    var i: usize = 1;
    while (i < ws.queue_len) : (i += 1) {
        if (beatsQueueEntry(ws.queue[i], ws.queue[best_idx])) {
            best_idx = i;
        }
    }
    const chosen = ws.queue[best_idx].spec;
    var j: usize = best_idx + 1;
    while (j < ws.queue_len) : (j += 1) {
        ws.queue[j - 1] = ws.queue[j];
    }
    ws.queue_len -= 1;

    ws.active = chosen;
    ws.has_active = true;
    ws.stage = .detect_ocr;
    ws.state = .running;
    ws.pause_reason = .none;
    ws.last_error = null;
    ws.resolved_lang = .unknown;
    ws.checkpoint_seq = 0;
    ws.pages_ocr_done = 0;
    ws.pages_translated_done = 0;
    ws.bubble_count = 0;
    ws.line_break_count = 0;
    ws.text_pool_bytes = 0;
    ws.glossary_len = 0;
    ws.ckpt_dirty = false;
    ws.elapsed_ms = 0;
    ws.ewma_page_ms = 0;
    ws.glossary_tbl.reset(chosen.lang_hint, if (chosen.sidecar_key.glossary_revision == 0) 1 else chosen.sidecar_key.glossary_revision);
}

fn beatsQueueEntry(cand: QueueItem, cur: QueueItem) bool {
    if (cand.spec.unread != cur.spec.unread) return cand.spec.unread;
    if (cand.spec.chapter_order != cur.spec.chapter_order) {
        return cand.spec.chapter_order < cur.spec.chapter_order;
    }
    return cand.seq < cur.seq;
}

fn advanceActiveStage(ws: *Workspace, hooks: *const Hooks) Error!void {
    return switch (ws.stage) {
        .detect_ocr => runOcrPageStep(ws, hooks),
        .lang_glossary => runLangGlossaryStep(ws, hooks),
        .translate_fit => runTranslateFitPageStep(ws, hooks),
        .commit_sidecar => runCommitSidecarStep(ws, hooks),
        .none, .done => {},
    };
}

fn runOcrPageStep(ws: *Workspace, hooks: *const Hooks) Error!void {
    const ocr_fn = hooks.vtable.ocr_page orelse return Error.NotSupported;
    if (ws.pages_ocr_done >= ws.active.page_count) {
        ws.stage = .lang_glossary;
        return;
    }

    const pool_base: usize = ws.text_pool_bytes;
    const avail_pool = ws.text_pool[pool_base..];
    const ocr_res = try ocr_fn(
        hooks.ctx,
        &ws.active,
        ws.pages_ocr_done,
        &ws.stage_ocr_bubbles,
        avail_pool,
    );
    const pw = ocr_res.page_w;
    const ph = ocr_res.page_h;
    const bcount = ocr_res.bubble_count;
    const text_len = ocr_res.text_len;

    if (pw == 0 or ph == 0) return Error.ValidationFailed;
    if (bcount > max_page_bubbles or text_len > avail_pool.len) {
        return Error.InvalidSize;
    }
    if (@as(u32, ws.bubble_count) + bcount > max_bubbles) {
        return Error.InvalidSize;
    }

    const validated_text = avail_pool[0..text_len];
    _ = try ckpt.validateOcrBubbles(
        ws.stage_ocr_bubbles[0..bcount],
        validated_text,
        pw,
        ph,
    );

    const saved_bubbles = ws.bubble_count;
    const saved_pool = ws.text_pool_bytes;
    const saved_pages_ocr = ws.pages_ocr_done;
    const saved_stage = ws.stage;

    const first_bubble: u32 = ws.bubble_count;
    var i: usize = 0;
    while (i < bcount) : (i += 1) {
        const src = ws.stage_ocr_bubbles[i];
        ws.bubbles[ws.bubble_count] = .{
            .x = src.x,
            .y = src.y,
            .w = src.w,
            .h = src.h,
            .shape = @backingInt(src.shape),
            .text_orientation = @backingInt(src.text_orientation),
            .corner_radius = src.corner_radius,
            .reading_order = src.reading_order,
            .ocr_confidence_bps = src.ocr_confidence_bps,
            .font_size_px = 0,
            .line_count = 0,
            .first_line_break = 0,
            .source_text_off = @intCast(pool_base + src.source_off),
            .source_text_len = src.source_len,
            .english_text_off = 0,
            .english_text_len = 0,
            .bubble_flags = 0,
            .reserved = .{ 0, 0, 0 },
        };
        ws.bubble_count += 1;
    }

    ws.pages[ws.pages_ocr_done] = .{
        .page_index = ws.pages_ocr_done,
        .page_width = pw,
        .page_height = ph,
        .bubble_count = bcount,
        .first_bubble = first_bubble,
    };
    ws.text_pool_bytes = @intCast(pool_base + text_len);
    ws.pages_ocr_done += 1;
    if (ws.pages_ocr_done == ws.active.page_count) {
        ws.stage = .lang_glossary;
    }

    ws.ckpt_dirty = true;
    if (shouldCheckpointPage(ws, ws.pages_ocr_done)) {
        emitCheckpoint(ws, hooks) catch |e| {
            // Roll back page progress on transient checkpoint failure so resume retries cleanly.
            ws.bubble_count = saved_bubbles;
            ws.text_pool_bytes = saved_pool;
            ws.pages_ocr_done = saved_pages_ocr;
            ws.stage = saved_stage;
            return e;
        };
    }
}

fn runLangGlossaryStep(ws: *Workspace, hooks: *const Hooks) Error!void {
    var counts = lang.ScriptCounts{};
    var bi: usize = 0;
    while (bi < ws.bubble_count) : (bi += 1) {
        const b = ws.bubbles[bi];
        const s = ws.text_pool[b.source_text_off..][0..b.source_text_len];
        ws.slice_ptrs[bi] = s;
        const c = try lang.countScripts(s);
        counts.hangul_count +|= c.hangul_count;
        counts.kana_count +|= c.kana_count;
        counts.han_count +|= c.han_count;
        counts.other_count +|= c.other_count;
    }

    const sel = lang.selectFromCounts(ws.active.lang_hint, counts);
    ws.resolved_lang = sel.language;
    if (ws.resolved_lang != .unknown) {
        ws.active.sidecar_key.source_lang = @backingInt(sel.language);
    }

    var loaded_existing = false;
    if (hooks.vtable.load_glossary) |load_fn| {
        var load_ok = true;
        const tsv_len = load_fn(hooks.ctx, ws.active.title_id, &ws.glossary_buf) catch |e| switch (e) {
            Error.NotFound => blk: {
                load_ok = false;
                break :blk 0;
            },
            else => return e,
        };
        if (load_ok and tsv_len > 0) {
            if (tsv_len > ws.glossary_buf.len) return Error.InvalidSize;
            try ws.glossary_tbl.load(ws.glossary_buf[0..tsv_len]);
            if (ws.glossary_tbl.source_lang == .unknown and ws.resolved_lang != .unknown) {
                ws.glossary_tbl.source_lang = ws.resolved_lang;
            } else if (ws.resolved_lang != .unknown and ws.glossary_tbl.source_lang != .unknown and
                ws.glossary_tbl.source_lang != ws.resolved_lang)
            {
                return Error.ValidationFailed;
            }
            loaded_existing = true;
        }
    }

    if (!loaded_existing) {
        ws.glossary_tbl.reset(ws.resolved_lang, if (ws.active.sidecar_key.glossary_revision == 0) 1 else ws.active.sidecar_key.glossary_revision);
    }

    var added_terms: u32 = 0;
    if (ws.bubble_count > 0 and ws.resolved_lang != .unknown) {
        if (hooks.vtable.translate_term) |term_fn| {
            const cand_count = try glossary.extractCandidates(
                ws.resolved_lang,
                &ws.glossary_tbl,
                ws.slice_ptrs[0..ws.bubble_count],
                &ws.candidates,
            );

            var ci: usize = 0;
            while (ci < cand_count) : (ci += 1) {
                const cand = ws.candidates[ci];
                const eng_len = try term_fn(
                    hooks.ctx,
                    ws.resolved_lang,
                    cand.stem_slice,
                    &ws.stage_text_a,
                );
                if (eng_len == 0 or eng_len > ws.stage_text_a.len) continue;
                const eng_slice = ws.stage_text_a[0..eng_len];
                ws.glossary_tbl.upsert(cand.stem_slice, eng_slice) catch |e| switch (e) {
                    Error.InvalidSize => break,
                    else => return e,
                };
                added_terms += 1;
            }
            if (added_terms > 0) {
                ws.active.sidecar_key.glossary_revision = ws.glossary_tbl.revision;
            }
        }
    }

    if (loaded_existing and ws.glossary_tbl.revision != 0) {
        ws.active.sidecar_key.glossary_revision = ws.glossary_tbl.revision;
    }

    const saved_len = try ws.glossary_tbl.save(&ws.glossary_buf);
    ws.glossary_len = @intCast(saved_len);

    ws.stage = .translate_fit;
    return emitCheckpoint(ws, hooks);
}

fn runTranslateFitPageStep(ws: *Workspace, hooks: *const Hooks) Error!void {
    if (ws.pages_translated_done >= ws.pages_ocr_done) {
        ws.stage = .commit_sidecar;
        return;
    }

    const paint = hooks.paint orelse return Error.NotSupported;
    const page = ws.pages[ws.pages_translated_done];
    if (page.bubble_count > 0 and hooks.vtable.translate_batch == null) {
        return Error.NotSupported;
    }

    const saved_pool = ws.text_pool_bytes;
    const saved_breaks = ws.line_break_count;
    translateAndFitPageBubbles(ws, hooks, paint, page) catch |e| {
        ws.text_pool_bytes = saved_pool;
        ws.line_break_count = saved_breaks;
        resetPageFitFields(ws, page);
        return e;
    };

    const saved_tr_done = ws.pages_translated_done;
    const saved_stage = ws.stage;
    ws.pages_translated_done += 1;
    if (ws.pages_translated_done == ws.active.page_count) {
        ws.stage = .commit_sidecar;
    }
    ws.ckpt_dirty = true;
    if (shouldCheckpointPage(ws, ws.pages_translated_done)) {
        emitCheckpoint(ws, hooks) catch |e| {
            ws.pages_translated_done = saved_tr_done;
            ws.stage = saved_stage;
            ws.text_pool_bytes = saved_pool;
            ws.line_break_count = saved_breaks;
            resetPageFitFields(ws, page);
            return e;
        };
    }
}

fn translateAndFitPageBubbles(
    ws: *Workspace,
    hooks: *const Hooks,
    paint: *const overlay.Paint,
    page: sidecar.PageEntry,
) Error!void {
    if (page.bubble_count == 0) return;
    const batch_fn = hooks.vtable.translate_batch orelse return Error.NotSupported;
    const nmt_model = lang.nmtModelFor(ws.resolved_lang);
    const batch_lim: usize = if (ws.policy.nmt_batch_max == 0) default_batch else ws.policy.nmt_batch_max;

    var offset: usize = 0;
    while (offset < page.bubble_count) {
        const max_count: usize = @min(batch_lim, @as(usize, page.bubble_count) - offset);
        var src_spans: [max_batch]Span = undefined;
        var eng_spans: [max_batch]Span = undefined;
        var masked_total: usize = 0;

        var count: usize = 0;
        while (count < max_count) : (count += 1) {
            const b = ws.bubbles[@as(usize, page.first_bubble) + offset + count];
            const src_utf8 = ws.text_pool[b.source_text_off..][0..b.source_text_len];
            const masked = ws.glossary_tbl.maskText(
                src_utf8,
                ws.stage_text_a[masked_total..],
            ) catch |e| {
                // Shrink NMT batch dynamically instead of failing verbose pages (RA8FW-2139).
                if (e == Error.InvalidSize and count > 0) break;
                return e;
            };
            ws.stage_plans[count] = masked.plan;
            src_spans[count] = .{ .off = @intCast(masked_total), .len = @intCast(masked.masked_len) };
            masked_total += masked.masked_len;
        }
        var k: usize = 0;

        try batch_fn(
            hooks.ctx,
            nmt_model,
            ws.stage_text_a[0..masked_total],
            src_spans[0..count],
            &ws.stage_text_b,
            eng_spans[0..count],
        );

        k = 0;
        while (k < count) : (k += 1) {
            const b_idx = @as(usize, page.first_bubble) + offset + k;
            const span = eng_spans[k];
            const span_end: u64 = @as(u64, span.off) + span.len;
            if (span_end > ws.stage_text_b.len) return Error.ValidationFailed;
            const masked_eng = ws.stage_text_b[span.off..][0..span.len];
            const eng_len = try ws.glossary_tbl.restoreText(
                &ws.stage_plans[k],
                masked_eng,
                &ws.stage_restore,
            );
            const eng_utf8 = ws.stage_restore[0..eng_len];

            const b_ptr = &ws.bubbles[b_idx];
            var breaks_tmp: [overlay.max_lines]u16 = undefined;
            const fit = try overlay.fitText(
                paint,
                .{
                    .x = b_ptr.x,
                    .y = b_ptr.y,
                    .w = b_ptr.w,
                    .h = b_ptr.h,
                    .shape = sidecar.Shape.fromRaw(b_ptr.shape) orelse return Error.ValidationFailed,
                    .text_orientation = sidecar.TextOrientation.fromRaw(b_ptr.text_orientation) orelse return Error.ValidationFailed,
                    .corner_radius = b_ptr.corner_radius,
                },
                ws.policy.overlay_style,
                eng_utf8,
                &breaks_tmp,
            );

            if (@as(u64, ws.text_pool_bytes) + eng_len > max_text_pool) {
                return Error.InvalidSize;
            }
            if (@as(u64, ws.line_break_count) + fit.line_count > max_line_breaks) {
                return Error.InvalidSize;
            }

            const eng_off = ws.text_pool_bytes;
            if (eng_len > 0) {
                @memcpy(ws.text_pool[eng_off..][0..eng_len], eng_utf8);
                ws.text_pool_bytes += @intCast(eng_len);
            }
            const first_brk = ws.line_break_count;
            if (fit.line_count > 0) {
                @memcpy(ws.line_breaks[first_brk..][0..fit.line_count], breaks_tmp[0..fit.line_count]);
                ws.line_break_count += fit.line_count;
            }
            b_ptr.english_text_off = eng_off;
            b_ptr.english_text_len = @intCast(eng_len);
            b_ptr.font_size_px = fit.font_size_px;
            b_ptr.line_count = fit.line_count;
            b_ptr.first_line_break = first_brk;
            b_ptr.bubble_flags = if (ws.stage_plans[k].count > 0) sidecar.bflag_glossary else 0;
        }
        offset += count;
    }
}

fn resetPageFitFields(ws: *Workspace, page: sidecar.PageEntry) void {
    var i: usize = 0;
    while (i < page.bubble_count) : (i += 1) {
        const b = &ws.bubbles[@as(usize, page.first_bubble) + i];
        b.english_text_off = 0;
        b.english_text_len = 0;
        b.font_size_px = 0;
        b.line_count = 0;
        b.first_line_break = 0;
        b.bubble_flags = 0;
    }
}

fn runCommitSidecarStep(ws: *Workspace, hooks: *const Hooks) Error!void {
    const commit_fn = hooks.vtable.commit_chapter orelse return Error.NotSupported;
    const trn1_len = try sidecar.writeSidecar(
        &ws.active.sidecar_key,
        ws.pages[0..ws.pages_ocr_done],
        ws.bubbles[0..ws.bubble_count],
        ws.line_breaks[0..ws.line_break_count],
        ws.text_pool[0..ws.text_pool_bytes],
        &ws.io_buf,
    );

    try commit_fn(
        hooks.ctx,
        &ws.active,
        ws.io_buf[0..trn1_len],
        ws.glossary_buf[0..ws.glossary_len],
    );

    // Sidecar is durably committed: complete the chapter even if checkpoint-clear transiently fails (RA8FW-2138).
    ws.has_active = false;
    ws.ckpt_dirty = false;
    ws.stage = .done;
    ws.state = .completed;
    ws.last_error = null;

    if (hooks.vtable.save_checkpoint) |save_fn| {
        save_fn(hooks.ctx, &.{}) catch |e| {
            ws.retry_clear_checkpoint = true;
            ws.last_error = e;
            return;
        };
        ws.retry_clear_checkpoint = false;
    }
}

fn shouldCheckpointPage(ws: *const Workspace, done_count: u16) bool {
    const interval = ws.policy.checkpoint_interval_pages;
    if (interval <= 1) return true;
    if (done_count == 1 or done_count >= ws.active.page_count) return true;
    return (done_count % interval) == 0;
}

fn emitCheckpoint(ws: *Workspace, hooks: *const Hooks) Error!void {
    ws.checkpoint_seq +|= 1;
    const save_fn = hooks.vtable.save_checkpoint orelse {
        ws.ckpt_dirty = false;
        return;
    };
    const len = try ckpt.serializeCheckpoint(.{
        .chapter = &ws.active,
        .stage = ws.stage,
        .resolved_lang = ws.resolved_lang,
        .checkpoint_seq = ws.checkpoint_seq,
        .pages_ocr_done = ws.pages_ocr_done,
        .pages_translated_done = ws.pages_translated_done,
        .pages = ws.pages[0..ws.pages_ocr_done],
        .bubbles = ws.bubbles[0..ws.bubble_count],
        .line_breaks = ws.line_breaks[0..ws.line_break_count],
        .text_pool = ws.text_pool[0..ws.text_pool_bytes],
        .glossary_tsv = ws.glossary_buf[0..ws.glossary_len],
    }, &ws.io_buf);

    try save_fn(hooks.ctx, ws.io_buf[0..len]);
    ws.ckpt_dirty = false;
    ws.retry_clear_checkpoint = false;
}

fn clearActiveChapter(ws: *Workspace) void {
    ws.has_active = false;
    ws.state = .idle;
    ws.stage = .none;
    ws.pause_reason = .none;
    ws.last_error = null;
    ws.active = .{};
    ws.pages_ocr_done = 0;
    ws.pages_translated_done = 0;
    ws.bubble_count = 0;
    ws.line_break_count = 0;
    ws.text_pool_bytes = 0;
    ws.glossary_len = 0;
    ws.ckpt_dirty = false;
    ws.elapsed_ms = 0;
    ws.ewma_page_ms = 0;
}

fn buildStatus(ws: *const Workspace, state: State) Status {
    return statusSnapshot(ws, ws.has_active, state, ws.stage, ws.pause_reason, ws.last_error);
}

fn buildCompletedSnapshot(ws: *const Workspace) Status {
    return statusSnapshot(ws, false, .completed, .done, .none, null);
}

fn statusSnapshot(
    ws: *const Workspace,
    active_flag: bool,
    state: State,
    stage: Stage,
    pause_reason: PauseReason,
    last_error: ?Error,
) Status {
    const keep_ids = active_flag or state == .completed;
    const total_steps: u64 = @as(u64, ws.active.page_count) * 2;
    const done_steps: u64 = @as(u64, ws.pages_ocr_done) + @as(u64, ws.pages_translated_done);
    const rem_steps: u64 = if (active_flag and total_steps > done_steps) total_steps - done_steps else 0;
    const eta_ms: u64 = rem_steps *| @as(u64, ws.ewma_page_ms);
    return .{
        .active_title_id = if (keep_ids) ws.active.title_id else 0,
        .active_chapter_order = if (keep_ids) ws.active.chapter_order else 0,
        .checkpoint_seq = ws.checkpoint_seq,
        .queued_count = ws.queue_len,
        .page_count = if (keep_ids) ws.active.page_count else 0,
        .pages_ocr_done = ws.pages_ocr_done,
        .pages_translated_done = ws.pages_translated_done,
        .last_error = last_error,
        .state = state,
        .stage = stage,
        .pause_reason = pause_reason,
        .resolved_lang = ws.resolved_lang,
        .has_active = active_flag,
        .elapsed_ms = ws.elapsed_ms,
        .ewma_page_ms = ws.ewma_page_ms,
        .eta_ms = eta_ms,
    };
}

fn sameChapter(a: *const ChapterSpec, b: *const ChapterSpec) bool {
    return a.title_id == b.title_id and a.chapter_order == b.chapter_order;
}

fn removeMatchingQueueEntry(ws: *Workspace, target: *const ChapterSpec) void {
    var i: usize = 0;
    while (i < ws.queue_len) : (i += 1) {
        if (sameChapter(&ws.queue[i].spec, target)) {
            var j: usize = i + 1;
            while (j < ws.queue_len) : (j += 1) {
                ws.queue[j - 1] = ws.queue[j];
            }
            ws.queue_len -= 1;
            return;
        }
    }
}
