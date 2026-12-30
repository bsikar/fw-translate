//! SPDX-License-Identifier: MIT
//! Copyright (c) 2026 Brighton Sikarskie
//!
//! End-to-end Zig tests for `chapter_job` and `chapter_checkpoint`:
//! golden chapter TRN1 + plain UTF-8 TSV glossary + host surface overlay fitting,
//! simulated mid-chapter reset/resume via in-progress `TRN1` byte equivalence,
//! priority/coalescing, yield-to-reader/display, charge vs low-battery pausing,
//! and cancel cleanup.

const std = @import("std");
const fw_translate = @import("fw_translate");
const job = fw_translate.chapter_job;
const ckpt = fw_translate.chapter_checkpoint;
const glossary = fw_translate.glossary;
const overlay = fw_translate.overlay;
const lang = fw_translate.lang;
const sidecar = fw_translate.sidecar;
const gfx = @import("test_surface.zig");

const MockCtx = struct {
    ocr_calls: [8]u32 = @splat(0),
    term_calls: u32 = 0,
    batch_calls: u32 = 0,
    batch_items_max: u16 = 0,
    ckpt_len: usize = 0,
    ckpt_cleared: bool = false,
    ckpt_buf: [65536]u8 = undefined,
    trn1_len: usize = 0,
    trn1_buf: [65536]u8 = undefined,
    glossary_len: usize = 0,
    glossary_buf: [4096]u8 = undefined,
    fail_on_ocr_page: ?u16 = null,
    load_existing_glossary: bool = false,
};

const ja_tanaka_san = "\xe3\x82\xbf\xe3\x83\x8a\xe3\x82\xab\xe3\x81\x95\xe3\x82\x93"; // Tanaka-san in kana.
const ja_tanaka_stem = "\xe3\x82\xbf\xe3\x83\x8a\xe3\x82\xab"; // Tanaka in katakana.
const ja_wait = "\xe5\xbe\x85\xe3\x81\xa3\xe3\x81\xa6!";
const ja_run = "\xe8\xb5\xb0\xe3\x82\x8d\xe3\x81\x86!";

fn writeSrc(buf: []u8, cursor: *usize, text: []const u8) u32 {
    const off: u32 = @intCast(cursor.*);
    @memcpy(buf[off..][0..text.len], text);
    cursor.* += text.len;
    return off;
}

fn mockOcrPage(
    user: *anyopaque,
    chapter: *const job.ChapterSpec,
    page_index: u16,
    out_bubbles: []job.OcrBubble,
    out_text: []u8,
) job.Error!job.OcrPageResult {
    _ = chapter;
    const ctx: *MockCtx = @ptrCast(@alignCast(user));
    if (ctx.fail_on_ocr_page) |bad_p| {
        if (page_index == bad_p) return job.Error.InvalidState;
    }
    if (page_index < ctx.ocr_calls.len) ctx.ocr_calls[page_index] += 1;

    var cur: usize = 0;
    var bubble_count: u16 = 0;

    switch (page_index) {
        0 => {
            const s0 = ja_tanaka_san ++ " " ++ ja_wait;
            const s1 = ja_run;
            const off0 = writeSrc(out_text, &cur, s0);
            const off1 = writeSrc(out_text, &cur, s1);
            out_bubbles[0] = .{
                .x = 20,
                .y = 20,
                .w = 180,
                .h = 90,
                .shape = .rounded_rect,
                .text_orientation = .horizontal,
                .corner_radius = 10,
                .reading_order = 0,
                .ocr_confidence_bps = 9400,
                .source_off = off0,
                .source_len = @intCast(s0.len),
            };
            out_bubbles[1] = .{
                .x = 220,
                .y = 20,
                .w = 60,
                .h = 180,
                .shape = .ellipse,
                .text_orientation = .vertical_rl,
                .corner_radius = 0,
                .reading_order = 1,
                .ocr_confidence_bps = 8950,
                .source_off = off1,
                .source_len = @intCast(s1.len),
            };
            bubble_count = 2;
        },
        1 => {
            // Pure artwork spread with zero speech bubbles.
            bubble_count = 0;
        },
        else => {
            const s2 = ja_tanaka_san;
            const off2 = writeSrc(out_text, &cur, s2);
            out_bubbles[0] = .{
                .x = 40,
                .y = 30,
                .w = 200,
                .h = 100,
                .shape = .cloud,
                .text_orientation = .horizontal,
                .corner_radius = 0,
                .reading_order = 0,
                .ocr_confidence_bps = 9750,
                .source_off = off2,
                .source_len = @intCast(s2.len),
            };
            bubble_count = 1;
        },
    }
    return .{
        .page_w = 320,
        .page_h = 240,
        .bubble_count = bubble_count,
        .text_len = cur,
    };
}

fn mockTranslateTerm(
    user: *anyopaque,
    source_lang: sidecar.Language,
    src_utf8: []const u8,
    out_eng: []u8,
) job.Error!usize {
    _ = source_lang;
    const ctx: *MockCtx = @ptrCast(@alignCast(user));
    ctx.term_calls += 1;
    const eng = if (std.mem.eql(u8, src_utf8, ja_tanaka_stem)) "Tanaka" else "Ally";
    if (eng.len > out_eng.len) return job.Error.InvalidSize;
    @memcpy(out_eng[0..eng.len], eng);
    return eng.len;
}

fn mockTranslateBatch(
    user: *anyopaque,
    nmt_model: lang.NmtModel,
    src_buf: []const u8,
    src_spans: []const job.Span,
    out_eng_buf: []u8,
    out_eng_spans: []job.Span,
) job.Error!void {
    _ = nmt_model;
    const ctx: *MockCtx = @ptrCast(@alignCast(user));
    ctx.batch_calls += 1;
    ctx.batch_items_max = @max(ctx.batch_items_max, @as(u16, @intCast(src_spans.len)));

    var cursor: usize = 0;
    for (src_spans, out_eng_spans) |sp, *out_sp| {
        const s = src_buf[sp.off..][0..sp.len];
        var tmp: [256]u8 = undefined;
        const translated = if (std.mem.startsWith(u8, s, "__G00__")) blk: {
            if (std.mem.indexOf(u8, s, ja_wait) != null) {
                break :blk std.fmt.bufPrint(&tmp, "__G00__, wait for me!", .{}) catch unreachable;
            }
            break :blk std.fmt.bufPrint(&tmp, "__G00__!", .{}) catch unreachable;
        } else blk: {
            break :blk "Run now!";
        };
        if (cursor + translated.len > out_eng_buf.len) return job.Error.InvalidSize;
        @memcpy(out_eng_buf[cursor..][0..translated.len], translated);
        out_sp.* = .{ .off = @intCast(cursor), .len = @intCast(translated.len) };
        cursor += translated.len;
    }
}

fn mockSaveCheckpoint(
    user: *anyopaque,
    ckpt_bytes: []const u8,
) job.Error!void {
    const ctx: *MockCtx = @ptrCast(@alignCast(user));
    if (ckpt_bytes.len == 0) {
        ctx.ckpt_len = 0;
        ctx.ckpt_cleared = true;
        return;
    }
    if (ckpt_bytes.len > ctx.ckpt_buf.len) return job.Error.InvalidSize;
    @memcpy(ctx.ckpt_buf[0..ckpt_bytes.len], ckpt_bytes);
    ctx.ckpt_len = ckpt_bytes.len;
    ctx.ckpt_cleared = false;
}

fn mockCommitChapter(
    user: *anyopaque,
    chapter: *const job.ChapterSpec,
    trn1_bytes: []const u8,
    glossary_tsv_bytes: []const u8,
) job.Error!void {
    _ = chapter;
    const ctx: *MockCtx = @ptrCast(@alignCast(user));
    if (trn1_bytes.len > ctx.trn1_buf.len or glossary_tsv_bytes.len > ctx.glossary_buf.len) return job.Error.InvalidSize;
    @memcpy(ctx.trn1_buf[0..trn1_bytes.len], trn1_bytes);
    ctx.trn1_len = trn1_bytes.len;
    if (glossary_tsv_bytes.len > 0) @memcpy(ctx.glossary_buf[0..glossary_tsv_bytes.len], glossary_tsv_bytes);
    ctx.glossary_len = glossary_tsv_bytes.len;
}

const mock_full_vtable: job.Hooks.VTable = .{
    .ocr_page = mockOcrPage,
    .translate_term = mockTranslateTerm,
    .translate_batch = mockTranslateBatch,
    .save_checkpoint = mockSaveCheckpoint,
    .commit_chapter = mockCommitChapter,
};

const mock_cancel_vtable: job.Hooks.VTable = .{
    .ocr_page = mockOcrPage,
    .translate_batch = mockTranslateBatch,
    .save_checkpoint = mockSaveCheckpoint,
    .commit_chapter = mockCommitChapter,
};

fn testChapterSpec(title_id: u32, order: u32, unread: bool, pages: u16) job.ChapterSpec {
    return .{
        .sidecar_key = .{
            .chapter_hash = @splat(@intCast(order + 1)),
            .detector_model_version = 1,
            .ocr_model_version = 2,
            .nmt_model_version = 3,
            .glossary_revision = 1,
            .source_lang = @backingInt(sidecar.Language.unknown),
            .reserved = .{ 0, 0, 0 },
        },
        .title_id = title_id,
        .chapter_order = order,
        .page_count = pages,
        .lang_hint = .unknown,
        .unread = unread,
        .trigger = .mdl_download,
    };
}

fn runSurfaceOverlayPaint(surf: *gfx.Surface) overlay.Paint {
    return gfx.paintTable(gfx.Surface, surf, &gfx.Capabilities.desktop_argb8888);
}

test "golden chapter end-to-end translates, builds TSV glossary, fits overlay, and renders TRN1" {
    const work_bytes = job.requiredWorkBytes();
    const work = try std.testing.allocator.alloc(u8, work_bytes);
    defer std.testing.allocator.free(work);

    var surf = try gfx.Surface.init(std.testing.allocator, 320, 240, 0x405060);
    defer surf.deinit(std.testing.allocator);
    const paint = runSurfaceOverlayPaint(&surf);

    var ctx = MockCtx{};
    const hooks = job.Hooks{
        .ctx = &ctx,
        .vtable = &mock_full_vtable,
        .paint = &paint,
    };

    const policy = job.Policy{};
    try job.init(work, &policy);
    const ch = testChapterSpec(42, 1, true, 3);
    try job.enqueue(work, &ch);

    const env = job.EnvState{ .battery_pct = 80, .charging = false, .reader_active = false, .display_busy = false };
    var st: job.Status = .{};
    var steps: usize = 0;
    while (steps < 16) : (steps += 1) {
        st = try job.step(work, &env, &hooks);
        if (st.state == job.State.completed) break;
    }
    try std.testing.expectEqual(job.State.completed, st.state);
    try std.testing.expect(ctx.ckpt_cleared);
    try std.testing.expectEqual(@as(u16, 2), ctx.batch_items_max);
    try std.testing.expectEqual(@as(u32, 1), ctx.term_calls);

    // Committed glossary is plain UTF-8 TSV.
    const gview = try glossary.GlossaryView.open(ctx.glossary_buf[0..ctx.glossary_len]);
    try std.testing.expectEqualStrings("Tanaka", (try gview.lookup(ja_tanaka_stem)).?);

    const view = try sidecar.SidecarView.open(ctx.trn1_buf[0..ctx.trn1_len]);
    try std.testing.expect(!view.isInProgress());
    try std.testing.expectEqual(@as(u16, 3), view.header.page_count);
    try std.testing.expectEqual(@as(u32, 3), view.header.bubble_count);
    try std.testing.expectEqual(@backingInt(sidecar.Language.japanese), view.header.key.source_lang);
    try std.testing.expectEqualStrings("Tanaka-san, wait for me!", try view.englishText(0));
    try std.testing.expectEqualStrings("Run now!", try view.englishText(1));
    try std.testing.expectEqualStrings("Tanaka-san!", try view.englishText(2));

    var dmg: [8]overlay.Rect = undefined;
    const dmg_n = try overlay.renderPage(&paint, ctx.trn1_buf[0..ctx.trn1_len], 0, policy.overlay_style, &dmg);
    try std.testing.expectEqual(@as(usize, 2), dmg_n);
    try std.testing.expectEqual(@as(u32, 0xFFFFFFFF), surf.pixels[35 * 320 + 60]);
    try std.testing.expectEqual(@as(u32, 0xFF405060), surf.pixels[2 * 320 + 2]);
}

test "mid-chapter reset-resume via in-progress TRN1 matches golden TRN1 byte-for-byte" {
    const work_bytes = job.requiredWorkBytes();
    const work = try std.testing.allocator.alloc(u8, work_bytes);
    defer std.testing.allocator.free(work);
    const work2 = try std.testing.allocator.alloc(u8, work_bytes);
    defer std.testing.allocator.free(work2);

    var surf = try gfx.Surface.init(std.testing.allocator, 320, 240, 0x405060);
    defer surf.deinit(std.testing.allocator);
    const paint = runSurfaceOverlayPaint(&surf);

    var golden_ctx = MockCtx{};
    const golden_hooks = job.Hooks{
        .ctx = &golden_ctx,
        .vtable = &mock_full_vtable,
        .paint = &paint,
    };

    const policy = job.Policy{};
    const env = job.EnvState{ .battery_pct = 90 };
    const ch = testChapterSpec(99, 7, true, 3);

    var saved_ckpts: [3][8192]u8 = undefined;
    var saved_lens: [3]usize = @splat(0);
    const target_stages = [_]struct { ocr: u16, tr: u16, st: job.Stage }{
        .{ .ocr = 1, .tr = 0, .st = .detect_ocr },
        .{ .ocr = 3, .tr = 0, .st = .translate_fit },
        .{ .ocr = 3, .tr = 1, .st = .translate_fit },
    };

    try job.init(work, &policy);
    try job.enqueue(work, &ch);
    var st: job.Status = .{};
    while (true) {
        st = try job.step(work, &env, &golden_hooks);
        for (target_stages, 0..) |ts, idx| {
            if (st.pages_ocr_done == ts.ocr and st.pages_translated_done == ts.tr and st.stage == ts.st and saved_lens[idx] == 0) {
                @memcpy(saved_ckpts[idx][0..golden_ctx.ckpt_len], golden_ctx.ckpt_buf[0..golden_ctx.ckpt_len]);
                saved_lens[idx] = golden_ctx.ckpt_len;
            }
        }
        if (st.state == job.State.completed) break;
    }

    // Checkpoints are valid in-progress TRN1 sidecars (never TRJC) and rejected by overlay.renderPage.
    for (saved_lens, 0..) |clen, idx| {
        try std.testing.expectEqualSlices(u8, "TRN1", saved_ckpts[idx][0..4]);
        const cview = try sidecar.SidecarView.open(saved_ckpts[idx][0..clen]);
        try std.testing.expect(cview.isInProgress());
    }
    var dmg_tmp: [4]overlay.Rect = undefined;
    try std.testing.expectError(
        error.InvalidState,
        overlay.renderPage(&paint, saved_ckpts[0][0..saved_lens[0]], 0, policy.overlay_style, &dmg_tmp),
    );

    // Tampered checkpoint fails closed with CrcMismatch before altering active state.
    saved_ckpts[0][saved_lens[0] - 1] ^= 0x55;
    try std.testing.expectError(job.Error.CrcMismatch, job.restoreCheckpoint(work, saved_ckpts[0][0..saved_lens[0]]));
    saved_ckpts[0][saved_lens[0] - 1] ^= 0x55;

    for (target_stages, 0..) |ts, idx| {
        @memset(work2, 0xAA);
        try job.init(work2, &policy);
        try job.restoreCheckpoint(work2, saved_ckpts[idx][0..saved_lens[idx]]);

        var res_ctx = MockCtx{};
        const res_hooks = job.Hooks{
            .ctx = &res_ctx,
            .vtable = &mock_full_vtable,
            .paint = &paint,
        };
        var rst: job.Status = .{};
        var guard: usize = 0;
        while (guard < 16) : (guard += 1) {
            rst = try job.step(work2, &env, &res_hooks);
            if (rst.state == job.State.completed) break;
        }
        try std.testing.expectEqual(job.State.completed, rst.state);

        // Already-checkpointed pages are not re-OCRed after reboot.
        var p: u16 = 0;
        while (p < ts.ocr) : (p += 1) {
            try std.testing.expectEqual(@as(u32, 0), res_ctx.ocr_calls[p]);
        }
        if (ts.st == .translate_fit) {
            try std.testing.expectEqual(@as(u32, 0), res_ctx.term_calls);
        }

        try std.testing.expectEqualSlices(u8, golden_ctx.trn1_buf[0..golden_ctx.trn1_len], res_ctx.trn1_buf[0..res_ctx.trn1_len]);
        try std.testing.expectEqualSlices(u8, golden_ctx.glossary_buf[0..golden_ctx.glossary_len], res_ctx.glossary_buf[0..res_ctx.glossary_len]);
    }
}

test "queue selects unread chapters in order without preempting active chapter, and coalesces" {
    const work_bytes = job.requiredWorkBytes();
    const work = try std.testing.allocator.alloc(u8, work_bytes);
    defer std.testing.allocator.free(work);

    var surf = try gfx.Surface.init(std.testing.allocator, 320, 240, 0xFFFFFF);
    defer surf.deinit(std.testing.allocator);
    const paint = runSurfaceOverlayPaint(&surf);

    var ctx = MockCtx{};
    const hooks = job.Hooks{
        .ctx = &ctx,
        .vtable = &mock_full_vtable,
        .paint = &paint,
    };

    try job.init(work, &.{});
    try job.enqueue(work, &testChapterSpec(10, 5, false, 1));
    var user_ch4 = testChapterSpec(10, 4, true, 1);
    user_ch4.trigger = .user_request;
    try job.enqueue(work, &user_ch4);
    try job.enqueue(work, &testChapterSpec(10, 2, true, 2));
    try job.enqueue(work, &testChapterSpec(10, 2, true, 2)); // Duplicate coalesces.

    const env = job.EnvState{ .battery_pct = 90 };
    var st: job.Status = .{};
    st = try job.getStatus(work);
    try std.testing.expectEqual(@as(u16, 3), st.queued_count);

    // First step activates unread lowest order (chapter 2).
    st = try job.step(work, &env, &hooks);
    try std.testing.expectEqual(@as(u32, 2), st.active_chapter_order);
    try std.testing.expectEqual(job.ChapterState.translating, try job.queryChapter(work, 10, 2));
    try std.testing.expectEqual(job.ChapterState.queued, try job.queryChapter(work, 10, 4));

    // Late arrival of chapter 1 (unread) does not preempt active chapter 2.
    try job.enqueue(work, &testChapterSpec(10, 1, true, 1));
    try std.testing.expectEqual(job.ChapterState.queued, try job.queryChapter(work, 10, 1));

    var order_log: [4]u32 = undefined;
    var done_n: usize = 0;
    var last_order: u32 = st.active_chapter_order;
    var guard: usize = 0;
    while (guard < 40) : (guard += 1) {
        st = try job.step(work, &env, &hooks);
        if (st.state == job.State.completed) {
            order_log[done_n] = last_order;
            done_n += 1;
            if (done_n == 4) break;
        } else if (st.has_active) {
            last_order = st.active_chapter_order;
        }
    }
    try std.testing.expectEqual(@as(usize, 4), done_n);
    try std.testing.expectEqualSlices(u32, &[_]u32{ 2, 1, 4, 5 }, &order_log);
}

test "yields to reader/display, pauses below battery threshold on battery, and runs freely on charge" {
    const work_bytes = job.requiredWorkBytes();
    const work = try std.testing.allocator.alloc(u8, work_bytes);
    defer std.testing.allocator.free(work);

    var surf = try gfx.Surface.init(std.testing.allocator, 320, 240, 0xFFFFFF);
    defer surf.deinit(std.testing.allocator);
    const paint = runSurfaceOverlayPaint(&surf);

    var ctx = MockCtx{};
    const hooks = job.Hooks{
        .ctx = &ctx,
        .vtable = &mock_full_vtable,
        .paint = &paint,
    };

    const policy = job.Policy{
        .battery_min_pct = 25,
        .battery_hysteresis_pct = 5,
    };
    try job.init(work, &policy);
    try job.enqueue(work, &testChapterSpec(3, 1, true, 3));

    var st: job.Status = .{};
    st = try job.step(work, &.{ .battery_pct = 50 }, &hooks);
    try std.testing.expectEqual(@as(u16, 1), st.pages_ocr_done);

    st = try job.step(work, &.{ .battery_pct = 50, .reader_active = true }, &hooks);
    try std.testing.expectEqual(job.State.yielded, st.state);
    try std.testing.expectEqual(job.PauseReason.reader_active, st.pause_reason);
    try std.testing.expectEqual(@as(u16, 1), st.pages_ocr_done);
    try std.testing.expectEqual(job.ChapterState.paused, try job.queryChapter(work, 3, 1));

    st = try job.step(work, &.{ .battery_pct = 50, .display_busy = true }, &hooks);
    try std.testing.expectEqual(job.State.yielded, st.state);
    try std.testing.expectEqual(job.PauseReason.display_busy, st.pause_reason);
    try std.testing.expectEqual(@as(u16, 1), st.pages_ocr_done);

    st = try job.step(work, &.{ .battery_pct = 24, .charging = false }, &hooks);
    try std.testing.expectEqual(job.State.paused_battery, st.state);
    try std.testing.expectEqual(job.PauseReason.low_battery, st.pause_reason);
    st = try job.step(work, &.{ .battery_pct = 28, .charging = false }, &hooks);
    try std.testing.expectEqual(job.State.paused_battery, st.state);
    try std.testing.expectEqual(@as(u16, 1), st.pages_ocr_done);

    st = try job.step(work, &.{ .battery_pct = 12, .charging = true }, &hooks);
    try std.testing.expectEqual(job.State.running, st.state);
    try std.testing.expectEqual(@as(u16, 2), st.pages_ocr_done);
}

test "chapter_job handles unaligned workspace buffer and cancel cleanup" {
    const work_bytes = job.requiredWorkBytes();
    try std.testing.expect(work_bytes > 0);

    const raw = try std.testing.allocator.alloc(u8, work_bytes + 1);
    defer std.testing.allocator.free(raw);
    const work = raw[1..];

    var surf = try gfx.Surface.init(std.testing.allocator, 320, 240, 0xFFFFFF);
    defer surf.deinit(std.testing.allocator);
    const paint = runSurfaceOverlayPaint(&surf);

    var ctx = MockCtx{};
    const hooks = job.Hooks{
        .ctx = &ctx,
        .vtable = &mock_cancel_vtable,
        .paint = &paint,
    };

    const pol = job.Policy{};
    try job.init(work, &pol);

    const ch1 = testChapterSpec(77, 1, true, 2);
    const ch2 = testChapterSpec(77, 2, true, 1);
    try job.enqueue(work, &ch1);
    try job.enqueue(work, &ch2);

    var st: job.Status = .{};
    const env = job.EnvState{ .battery_pct = 90 };
    st = try job.step(work, &env, &hooks);
    try std.testing.expect(ctx.ckpt_len > 0);

    try std.testing.expectEqual(job.ChapterState.translating, try job.queryChapter(work, 77, 1));

    try job.cancel(work, 77, 1, &hooks);
    try std.testing.expect(ctx.ckpt_cleared);
    st = try job.getStatus(work);
    try std.testing.expectEqual(false, st.has_active);
    try std.testing.expectEqual(@as(u16, 1), st.queued_count);
}

test "checkpoint restore rejects mid-UTF-8 line break and duplicate reading_order" {
    const spec = ckpt.ChapterSpec{
        .sidecar_key = .{
            .chapter_hash = @splat(0x55),
            .detector_model_version = 1,
            .ocr_model_version = 1,
            .nmt_model_version = 1,
            .glossary_revision = 1,
            .source_lang = 1,
        },
        .page_count = 1,
        .lang_hint = .korean,
        .unread = false,
        .trigger = .mdl_download,
    };
    const pages = [_]sidecar.PageEntry{.{
        .page_index = 0,
        .bubble_count = 2,
        .first_bubble = 0,
        .page_width = 400,
        .page_height = 600,
    }};
    // Bubble 0 has a 3-byte UTF-8 em-dash (bytes 1..4) in "a\xe2\x80\x94b".
    const eng0 = "a\xe2\x80\x94b";
    const eng1 = "ok";
    const pool = "s0" ++ eng0 ++ "s1" ++ eng1;
    const bubbles = [_]sidecar.BubbleRecord{
        .{
            .x = 10,
            .y = 10,
            .w = 100,
            .h = 40,
            .shape = 0,
            .text_orientation = 0,
            .reading_order = 0,
            .ocr_confidence_bps = 9000,
            .source_text_off = 0,
            .source_text_len = 2,
            .english_text_off = 2,
            .english_text_len = eng0.len,
            .font_size_px = 14,
            .line_count = 2,
            .first_line_break = 0,
            .corner_radius = 0,
            .reserved = .{ 0, 0, 0 },
        },
        .{
            .x = 10,
            .y = 60,
            .w = 100,
            .h = 40,
            .shape = 0,
            .text_orientation = 0,
            .reading_order = 1,
            .ocr_confidence_bps = 9000,
            .source_text_off = 2 + eng0.len,
            .source_text_len = 2,
            .english_text_off = 4 + eng0.len,
            .english_text_len = eng1.len,
            .font_size_px = 14,
            .line_count = 1,
            .first_line_break = 2,
            .corner_radius = 0,
            .reserved = .{ 0, 0, 0 },
        },
    };
    const breaks = [_]u16{ 1, eng0.len, eng1.len };
    const tsv = "# lang: ko\n";

    var wire: [2048]u8 = undefined;
    const wire_len = try ckpt.serializeCheckpoint(.{
        .chapter = &spec,
        .stage = .translate_fit,
        .resolved_lang = .korean,
        .checkpoint_seq = 1,
        .pages_ocr_done = 1,
        .pages_translated_done = 1,
        .pages = &pages,
        .bubbles = &bubbles,
        .line_breaks = &breaks,
        .text_pool = pool,
        .glossary_tsv = tsv,
    }, &wire);

    var out_pages: [4]sidecar.PageEntry = undefined;
    var out_bubbles: [4]sidecar.BubbleRecord = undefined;
    var out_breaks: [8]u16 = undefined;
    var out_pool: [64]u8 = undefined;
    var out_tsv: [128]u8 = undefined;
    const dst = ckpt.RestoreTarget{
        .pages = &out_pages,
        .bubbles = &out_bubbles,
        .line_breaks = &out_breaks,
        .text_pool = &out_pool,
        .glossary_tsv = &out_tsv,
    };

    // Uncorrupted in-progress TRN1 checkpoint restores cleanly.
    _ = try ckpt.restoreCheckpoint(wire[0..wire_len], dst);

    const bub_off = sidecar.header_bytes + sidecar.page_bytes;
    const breaks_off = bub_off + bubbles.len * sidecar.bubble_bytes;

    // 1. Corrupt first line break to byte 2 (middle of 3-byte UTF-8 sequence) + recompute CRC32.
    var bad_utf8: [2048]u8 = undefined;
    @memcpy(bad_utf8[0..wire_len], wire[0..wire_len]);
    std.mem.writeInt(u16, bad_utf8[breaks_off..][0..2], 2, .little);
    std.mem.writeInt(u32, bad_utf8[12..16], 0, .little);
    std.mem.writeInt(u32, bad_utf8[12..16], std.hash.Crc32.hash(bad_utf8[0..wire_len]), .little);
    try std.testing.expectError(error.InvalidArg, ckpt.restoreCheckpoint(bad_utf8[0..wire_len], dst));

    // 2. Corrupt bubble 1 reading_order to duplicate 0 + recompute CRC32.
    var dup_ord: [2048]u8 = undefined;
    @memcpy(dup_ord[0..wire_len], wire[0..wire_len]);
    std.mem.writeInt(u16, dup_ord[bub_off + sidecar.bubble_bytes + 12 ..][0..2], 0, .little);
    std.mem.writeInt(u32, dup_ord[12..16], 0, .little);
    std.mem.writeInt(u32, dup_ord[12..16], std.hash.Crc32.hash(dup_ord[0..wire_len]), .little);
    try std.testing.expectError(error.InvalidArg, ckpt.restoreCheckpoint(dup_ord[0..wire_len], dst));
}

fn mockFailClearCheckpoint(
    user: *anyopaque,
    ckpt_bytes: []const u8,
) job.Error!void {
    if (ckpt_bytes.len == 0) return job.Error.InvalidState;
    return mockSaveCheckpoint(user, ckpt_bytes);
}

const mock_fail_clear_vtable: job.Hooks.VTable = .{
    .ocr_page = mockOcrPage,
    .translate_batch = mockTranslateBatch,
    .save_checkpoint = mockFailClearCheckpoint,
    .commit_chapter = mockCommitChapter,
};

test "chapter_job cancel propagates checkpoint clear failure and records last_error" {
    const work_bytes = job.requiredWorkBytes();
    const work = try std.testing.allocator.alloc(u8, work_bytes);
    defer std.testing.allocator.free(work);

    var surf = try gfx.Surface.init(std.testing.allocator, 320, 240, 0xFFFFFF);
    defer surf.deinit(std.testing.allocator);
    const paint = runSurfaceOverlayPaint(&surf);

    var ctx = MockCtx{};
    const hooks = job.Hooks{
        .ctx = &ctx,
        .vtable = &mock_fail_clear_vtable,
        .paint = &paint,
    };

    const pol = job.Policy{};
    try job.init(work, &pol);

    const ch = testChapterSpec(88, 1, true, 2);
    try job.enqueue(work, &ch);

    const env = job.EnvState{ .battery_pct = 90 };
    _ = try job.step(work, &env, &hooks);
    try std.testing.expect(ctx.ckpt_len > 0);

    try std.testing.expectError(job.Error.InvalidState, job.cancel(work, 88, 1, &hooks));
    try std.testing.expect(!ctx.ckpt_cleared);
    const st = try job.getStatus(work);
    try std.testing.expectEqual(false, st.has_active);
    try std.testing.expectEqual(job.State.idle, st.state);
    try std.testing.expectEqual(@as(?job.Error, job.Error.InvalidState), st.last_error);
}

fn mockEnospcSaveCheckpoint(_: *anyopaque, ckpt_bytes: []const u8) job.Error!void {
    if (ckpt_bytes.len > 0) return job.Error.NoSpace;
}

test "chapter_job post-commit checkpoint clear failure completes chapter and ENOSPC pauses resumable (RA8FW-2138, 2518)" {
    const work_bytes = job.requiredWorkBytes();
    const work = try std.testing.allocator.alloc(u8, work_bytes);
    defer std.testing.allocator.free(work);

    var surf = try gfx.Surface.init(std.testing.allocator, 320, 240, 0xFFFFFF);
    defer surf.deinit(std.testing.allocator);
    const paint = runSurfaceOverlayPaint(&surf);

    // 1. Post-commit checkpoint-clear failure must still complete chapter (not wedge .failed / .translating).
    var ctx = MockCtx{};
    const hooks_fail_clear = job.Hooks{
        .ctx = &ctx,
        .vtable = &mock_fail_clear_vtable,
        .paint = &paint,
    };
    const pol = job.Policy{ .checkpoint_interval_pages = 4 };
    try job.init(work, &pol);
    const ch = testChapterSpec(101, 1, true, 2);
    try job.enqueue(work, &ch);
    const env = job.EnvState{ .battery_pct = 90, .step_elapsed_ms = 50 };
    var completed = false;
    var guard: usize = 0;
    while (guard < 32) : (guard += 1) {
        const st = try job.step(work, &env, &hooks_fail_clear);
        if (st.state == .completed) {
            completed = true;
            try std.testing.expectEqual(false, st.has_active);
            break;
        }
    }
    try std.testing.expect(completed);
    try std.testing.expectEqual(job.ChapterState.none, try job.queryChapter(work, 101, 1));

    // 2. Transient NoSpace on checkpoint write pauses resumable (.paused_low_space) rather than wedging .failed.
    const enospc_vt = job.Hooks.VTable{
        .ocr_page = mockOcrPage,
        .translate_batch = mockTranslateBatch,
        .save_checkpoint = mockEnospcSaveCheckpoint,
        .commit_chapter = mockCommitChapter,
    };
    const hooks_enospc = job.Hooks{ .ctx = &ctx, .vtable = &enospc_vt, .paint = &paint };
    try job.init(work, &pol);
    const ch2 = testChapterSpec(102, 1, true, 2);
    try job.enqueue(work, &ch2);
    const st_pause = try job.step(work, &env, &hooks_enospc);
    try std.testing.expectEqual(job.State.paused_low_space, st_pause.state);
    try std.testing.expectEqual(job.PauseReason.low_storage, st_pause.pause_reason);
    try std.testing.expectEqual(job.ChapterState.paused, try job.queryChapter(work, 102, 1));
    try std.testing.expectEqual(@as(u16, 0), st_pause.pages_ocr_done);
}
