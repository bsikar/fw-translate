//! SPDX-License-Identifier: MIT
//! Copyright (c) 2026 Brighton Sikarskie
//!
//! Host evaluation pipeline running float reference, quantized int8 (`fw_translate`),
//! and optional emulator prediction scoring across `ja`, `zh`, and `ko` corpus pages.

const std = @import("std");
const fw = @import("fw_translate");
const det_mod = fw.detector_post;
const ctc_mod = fw.ctc_decode;
const tok_mod = fw.tokenizer;
const marian_mod = fw.marian;
const marian_cont = fw.marian_container;
const lang_mod = fw.lang;
const corpus = @import("corpus.zig");
const fixtures = @import("fixtures.zig");
const metrics = @import("metrics.zig");

/// Per-language, per-mode evaluation scores.
pub const LangSummary = struct {
    lang: []const u8,
    pages: u32 = 0,
    bubbles: u32 = 0,
    det: metrics.DetMetrics = .{},
    ocr_edits: u64 = 0,
    ocr_ref_cps: u64 = 0,
    chrf: metrics.ChrFAccum = .{},
    bleu: metrics.BleuAccum = .{},
    weight_bytes_read: u64 = 0,
    furigana_dropped: u32 = 0,

    pub fn ocrCer(self: LangSummary) f64 {
        if (self.ocr_ref_cps == 0) return if (self.ocr_edits == 0) 0.0 else 1.0;
        return @as(f64, @floatFromInt(self.ocr_edits)) / @as(f64, @floatFromInt(self.ocr_ref_cps));
    }
};

pub const Mode = enum {
    float_ref,
    host_i8,
    emulator,

    pub fn label(self: Mode) []const u8 {
        return switch (self) {
            .float_ref => "float",
            .host_i8 => "host_i8",
            .emulator => "emulator",
        };
    }
};

pub const EvalRow = struct {
    lang: []const u8,
    mode: Mode,
    pages: u32,
    bubbles: u32,
    det_precision: f64,
    det_recall: f64,
    det_f1: f64,
    ocr_cer: f64,
    nmt_chrf: f64,
    nmt_bleu4: f64,
    weight_bytes: u64,
    furigana_dropped: u32,
};

pub const EvalReport = struct {
    allocator: std.mem.Allocator,
    has_emulator: bool,
    rows: []EvalRow,

    pub fn deinit(self: *EvalReport) void {
        self.allocator.free(self.rows);
    }
};

fn ocrModelForLang(lang: []const u8) u8 {
    if (std.mem.eql(u8, lang, "ja")) return @backingInt(lang_mod.OcrModel.japanese);
    if (std.mem.eql(u8, lang, "zh")) return @backingInt(lang_mod.OcrModel.chinese);
    return @backingInt(lang_mod.OcrModel.korean);
}

fn evalPageDet(
    allocator: std.mem.Allocator,
    page: corpus.PageSpec,
    mode: Mode,
) !struct { det: metrics.DetMetrics, furigana_dropped: u32 } {
    var maps = try fixtures.buildDetMaps(allocator, page);
    defer maps.deinit(allocator);

    const max_comps: u16 = 32;
    const work_bytes = det_mod.minWorkBytes(page.det_map_width, max_comps) catch return error.TranslateDetWorkFailed;

    const work_buf = try allocator.alloc(u8, work_bytes);
    defer allocator.free(work_buf);
    @memset(work_buf, 0);

    const reading_order: det_mod.ReadingOrder = if (std.mem.eql(u8, page.layout, "manga_rtl"))
        .manga_rtl
    else
        .webtoon_ttb;

    const cfg = det_mod.DetCfg{
        .map_width = page.det_map_width,
        .map_height = page.det_map_height,
        .page_width = page.page_width,
        .page_height = page.page_height,
        .min_comp_area = 2,
        .reading_order = reading_order,
        .flags = det_mod.flag_drop_furigana,
        .max_components = max_comps,
    };

    var lines: [max_comps]det_mod.DetLine = @splat(.{});
    var bubbles: [max_comps]det_mod.DetBubble = @splat(.{});

    const summary = switch (mode) {
        .float_ref => det_mod.postProcessF32(
            maps.f32_map,
            null,
            cfg,
            work_buf,
            &lines,
            &bubbles,
        ) catch return error.TranslateDetFailed,
        .host_i8 => det_mod.postProcessI8(
            maps.i8_map,
            maps.text_scale,
            maps.text_zp,
            null,
            1.0,
            0,
            cfg,
            work_buf,
            &lines,
            &bubbles,
        ) catch return error.TranslateDetFailed,
        .emulator => unreachable,
    };

    var pred_boxes: std.ArrayList(metrics.Box) = .empty;
    defer pred_boxes.deinit(allocator);
    for (bubbles[0..summary.bubble_count]) |b| {
        try pred_boxes.append(allocator, .{ .x = b.x, .y = b.y, .w = b.w, .h = b.h });
    }

    var ref_boxes: std.ArrayList(metrics.Box) = .empty;
    defer ref_boxes.deinit(allocator);
    for (page.bubbles) |b| try ref_boxes.append(allocator, b.box());

    const det_res = try metrics.scoreDetection(allocator, pred_boxes.items, ref_boxes.items, 0.5);
    return .{ .det = det_res, .furigana_dropped = summary.dropped_furigana };
}

fn evalBubbleOcrAndNmt(
    allocator: std.mem.Allocator,
    lang: []const u8,
    bubble: corpus.BubbleSpec,
    mode: Mode,
    summary: *LangSummary,
) !void {
    // 1. OCR stage via `ctc_decode`.
    var ocr_case = try fixtures.buildOcrCase(allocator, lang, bubble);
    defer ocr_case.deinit(allocator);

    const charset = ctc_mod.CharsetView.open(ocr_case.tchr_buf) catch return error.TranslateCtcOpenFailed;
    const hdr = charset.header;
    const expected_ocr = ocrModelForLang(lang);
    if (hdr.version != ctc_mod.version or hdr.class_count != ocr_case.class_count or hdr.ocr_model != expected_ocr) {
        return error.TranslateCtcOpenFailed;
    }

    const ctc_cfg = ctc_mod.DecodeCfg{
        .time_steps = ocr_case.time_steps,
        .expected_ocr_model = @fromBackingInt(@intCast(expected_ocr)),
    };
    var ocr_utf8: [512]u8 = undefined;

    const ocr_res = switch (mode) {
        .float_ref => ctc_mod.decodeF32(charset, ocr_case.logits_f32, ctc_cfg, &ocr_utf8) catch {
            return error.TranslateCtcDecodeFailed;
        },
        .host_i8 => ctc_mod.decodeI8(
            charset,
            ocr_case.logits_i8,
            ocr_case.quant_scale,
            ocr_case.zero_point,
            ctc_cfg,
            &ocr_utf8,
        ) catch return error.TranslateCtcDecodeFailed,
        .emulator => unreachable,
    };

    const ocr_hyp = ocr_utf8[0..ocr_res.text_bytes];
    const edits = try metrics.codepointEdits(allocator, ocr_hyp, bubble.source_text);
    summary.ocr_edits += edits.edits;
    summary.ocr_ref_cps += edits.ref_len;

    // 2. NMT stage via `tokenizer` + `marian`.
    var nmt_case = try fixtures.buildNmtCase(allocator, lang, bubble);
    defer nmt_case.deinit(allocator);

    const tok_view = tok_mod.TvocView.open(nmt_case.tvoc_buf) catch return error.TranslateTokOpenFailed;

    // Verify source text tokenization round-trip through the real Unigram encoder.
    const tok_work_bytes = tok_mod.minWorkBufBytes(ocr_hyp.len, .unigram) catch return error.TranslateTokWorkFailed;
    const tok_work = try allocator.alloc(u8, @max(tok_work_bytes, 64));
    defer allocator.free(tok_work);
    const enc_cap = @max(ocr_hyp.len * 3 + 16, 32);
    const enc_ids = try allocator.alloc(u32, enc_cap);
    defer allocator.free(enc_ids);
    const enc_count = tok_view.encode(ocr_hyp, tok_mod.enc_add_eos, tok_work, enc_ids) catch {
        return error.TranslateTokEncodeFailed;
    };
    const model_src_ids = if (enc_count > 0) enc_ids[0..enc_count] else nmt_case.src_ids;

    var out_english_buf: [512]u8 = undefined;
    var out_english_len: usize = 0;

    switch (mode) {
        .float_ref => {
            out_english_len = tok_view.decode(nmt_case.float_pred_ids, &out_english_buf) catch {
                return error.TranslateTokDecodeFailed;
            };
        },
        .host_i8 => {
            const m_view = marian_mod.TmntView.open(
                nmt_case.tmnt_buf,
                marian_cont.open_verify_payload,
            ) catch return error.TranslateMarianOpenFailed;
            const max_src: u16 = @intCast(@min(model_src_ids.len, fixtures.tmnt_max_seq));
            const max_tgt: u16 = @intCast(fixtures.tmnt_max_seq);
            const m_work_bytes = marian_mod.minWorkBytes(m_view, max_src, max_tgt) catch {
                return error.TranslateMarianWorkFailed;
            };
            const m_work = try allocator.alloc(u8, m_work_bytes);
            defer allocator.free(m_work);

            var out_ids: [fixtures.tmnt_max_seq]u32 = undefined;
            const stats = marian_mod.greedyDecode(
                m_view,
                model_src_ids[0..max_src],
                max_tgt,
                m_work,
                &out_ids,
            ) catch return error.TranslateMarianDecodeFailed;
            summary.weight_bytes_read += stats.weight_bytes_read;

            out_english_len = tok_view.decode(out_ids[0..stats.generated_tokens], &out_english_buf) catch {
                return error.TranslateTokDecodeFailed;
            };
        },
        .emulator => unreachable,
    }

    try summary.chrf.addSentence(allocator, out_english_buf[0..out_english_len], bubble.english_ref);
    try summary.bleu.addSentence(allocator, out_english_buf[0..out_english_len], bubble.english_ref);
}

fn findEmuPage(emu: corpus.EmuTrace, page_id: []const u8) ?corpus.EmuPagePred {
    for (emu.pages) |p| {
        if (std.mem.eql(u8, p.page_id, page_id)) return p;
    }
    return null;
}

fn evalPageEmulator(
    allocator: std.mem.Allocator,
    page: corpus.PageSpec,
    emu: corpus.EmuTrace,
    summary: *LangSummary,
) !void {
    const pred_page = findEmuPage(emu, page.page_id) orelse return error.MissingEmulatorPage;
    var ref_boxes: std.ArrayList(metrics.Box) = .empty;
    defer ref_boxes.deinit(allocator);
    for (page.bubbles) |b| try ref_boxes.append(allocator, b.box());

    const det = try metrics.scoreDetection(allocator, pred_page.boxes, ref_boxes.items, 0.5);
    summary.det.add(det);
    summary.furigana_dropped += pred_page.furigana_dropped;
    summary.weight_bytes_read += pred_page.weight_bytes;

    const n = @min(page.bubbles.len, pred_page.bubbles.len);
    for (0..n) |i| {
        const edits = try metrics.codepointEdits(
            allocator,
            pred_page.bubbles[i].source_text,
            page.bubbles[i].source_text,
        );
        summary.ocr_edits += edits.edits;
        summary.ocr_ref_cps += edits.ref_len;
        try summary.chrf.addSentence(
            allocator,
            pred_page.bubbles[i].english_text,
            page.bubbles[i].english_ref,
        );
        try summary.bleu.addSentence(
            allocator,
            pred_page.bubbles[i].english_text,
            page.bubbles[i].english_ref,
        );
    }
    if (n < page.bubbles.len) {
        for (page.bubbles[n..]) |gt| {
            const edits = try metrics.codepointEdits(allocator, "", gt.source_text);
            summary.ocr_edits += edits.edits;
            summary.ocr_ref_cps += edits.ref_len;
            try summary.chrf.addSentence(allocator, "", gt.english_ref);
            try summary.bleu.addSentence(allocator, "", gt.english_ref);
        }
    }
}

fn toRow(lang: []const u8, mode: Mode, s: LangSummary) EvalRow {
    return .{
        .lang = lang,
        .mode = mode,
        .pages = s.pages,
        .bubbles = s.bubbles,
        .det_precision = s.det.precision(),
        .det_recall = s.det.recall(),
        .det_f1 = s.det.f1(),
        .ocr_cer = s.ocrCer(),
        .nmt_chrf = s.chrf.score(),
        .nmt_bleu4 = s.bleu.score(),
        .weight_bytes = s.weight_bytes_read,
        .furigana_dropped = s.furigana_dropped,
    };
}

/// Evaluate every language and aggregate row across enabled execution modes.
pub fn evaluate(
    allocator: std.mem.Allocator,
    eval_corpus: corpus.Corpus,
    emu_trace: ?corpus.EmuTrace,
) !EvalReport {
    const langs = eval_corpus.languages;
    const modes_buf = [_]Mode{ .float_ref, .host_i8, .emulator };
    const active_modes: []const Mode = if (emu_trace != null) modes_buf[0..3] else modes_buf[0..2];

    var rows: std.ArrayList(EvalRow) = .empty;
    errdefer rows.deinit(allocator);

    for (active_modes) |mode| {
        var overall = LangSummary{ .lang = "overall" };

        for (langs) |lang| {
            var lang_sum = LangSummary{ .lang = lang };

            for (eval_corpus.pages) |page| {
                if (!std.mem.eql(u8, page.lang, lang)) continue;
                lang_sum.pages += 1;
                lang_sum.bubbles += @intCast(page.bubbles.len);

                if (mode == .emulator) {
                    try evalPageEmulator(allocator, page, emu_trace.?, &lang_sum);
                } else {
                    const det = try evalPageDet(allocator, page, mode);
                    lang_sum.det.add(det.det);
                    lang_sum.furigana_dropped += det.furigana_dropped;

                    for (page.bubbles) |b| {
                        try evalBubbleOcrAndNmt(allocator, lang, b, mode, &lang_sum);
                    }
                }
            }

            overall.pages += lang_sum.pages;
            overall.bubbles += lang_sum.bubbles;
            overall.det.add(lang_sum.det);
            overall.ocr_edits += lang_sum.ocr_edits;
            overall.ocr_ref_cps += lang_sum.ocr_ref_cps;
            overall.weight_bytes_read += lang_sum.weight_bytes_read;
            overall.furigana_dropped += lang_sum.furigana_dropped;
            for (0..metrics.ChrFAccum.max_n) |k| {
                overall.chrf.matches[k] += lang_sum.chrf.matches[k];
                overall.chrf.hyp_totals[k] += lang_sum.chrf.hyp_totals[k];
                overall.chrf.ref_totals[k] += lang_sum.chrf.ref_totals[k];
            }
            for (0..metrics.BleuAccum.max_n) |k| {
                overall.bleu.matches[k] += lang_sum.bleu.matches[k];
                overall.bleu.hyp_totals[k] += lang_sum.bleu.hyp_totals[k];
            }
            overall.bleu.hyp_len += lang_sum.bleu.hyp_len;
            overall.bleu.ref_len += lang_sum.bleu.ref_len;

            try rows.append(allocator, toRow(lang, mode, lang_sum));
        }

        try rows.append(allocator, toRow("overall", mode, overall));
    }

    return .{
        .allocator = allocator,
        .has_emulator = emu_trace != null,
        .rows = try rows.toOwnedSlice(allocator),
    };
}
