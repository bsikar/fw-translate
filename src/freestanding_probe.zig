//! SPDX-License-Identifier: MIT
//! Copyright (c) 2026 Brighton Sikarskie
//!
//! Non-lazy freestanding Cortex-M85 (`thumb-freestanding-eabihf`) probe.
//! Exports C-ABI entry points calling across every public `fw_translate`
//! runtime module -- including `comptime hasHeliumMve()` SIMD kernels in
//! `marian_ops.zig` and `ocr_preprocess.zig` -- so `zig build check-freestanding`
//! forces full Sema and ARMv8.1-M codegen instead of silently skipping lazy decls.

const fw = @import("root.zig");

pub export fn fw_probe_crc32(ptr: [*]const u8, len: usize) u32 {
    const acc = fw.crc32.update(0xFFFF_FFFF, ptr[0..len]);
    return fw.crc32.crc32(ptr[0..len]) ^ (~acc);
}

pub export fn fw_probe_marian_ops(
    a_ptr: [*]const i8,
    b_ptr: [*]const i8,
    x_ptr: [*]const f32,
    y_ptr: [*]f32,
    q_ptr: [*]i8,
    len: usize,
) i32 {
    const a = a_ptr[0..len];
    const b = b_ptr[0..len];
    const x = x_ptr[0..len];
    const y = y_ptr[0..len];
    const q = q_ptr[0..len];
    const acc = fw.marian_ops.dotI8(a, b);
    var br: u64 = 0;
    fw.marian_ops.matVecI8(x, a, 1, len, 0.05, 0, null, q, y[0..1], &br);
    fw.marian_ops.layerNorm(y, x, x, 1e-5, &br);
    fw.marian_ops.softmaxInPlace(y);
    fw.marian_ops.reluInPlace(y);
    return acc +% @as(i32, @intCast(br & 0xFFFF));
}

pub export fn fw_probe_ocr_preprocess(
    src_ptr: [*]const u8,
    src_len: usize,
    dst_ptr: [*]i8,
    dst_len: usize,
) usize {
    const quant = fw.ocr_preprocess.QuantParams{
        .input_scale = 1.0 / 255.0,
        .quant_scale = 1.0 / 128.0,
        .zero_point = 0,
        .mean = .{ 0.5, 0.5, 0.5 },
        .inv_std = .{ 2.0, 2.0, 2.0 },
    };
    const n1 = fw.ocr_preprocess.normalizeU8ToI8(src_ptr[0..src_len], .rgb888, quant, dst_ptr[0..dst_len]) catch 0;
    const spec = fw.ocr_preprocess.ImageSpec{
        .width = 16,
        .height = 16,
        .stride_bytes = 48,
        .format = .rgb888,
    };
    const rect = fw.ocr_preprocess.Rect{ .x = 0, .y = 0, .width = 16, .height = 16 };
    const cfg = fw.ocr_preprocess.PreprocessCfg{
        .dst_width = 8,
        .dst_height = 8,
        .dst_format = .rgb888,
        .rotation = fw.ocr_preprocess.suggestRotationForLine(.vertical_rl),
    };
    const n2 = fw.ocr_preprocess.preprocessCropRotateToI8(src_ptr[0..src_len], spec, rect, cfg, quant, dst_ptr[0..dst_len]) catch 0;
    var tiles: [4]fw.ocr_preprocess.Rect = undefined;
    const nt = fw.ocr_preprocess.planDetectorTiles(640, 2000, 640, 960, 128, &tiles) catch 0;
    return n1 +% n2 +% nt;
}

pub export fn fw_probe_sidecar_lang_glossary(
    buf_ptr: [*]const u8,
    buf_len: usize,
    out_ptr: [*]u8,
    out_len: usize,
) usize {
    const data = buf_ptr[0..buf_len];
    const out = out_ptr[0..out_len];
    var total: usize = 0;
    if (fw.sidecar.SidecarView.open(data)) |sv| {
        total +%= sv.header.bubble_count;
    } else |_| {}
    const lang_tag = fw.lang.parseLanguageTag(data);
    const nmt = fw.lang.nmtModelForPair(lang_tag, .english);
    total +%= @backingInt(lang_tag) +% @backingInt(nmt);
    if (fw.glossary.GlossaryView.open(data)) |gv| {
        total +%= gv.entry_count;
    } else |_| {}
    var tbl = fw.glossary.GlossaryTable{};
    tbl.reset(.japanese, 1);
    if (tbl.load(data)) |_| {
        if (tbl.maskText(data, out)) |m| {
            total +%= m.masked_len;
        } else |_| {}
    } else |_| {}
    return total;
}

pub export fn fw_probe_ctc_detector(
    data_ptr: [*]const u8,
    data_len: usize,
    prob_ptr: [*]const i8,
    prob_len: usize,
    work_ptr: [*]u8,
    work_len: usize,
) usize {
    const data = data_ptr[0..data_len];
    const probs = prob_ptr[0..prob_len];
    const work = work_ptr[0..work_len];
    var total: usize = 0;
    if (fw.ctc_decode.CharsetView.openFromNpub(data)) |cs| {
        const cfg = fw.ctc_decode.DecodeCfg{ .time_steps = 4, .class_stride = 4 };
        if (fw.ctc_decode.decodeI8(cs, probs, 0.05, 0, cfg, work)) |res| {
            total +%= res.text_bytes;
        } else |_| {}
    } else |_| {}
    var lines: [4]fw.detector_post.DetLine = undefined;
    var bubbles: [4]fw.detector_post.DetBubble = undefined;
    const dcfg = fw.detector_post.DetCfg{ .map_width = 8, .map_height = 8, .page_width = 64, .page_height = 64 };
    if (fw.detector_post.postProcessI8(probs, 0.05, 0, null, 0.0, 0, dcfg, work, &lines, &bubbles)) |sum| {
        total +%= sum.bubble_count;
    } else |_| {}
    return total;
}

pub export fn fw_probe_marian_and_batch(
    tmnt_ptr: [*]const u8,
    tmnt_len: usize,
    work_ptr: [*]u8,
    work_len: usize,
    ids_ptr: [*]u32,
    ids_len: usize,
) usize {
    const bytes = tmnt_ptr[0..tmnt_len];
    const work = work_ptr[0..work_len];
    const ids = ids_ptr[0..ids_len];
    var total: usize = 0;
    if (fw.marian.TmntView.open(bytes, fw.marian.open_fast)) |view| {
        if (view.vocabView() catch null) |tvoc| {
            const n = tvoc.encode("hi", fw.tokenizer.enc_add_eos, work, ids) catch 0;
            total +%= n;
        }
        if (fw.marian.greedyDecode(view, ids[0..@min(ids.len, 4)], 4, work, ids)) |st| {
            total +%= st.generated_tokens;
        } else |_| {}
        var jobs = [_]fw.marian_batch.MarianBatchJob{.{
            .src_off = 0,
            .src_len = @intCast(@min(ids.len, 4)),
            .tgt_off = 0,
            .tgt_cap = 4,
        }};
        if (fw.marian_batch.batchDecode(view, .{}, ids, &jobs, work, ids, null)) |bstat| {
            total +%= bstat.total_generated_tokens;
        } else |_| {}
    } else |_| {}

    const ReaderCtx = struct {
        buf: []const u8,
        fn readAt(ctx: *anyopaque, offset: u64, dst: []u8) fw.TranslateError!usize {
            const self: *const @This() = @ptrCast(@alignCast(ctx));
            if (offset > self.buf.len or dst.len > self.buf.len - @as(usize, @intCast(offset))) {
                return error.InvalidSize;
            }
            const off: usize = @intCast(offset);
            @memcpy(dst, self.buf[off .. off + dst.len]);
            return dst.len;
        }
    };
    var rctx = ReaderCtx{ .buf = bytes };
    const sr = fw.marian.StreamReader{ .ctx = &rctx, .read_at = ReaderCtx.readAt, .total_bytes = bytes.len };
    if (fw.marian.TmntStreamView.open(sr, work)) |sv| {
        var x = [_]f32{ 0.1, 0.2, 0.3, 0.4 };
        var y = [_]f32{ 0, 0, 0, 0 };
        var q = [_]i8{ 0, 0, 0, 0 };
        var rc = [_]i8{ 0, 0, 0, 0, 0, 0, 0, 0 };
        var tmp: [32]u8 = undefined;
        var br: u64 = 0;
        fw.marian.streamMatVecI8(sv, 0, null, &x, &q, &rc, &tmp, &y, &br) catch {};
        total +%= @intCast(br & 0xFFFF);
    } else |_| {}
    return total;
}

pub export fn fw_probe_overlay_and_chapter(
    work_ptr: [*]u8,
    work_len: usize,
) usize {
    const work = work_ptr[0..work_len];
    const policy = fw.chapter_job.Policy{};
    fw.chapter_job.init(work, &policy) catch return 0;
    const st = fw.chapter_job.getStatus(work) catch return 0;
    const NoopFill = struct {
        count: usize = 0,
        fn fill(ctx: *anyopaque, _: i32, _: i32, w: i32, h: i32, _: u32) void {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            self.count +%= @as(usize, @intCast(@max(0, w))) +% @as(usize, @intCast(@max(0, h)));
        }
    };
    var nf = NoopFill{};
    fw.overlay_mask.fillShapeMask(&nf, NoopFill.fill, 0, 0, 32, 16, .rounded_rect, 4, 0xFFFFFF);
    return @as(usize, st.queued_count) +% nf.count;
}
