//! SPDX-License-Identifier: MIT
//! Copyright (c) 2026 Brighton Sikarskie
//!
//! End-to-end Zig verification of real `.tchr`, Q16 preprocessing, DB
//! detector post-processing, and CTC int8 decode goldens against `fw_translate`.

const std = @import("std");
const fw = @import("fw_translate");
const goldens = @import("goldens");

const ocr = fw.ocr_preprocess;
const det = fw.detector_post;
const ctc = fw.ctc_decode;

test "detector preprocessing CRC and post-processing extract lines from real int8 map" {
    const dg = goldens.det_golden;
    const dst_len: usize = 256 * 256 * 3;
    const dst_i8 = try std.testing.allocator.alloc(i8, dst_len);
    defer std.testing.allocator.free(dst_i8);

    const spec: ocr.ImageSpec = .{
        .stride_bytes = @as(u32, dg.src_width) * 3,
        .width = dg.src_width,
        .height = dg.src_height,
        .format = @backingInt(ocr.PixelFormat.rgb888),
    };
    const crop: ocr.Rect = .{ .x = dg.crop_x, .y = dg.crop_y, .width = dg.crop_w, .height = dg.crop_h };
    const cfg: ocr.PreprocessCfg = .{
        .dst_width = 256,
        .dst_height = 256,
        .dst_format = @backingInt(ocr.PixelFormat.rgb888),
        .rotation = @backingInt(ocr.Rotation.none),
        .coord_mode = @backingInt(ocr.CoordMode.half_pixel),
    };
    const quant: ocr.QuantParams = .{
        .mean = .{ 0.485, 0.456, 0.406 },
        .inv_std = .{ 1.0 / 0.229, 1.0 / 0.224, 1.0 / 0.225 },
        .input_scale = 1.0 / 255.0,
        .quant_scale = dg.in_scale,
        .zero_point = dg.in_zp,
    };
    const written = try ocr.preprocessCropRotateToI8(dg.src_rgb, spec, crop, cfg, quant, dst_i8);
    try std.testing.expectEqual(dst_len, written);
    const crc = std.hash.Crc32.hash(std.mem.sliceAsBytes(dst_i8));
    try std.testing.expectEqual(dg.out_i8.len, 256 * 256);
    try std.testing.expectEqual(dg.in_i8_crc32, crc);
    try std.testing.expectEqual(dg.out_i8_crc32, std.hash.Crc32.hash(dg.out_i8));

    const max_comps: u16 = 32;
    const work_bytes = try det.minWorkBytes(256, max_comps);
    const work_buf = try std.testing.allocator.alloc(u8, work_bytes);
    defer std.testing.allocator.free(work_buf);
    @memset(work_buf, 0);

    var lines: [32]det.DetLine = @splat(std.mem.zeroes(det.DetLine));
    var bubbles: [16]det.DetBubble = @splat(std.mem.zeroes(det.DetBubble));
    const det_cfg: det.DetCfg = .{
        .map_width = 256,
        .map_height = 256,
        .page_width = 256,
        .page_height = 256,
        .reading_order = @backingInt(det.ReadingOrder.manga_rtl),
        .flags = det.flag_drop_furigana,
        .max_components = max_comps,
    };
    const out_i8: []const i8 = @ptrCast(dg.out_i8);
    const summary = try det.postProcessI8(
        out_i8,
        dg.out_scale,
        dg.out_zp,
        null,
        1.0,
        0,
        det_cfg,
        work_buf,
        &lines,
        &bubbles,
    );
    try std.testing.expect(summary.line_count >= 2);
    try std.testing.expect(summary.bubble_count >= 1);
}

test "recognizer preprocessing CRC and CTC int8 decoding match golden UTF-8 outputs" {
    for (goldens.rec_goldens) |rg| {
        const dst_len: usize = @as(usize, rg.dst_width) * @as(usize, rg.dst_height) * 3;
        const dst_i8 = try std.testing.allocator.alloc(i8, dst_len);
        defer std.testing.allocator.free(dst_i8);

        const spec: ocr.ImageSpec = .{
            .stride_bytes = @as(u32, rg.src_width) * 3,
            .width = rg.src_width,
            .height = rg.src_height,
            .format = @backingInt(ocr.PixelFormat.rgb888),
        };
        const crop: ocr.Rect = .{ .x = rg.crop_x, .y = rg.crop_y, .width = rg.crop_w, .height = rg.crop_h };
        const cfg: ocr.PreprocessCfg = .{
            .dst_width = rg.dst_width,
            .dst_height = rg.dst_height,
            .dst_format = @backingInt(ocr.PixelFormat.rgb888),
            .rotation = if (rg.vertical_ccw90) @backingInt(ocr.Rotation.ccw_90) else @backingInt(ocr.Rotation.none),
            .coord_mode = @backingInt(ocr.CoordMode.half_pixel),
        };
        const quant: ocr.QuantParams = .{
            .mean = .{ 0.5, 0.5, 0.5 },
            .inv_std = .{ 2.0, 2.0, 2.0 },
            .input_scale = 1.0 / 255.0,
            .quant_scale = rg.in_scale,
            .zero_point = rg.in_zp,
        };
        const written = try ocr.preprocessCropRotateToI8(rg.src_rgb, spec, crop, cfg, quant, dst_i8);
        try std.testing.expectEqual(dst_len, written);
        const crc = std.hash.Crc32.hash(std.mem.sliceAsBytes(dst_i8));
        try std.testing.expectEqual(rg.in_i8_crc32, crc);

        const view = try ctc.CharsetView.open(rg.tchr);
        try std.testing.expectEqual(rg.ocr_model, view.header.ocr_model);
        try std.testing.expectEqual(rg.out_classes, view.header.class_count);

        const logits: []const i8 = @ptrCast(rg.logits_i8);
        const ctc_cfg: ctc.DecodeCfg = .{
            .time_steps = rg.out_steps,
            .class_stride = rg.out_classes,
            .score_mode = @backingInt(ctc.ScoreMode.logits),
            .expected_ocr_model = rg.ocr_model,
        };
        var out_utf8: [256]u8 = undefined;
        const res = try ctc.decodeI8(view, logits, rg.out_scale, rg.out_zp, ctc_cfg, &out_utf8);
        try std.testing.expectEqualStrings(rg.expected_utf8, out_utf8[0..res.text_bytes]);
    }
}
