//! SPDX-License-Identifier: MIT
//! Copyright (c) 2026 Brighton Sikarskie
//!
//! Freestanding CTC greedy decoder, per-script `TCHR` character table
//! validator/serializer, and peak-token confidence scorer for `fw_translate`.

const std = @import("std");
const crc32 = @import("crc32.zig");
const err_mod = @import("err.zig");
const lang_mod = @import("lang.zig");
const util = @import("util.zig");

pub const Error = err_mod.TranslateError;
pub const OcrModel = lang_mod.OcrModel;

pub const magic: u32 = 0x5248_4354; // Little-endian "TCHR".
pub const version: u16 = 1;
pub const header_bytes: usize = 36;
pub const max_classes: u32 = 65_536;
pub const max_glyph_bytes: usize = 64;
pub const index_none: u32 = 0xFFFF_FFFF;
pub const max_conf_bps: u16 = 10_000;
pub const default_low_conf_bps: u16 = 7_500;

pub const flag_skip_unk: u8 = 0x01;
pub const flag_valid_mask: u8 = 0x01;

// `NPU1` (`.npub`) wire constants matching `ra8-firmware/libs/core/fw_npu/src/vela.zig`.
pub const npub_magic: u32 = 0x3155_504E; // Little-endian "NPU1".
pub const npub_version: u32 = 1;
pub const npub_header_bytes: usize = 32;
pub const npub_region_desc_bytes: usize = 16;
pub const npub_max_regions: usize = 8;
pub const npub_role_other: u32 = 4;
pub const npub_rflag_baked: u32 = 0x1;
pub const npub_rflag_alias: u32 = 0x2;
const fnv1a_offset: u32 = 0x811C_9DC5;
const fnv1a_prime: u32 = 0x0100_0193;

/// Numeric interpretation of CTC model outputs per frame.
pub const ScoreMode = enum(u8) {
    logits = 0,
    probs = 1,

    /// Parse raw wire score mode byte cleanly.
    pub fn fromRaw(raw: u8) ?ScoreMode {
        return switch (raw) {
            0 => .logits,
            1 => .probs,
            else => null,
        };
    }
};

/// Parsed `TCHR` charset container header.
pub const CharsetHeader = struct {
    total_bytes: u32 = 0,
    container_crc32: u32 = 0,
    version: u16 = 0,
    flags: u16 = 0,
    class_count: u32 = 0,
    blank_index: u32 = 0,
    unk_index: u32 = index_none,
    string_pool_bytes: u32 = 0,
    ocr_model: u8 = 0,
    reserved: [3]u8 = .{ 0, 0, 0 },
};

/// Configuration for greedy CTC decoding.
pub const DecodeCfg = struct {
    time_steps: u32 = 0,
    class_stride: u32 = 0,
    score_mode: ScoreMode = .logits,
    decode_flags: u8 = 0,
    low_confidence_thresh_bps: u16 = default_low_conf_bps,
    expected_ocr_model: OcrModel = .none,
};

/// Greedy CTC decoding summary and confidence metrics.
pub const DecodeResult = struct {
    text_bytes: u32 = 0,
    emitted_tokens: u32 = 0,
    blank_frames: u32 = 0,
    unk_count: u32 = 0,
    confidence_bps: u16 = 0,
    min_token_confidence_bps: u16 = 0,
    low_confidence: bool = false,
};

/// Input options for `writeCharset()`.
pub const CharsetWriteOpts = struct {
    ocr_model: OcrModel,
    blank_index: u32 = 0,
    unk_index: u32 = index_none,
    flags: u16 = 0,
};

/// Borrowed zero-copy view over a validated `TCHR` per-script CTC character table.
pub const CharsetView = struct {
    bytes: []const u8,
    header: CharsetHeader,
    offsets_off: usize,
    pool_off: usize,

    /// Validate wire header, CRC-32 IEEE, class/blank/unk invariants, and UTF-8 glyphs.
    pub fn open(bytes: []const u8) Error!CharsetView {
        if (bytes.len < header_bytes) return Error.InvalidSize;
        if (readU32(bytes, 0) != magic) return Error.ValidationFailed;

        const ver = readU16(bytes, 4);
        const hdr_flags = readU16(bytes, 6);
        const total_bytes = readU32(bytes, 8);
        const recorded_crc = readU32(bytes, 12);
        const ocr_raw = bytes[16];
        const ocr_model = parseScriptOcrModel(ocr_raw) orelse return Error.ValidationFailed;
        _ = ocr_model;
        if (bytes[17] != 0 or bytes[18] != 0 or bytes[19] != 0) return Error.ValidationFailed;
        if (ver != version or hdr_flags != 0) return Error.ValidationFailed;
        if (total_bytes != bytes.len) return Error.InvalidSize;

        const computed_crc = crc32.crc32WithZeroWindow(bytes, 12, 4);
        if (computed_crc != recorded_crc) return Error.CrcMismatch;

        const class_count = readU32(bytes, 20);
        const blank_index = readU32(bytes, 24);
        const unk_index = readU32(bytes, 28);
        const string_pool_bytes = readU32(bytes, 32);

        if (class_count < 2 or class_count > max_classes) return Error.ValidationFailed;
        if (blank_index >= class_count) return Error.ValidationFailed;
        if (unk_index != index_none and (unk_index >= class_count or unk_index == blank_index)) {
            return Error.ValidationFailed;
        }

        const offset_entries = try checkedAdd(@as(usize, class_count), 1);
        const offset_bytes = try checkedMul(offset_entries, 4);
        const pool_off = try checkedAdd(header_bytes, offset_bytes);
        const expected_total = try checkedAdd(pool_off, string_pool_bytes);
        if (expected_total != total_bytes) return Error.InvalidSize;

        var prev_off: u32 = readU32(bytes, header_bytes);
        if (prev_off != 0) return Error.ValidationFailed;

        var idx: u32 = 0;
        while (idx < class_count) : (idx += 1) {
            const next_off = readU32(bytes, header_bytes + (@as(usize, idx) + 1) * 4);
            if (next_off < prev_off or next_off > string_pool_bytes) {
                return Error.ValidationFailed;
            }
            const glyph_len = next_off - prev_off;
            if (glyph_len > max_glyph_bytes) return Error.ValidationFailed;
            if (idx != blank_index and idx != unk_index and glyph_len == 0) {
                return Error.ValidationFailed;
            }
            const glyph_slice = bytes[pool_off + prev_off .. pool_off + next_off];
            if (!std.unicode.utf8ValidateSlice(glyph_slice)) {
                return Error.ValidationFailed;
            }
            prev_off = next_off;
        }
        if (prev_off != string_pool_bytes) return Error.ValidationFailed;

        return .{
            .bytes = bytes,
            .header = .{
                .total_bytes = total_bytes,
                .container_crc32 = recorded_crc,
                .version = ver,
                .flags = hdr_flags,
                .class_count = class_count,
                .blank_index = blank_index,
                .unk_index = unk_index,
                .string_pool_bytes = string_pool_bytes,
                .ocr_model = ocr_raw,
                .reserved = .{ 0, 0, 0 },
            },
            .offsets_off = header_bytes,
            .pool_off = pool_off,
        };
    }

    /// Extract and validate an embedded `TCHR` charset stored as a `BAKED` `role=other`
    /// region inside an `NPU1` (`.npub`) OCR recognizer container.
    pub fn openFromNpub(npub_bytes: []const u8) Error!CharsetView {
        if (npub_bytes.len < npub_header_bytes) return Error.InvalidSize;
        if (readU32(npub_bytes, 0) != npub_magic) return Error.ValidationFailed;
        if (readU32(npub_bytes, 4) != npub_version) return Error.NotSupported;

        const total_bytes: usize = @intCast(readU32(npub_bytes, 8));
        const region_count: usize = @intCast(readU32(npub_bytes, 12));
        const cmd_off: usize = @intCast(readU32(npub_bytes, 16));
        const cmd_len: usize = @intCast(readU32(npub_bytes, 20));
        const expected_fnv = readU32(npub_bytes, 28);

        if (total_bytes < npub_header_bytes or total_bytes > npub_bytes.len) return Error.InvalidSize;
        if (region_count > npub_max_regions) return Error.ValidationFailed;
        if (fnv1a32(npub_bytes[npub_header_bytes..total_bytes]) != expected_fnv) {
            return Error.CrcMismatch;
        }

        const table_end = npub_header_bytes + region_count * npub_region_desc_bytes;
        if (table_end > total_bytes) return Error.InvalidSize;
        if ((cmd_len & 3) != 0) return Error.ValidationFailed;
        const cmd_end = try checkedAdd(cmd_off, cmd_len);
        if (cmd_off < table_end or cmd_len == 0 or cmd_end > total_bytes) {
            return Error.ValidationFailed;
        }

        var found_slice: ?[]const u8 = null;
        var i: usize = 0;
        while (i < region_count) : (i += 1) {
            const desc_off = npub_header_bytes + i * npub_region_desc_bytes;
            const role = readU32(npub_bytes, desc_off + 0);
            const flags = readU32(npub_bytes, desc_off + 4);
            const size_bytes: usize = @intCast(readU32(npub_bytes, desc_off + 8));
            const data_off: usize = @intCast(readU32(npub_bytes, desc_off + 12));

            if ((flags & ~(npub_rflag_baked | npub_rflag_alias)) != 0) return Error.ValidationFailed;
            if ((flags & npub_rflag_baked) != 0 and (flags & npub_rflag_alias) != 0) {
                return Error.ValidationFailed;
            }
            if ((flags & npub_rflag_baked) != 0) {
                const end = try checkedAdd(data_off, size_bytes);
                if (data_off < table_end or end > total_bytes) return Error.InvalidSize;
                if (role == npub_role_other and size_bytes >= header_bytes and
                    readU32(npub_bytes, data_off) == magic)
                {
                    if (found_slice != null) return Error.ValidationFailed;
                    found_slice = npub_bytes[data_off..end];
                }
            } else if ((flags & npub_rflag_alias) != 0) {
                if (data_off >= i) return Error.ValidationFailed;
            }
        }

        const tchr_slice = found_slice orelse return Error.NotFound;
        return CharsetView.open(tchr_slice);
    }

    /// Return the borrowed UTF-8 glyph slice for `class_index`.
    pub fn glyphAt(self: CharsetView, class_index: u32) Error![]const u8 {
        if (class_index >= self.header.class_count) return Error.OutOfRange;
        return self.uncheckedGlyph(class_index);
    }

    fn uncheckedGlyph(self: CharsetView, class_index: u32) []const u8 {
        const entry_off = self.offsets_off + @as(usize, class_index) * 4;
        const start = readU32(self.bytes, entry_off);
        const end = readU32(self.bytes, entry_off + 4);
        return self.bytes[self.pool_off + start .. self.pool_off + end];
    }
};

/// Return the exact serialized byte size for a `TCHR` container.
pub fn requiredCharsetBytes(opts: CharsetWriteOpts, glyphs: []const []const u8) Error!usize {
    try validateWriteInputs(opts, glyphs);
    var pool_bytes: usize = 0;
    for (glyphs) |glyph| {
        pool_bytes = try checkedAdd(pool_bytes, glyph.len);
    }
    const offset_bytes = try checkedMul(glyphs.len + 1, 4);
    const total = try checkedAdd(header_bytes + offset_bytes, pool_bytes);
    if (total > std.math.maxInt(u32)) return Error.InvalidSize;
    return total;
}

/// Serialize a deterministic CRC-32-protected `TCHR` character table into `out`.
pub fn writeCharset(
    opts: CharsetWriteOpts,
    glyphs: []const []const u8,
    out: []u8,
) Error!usize {
    const total = try requiredCharsetBytes(opts, glyphs);
    if (out.len < total) return Error.InvalidSize;

    const class_count: u32 = @intCast(glyphs.len);
    const offsets_bytes = (glyphs.len + 1) * 4;
    const pool_off = header_bytes + offsets_bytes;

    var pool_cursor: u32 = 0;
    writeU32(out, header_bytes, 0);
    for (glyphs, 0..) |glyph, idx| {
        if (glyph.len > 0) {
            @memcpy(out[pool_off + pool_cursor .. pool_off + pool_cursor + glyph.len], glyph);
        }
        pool_cursor += @intCast(glyph.len);
        writeU32(out, header_bytes + (idx + 1) * 4, pool_cursor);
    }

    writeU32(out, 0, magic);
    writeU16(out, 4, version);
    writeU16(out, 6, opts.flags);
    writeU32(out, 8, @intCast(total));
    writeU32(out, 12, 0);
    out[16] = @backingInt(opts.ocr_model);
    out[17] = 0;
    out[18] = 0;
    out[19] = 0;
    writeU32(out, 20, class_count);
    writeU32(out, 24, opts.blank_index);
    writeU32(out, 28, opts.unk_index);
    writeU32(out, 32, pool_cursor);

    const sum = crc32.crc32(out[0..total]);
    writeU32(out, 12, sum);
    return total;
}

/// Embed a validated `TCHR` charset blob as a trailing `BAKED` `role=other` region
/// inside an `NPU1` (`.npub`) container, shifting existing baked/cmd offsets cleanly
/// and recomputing the `NPU1` FNV-1a checksum.
pub fn embedCharsetInNpub(npub_bytes: []const u8, tchr_bytes: []const u8, out: []u8) Error!usize {
    _ = try CharsetView.open(tchr_bytes);
    if (npub_bytes.len < npub_header_bytes) return Error.InvalidSize;
    if (readU32(npub_bytes, 0) != npub_magic) return Error.ValidationFailed;
    if (readU32(npub_bytes, 4) != npub_version) return Error.NotSupported;

    const old_total: usize = @intCast(readU32(npub_bytes, 8));
    const old_regions: usize = @intCast(readU32(npub_bytes, 12));
    const old_cmd_off: usize = @intCast(readU32(npub_bytes, 16));
    const cmd_len: usize = @intCast(readU32(npub_bytes, 20));
    const accel_macs = readU32(npub_bytes, 24);
    const old_fnv = readU32(npub_bytes, 28);

    if (old_total < npub_header_bytes or old_total > npub_bytes.len) return Error.InvalidSize;
    if (old_regions >= npub_max_regions) return Error.InvalidSize;
    if (fnv1a32(npub_bytes[npub_header_bytes..old_total]) != old_fnv) return Error.CrcMismatch;

    const old_table_end = npub_header_bytes + old_regions * npub_region_desc_bytes;
    if (old_table_end > old_total) return Error.InvalidSize;
    if ((cmd_len & 3) != 0) return Error.ValidationFailed;
    const old_cmd_end = try checkedAdd(old_cmd_off, cmd_len);
    if (old_cmd_off < old_table_end or cmd_len == 0 or old_cmd_end > old_total) {
        return Error.ValidationFailed;
    }

    // Validate all existing region descriptors before writing any byte to `out`,
    // and reject containers that already carry an embedded `TCHR` region.
    var vi: usize = 0;
    while (vi < old_regions) : (vi += 1) {
        const desc_off = npub_header_bytes + vi * npub_region_desc_bytes;
        const role = readU32(npub_bytes, desc_off + 0);
        const flags = readU32(npub_bytes, desc_off + 4);
        const size_bytes: usize = @intCast(readU32(npub_bytes, desc_off + 8));
        const data_off: usize = @intCast(readU32(npub_bytes, desc_off + 12));

        if ((flags & ~(npub_rflag_baked | npub_rflag_alias)) != 0) return Error.ValidationFailed;
        if ((flags & npub_rflag_baked) != 0 and (flags & npub_rflag_alias) != 0) {
            return Error.ValidationFailed;
        }
        if ((flags & npub_rflag_baked) != 0) {
            const end = try checkedAdd(data_off, size_bytes);
            if (data_off < old_table_end or end > old_total) return Error.InvalidSize;
            if (role == npub_role_other and size_bytes >= header_bytes and
                readU32(npub_bytes, data_off) == magic)
            {
                return Error.ValidationFailed;
            }
        } else if ((flags & npub_rflag_alias) != 0) {
            if (data_off >= vi) return Error.ValidationFailed;
        }
    }

    const shift = npub_region_desc_bytes;
    const payload_len = old_total - old_table_end;
    const new_table_end = old_table_end + shift;
    const shifted_end = try checkedAdd(new_table_end, payload_len);
    if (shifted_end > std.math.maxInt(u32) - 3) return Error.InvalidSize;
    const aligned_tchr_off = util.alignUp4(shifted_end);
    const new_total = try checkedAdd(aligned_tchr_off, tchr_bytes.len);
    if (new_total > std.math.maxInt(u32) or out.len < new_total) return Error.InvalidSize;

    // Copy and shift existing region descriptors.
    var i: usize = 0;
    while (i < old_regions) : (i += 1) {
        const desc_off = npub_header_bytes + i * npub_region_desc_bytes;
        const role = readU32(npub_bytes, desc_off + 0);
        const flags = readU32(npub_bytes, desc_off + 4);
        const size_bytes = readU32(npub_bytes, desc_off + 8);
        const data_off = readU32(npub_bytes, desc_off + 12);
        const new_off: u32 = if ((flags & npub_rflag_baked) != 0)
            data_off + @as(u32, @intCast(shift))
        else
            data_off;
        writeU32(out, desc_off + 0, role);
        writeU32(out, desc_off + 4, flags);
        writeU32(out, desc_off + 8, size_bytes);
        writeU32(out, desc_off + 12, new_off);
    }

    // Append new BAKED role=other descriptor for the embedded TCHR payload.
    const tchr_desc_off = npub_header_bytes + old_regions * npub_region_desc_bytes;
    writeU32(out, tchr_desc_off + 0, npub_role_other);
    writeU32(out, tchr_desc_off + 4, npub_rflag_baked);
    writeU32(out, tchr_desc_off + 8, @intCast(tchr_bytes.len));
    writeU32(out, tchr_desc_off + 12, @intCast(aligned_tchr_off));

    // Copy original payload bytes, zero alignment gap, append TCHR bytes.
    if (payload_len > 0) {
        @memcpy(out[new_table_end..shifted_end], npub_bytes[old_table_end..old_total]);
    }
    if (aligned_tchr_off > shifted_end) {
        @memset(out[shifted_end..aligned_tchr_off], 0);
    }
    @memcpy(out[aligned_tchr_off..new_total], tchr_bytes);

    // Stamp updated NPU1 header and FNV-1a checksum over [32..new_total).
    const digest = fnv1a32(out[npub_header_bytes..new_total]);
    writeU32(out, 0, npub_magic);
    writeU32(out, 4, npub_version);
    writeU32(out, 8, @intCast(new_total));
    writeU32(out, 12, @intCast(old_regions + 1));
    writeU32(out, 16, @intCast(old_cmd_off + shift));
    writeU32(out, 20, @intCast(cmd_len));
    writeU32(out, 24, accel_macs);
    writeU32(out, 28, digest);
    return new_total;
}

fn fnv1a32(data: []const u8) u32 {
    var digest: u32 = fnv1a_offset;
    for (data) |b| {
        digest = (digest ^ @as(u32, b)) *% fnv1a_prime;
    }
    return digest;
}

/// Greedy-decode quantized `int8` `[T, C]` CTC recognizer output to UTF-8.
pub fn decodeI8(
    charset: CharsetView,
    logits: []const i8,
    quant_scale: f32,
    zero_point: i8,
    cfg: DecodeCfg,
    out_utf8: []u8,
) Error!DecodeResult {
    const valid = try validateDecodeArgs(charset, logits.len, cfg);
    if (!std.math.isFinite(quant_scale) or quant_scale <= 0.0) return Error.InvalidArg;

    const src: I8FrameSource = .{
        .logits = logits,
        .quant_scale = quant_scale,
        .zero_point = zero_point,
    };
    return decodeGeneric(I8FrameSource, src, charset, valid, out_utf8);
}

/// Greedy-decode floating-point `[T, C]` CTC logits or probabilities to UTF-8.
pub fn decodeF32(
    charset: CharsetView,
    logits: []const f32,
    cfg: DecodeCfg,
    out_utf8: []u8,
) Error!DecodeResult {
    const valid = try validateDecodeArgs(charset, logits.len, cfg);

    const src: F32FrameSource = .{ .logits = logits };
    return decodeGeneric(F32FrameSource, src, charset, valid, out_utf8);
}

const ValidDecode = struct {
    time_steps: usize,
    class_count: usize,
    class_stride: usize,
    score_mode: ScoreMode,
    decode_flags: u8,
    low_thresh_bps: u16,
};

const FrameArgmax = struct {
    best_idx: u32,
    prob: f32,
};

const I8FrameSource = struct {
    logits: []const i8,
    quant_scale: f32,
    zero_point: i8,

    fn validateAndArgmax(self: I8FrameSource, row_off: usize, count: usize, mode: ScoreMode) Error!FrameArgmax {
        const row = self.logits[row_off .. row_off + count];
        var best_idx: u32 = 0;
        var best_val: i8 = row[0];
        for (row[1..], 1..) |q, c| {
            if (q > best_val) {
                best_val = q;
                best_idx = @intCast(c);
            }
        }
        const prob: f32 = switch (mode) {
            .logits => blk: {
                var sum_exp: f64 = 0.0;
                for (row) |q| {
                    const diff_steps: f32 = @floatFromInt(@as(i16, q) - @as(i16, best_val));
                    const d = diff_steps * self.quant_scale;
                    sum_exp += @as(f64, expNegF32(d));
                }
                const inv: f64 = if (sum_exp > 0.0) 1.0 / sum_exp else 0.0;
                break :blk std.math.clamp(@as(f32, @floatCast(inv)), 0.0, 1.0);
            },
            .probs => blk: {
                const raw = @as(f32, @floatFromInt(@as(i16, best_val) - @as(i16, self.zero_point))) *
                    self.quant_scale;
                break :blk std.math.clamp(raw, 0.0, 1.0);
            },
        };
        return .{ .best_idx = best_idx, .prob = prob };
    }

    fn fastArgmax(self: I8FrameSource, row_off: usize, count: usize) u32 {
        const row = self.logits[row_off .. row_off + count];
        var best_idx: u32 = 0;
        var best_val: i8 = row[0];
        for (row[1..], 1..) |q, c| {
            if (q > best_val) {
                best_val = q;
                best_idx = @intCast(c);
            }
        }
        return best_idx;
    }
};

const F32FrameSource = struct {
    logits: []const f32,

    fn validateAndArgmax(self: F32FrameSource, row_off: usize, count: usize, mode: ScoreMode) Error!FrameArgmax {
        const row = self.logits[row_off .. row_off + count];
        if (!std.math.isFinite(row[0])) return Error.InvalidArg;
        var best_idx: u32 = 0;
        var best_val: f32 = row[0];
        for (row[1..], 1..) |v, c| {
            if (!std.math.isFinite(v)) return Error.InvalidArg;
            if (v > best_val) {
                best_val = v;
                best_idx = @intCast(c);
            }
        }
        const prob: f32 = switch (mode) {
            .logits => blk: {
                var sum_exp: f64 = 0.0;
                for (row) |v| {
                    sum_exp += @as(f64, expNegF32(v - best_val));
                }
                const inv: f64 = if (sum_exp > 0.0) 1.0 / sum_exp else 0.0;
                break :blk std.math.clamp(@as(f32, @floatCast(inv)), 0.0, 1.0);
            },
            .probs => std.math.clamp(best_val, 0.0, 1.0),
        };
        return .{ .best_idx = best_idx, .prob = prob };
    }

    fn fastArgmax(self: F32FrameSource, row_off: usize, count: usize) u32 {
        const row = self.logits[row_off .. row_off + count];
        var best_idx: u32 = 0;
        var best_val: f32 = row[0];
        for (row[1..], 1..) |v, c| {
            if (v > best_val) {
                best_val = v;
                best_idx = @intCast(c);
            }
        }
        return best_idx;
    }
};

fn decodeGeneric(
    comptime Source: type,
    src: Source,
    charset: CharsetView,
    valid: ValidDecode,
    out_utf8: []u8,
) Error!DecodeResult {
    const blank_idx = charset.header.blank_index;
    const unk_idx = charset.header.unk_index;
    const skip_unk = (valid.decode_flags & flag_skip_unk) != 0;

    // Pass 1: validate all frames, compute collapsed metrics, and verify out_utf8 capacity
    // before writing any byte to caller memory.
    var prev_class: u32 = blank_idx;
    var active_run: bool = false;
    var active_run_peak: f32 = 0.0;

    var required_bytes: usize = 0;
    var emitted_tokens: u32 = 0;
    var blank_frames: u32 = 0;
    var unk_count: u32 = 0;
    var sum_peak_probs: f64 = 0.0;
    var min_peak_prob: f32 = 1.0;

    var t: usize = 0;
    while (t < valid.time_steps) : (t += 1) {
        const row_off = t * valid.class_stride;
        const step = try src.validateAndArgmax(row_off, valid.class_count, valid.score_mode);
        const class_id = step.best_idx;

        if (class_id == blank_idx) {
            if (active_run) {
                sum_peak_probs += @as(f64, active_run_peak);
                if (active_run_peak < min_peak_prob) min_peak_prob = active_run_peak;
                active_run = false;
            }
            blank_frames += 1;
            prev_class = blank_idx;
        } else if (class_id == prev_class and active_run) {
            if (step.prob > active_run_peak) active_run_peak = step.prob;
        } else {
            if (active_run) {
                sum_peak_probs += @as(f64, active_run_peak);
                if (active_run_peak < min_peak_prob) min_peak_prob = active_run_peak;
            }
            active_run = true;
            active_run_peak = step.prob;
            prev_class = class_id;
            emitted_tokens += 1;

            if (class_id == unk_idx) {
                unk_count += 1;
                if (!skip_unk) {
                    const glyph = charset.uncheckedGlyph(class_id);
                    required_bytes = try checkedAdd(required_bytes, glyph.len);
                }
            } else {
                const glyph = charset.uncheckedGlyph(class_id);
                required_bytes = try checkedAdd(required_bytes, glyph.len);
            }
        }
    }
    if (active_run) {
        sum_peak_probs += @as(f64, active_run_peak);
        if (active_run_peak < min_peak_prob) min_peak_prob = active_run_peak;
    }

    if (required_bytes > std.math.maxInt(u32) or required_bytes > out_utf8.len) {
        return Error.InvalidSize;
    }

    // Pass 2: materialize UTF-8 bytes after validation and bounds succeeded.
    var cursor: usize = 0;
    prev_class = blank_idx;
    t = 0;
    while (t < valid.time_steps) : (t += 1) {
        const class_id = src.fastArgmax(t * valid.class_stride, valid.class_count);
        if (class_id == blank_idx) {
            prev_class = blank_idx;
            continue;
        }
        if (class_id == prev_class) continue;
        prev_class = class_id;
        if (class_id == unk_idx and skip_unk) continue;
        const glyph = charset.uncheckedGlyph(class_id);
        if (glyph.len > 0) {
            @memcpy(out_utf8[cursor .. cursor + glyph.len], glyph);
            cursor += glyph.len;
        }
    }

    const conf_bps: u16 = if (emitted_tokens > 0)
        probToBps(@floatCast(sum_peak_probs / @as(f64, @floatFromInt(emitted_tokens))))
    else
        0;
    const min_conf_bps: u16 = if (emitted_tokens > 0) probToBps(min_peak_prob) else 0;
    const is_low = emitted_tokens == 0 or conf_bps < valid.low_thresh_bps;

    return .{
        .text_bytes = @intCast(cursor),
        .emitted_tokens = emitted_tokens,
        .blank_frames = blank_frames,
        .unk_count = unk_count,
        .confidence_bps = conf_bps,
        .min_token_confidence_bps = min_conf_bps,
        .low_confidence = is_low,
    };
}

fn validateDecodeArgs(charset: CharsetView, elem_count: usize, cfg: DecodeCfg) Error!ValidDecode {
    if (cfg.time_steps == 0) return Error.InvalidArg;
    const mode = cfg.score_mode;
    if ((cfg.decode_flags & ~flag_valid_mask) != 0) return Error.InvalidArg;
    if (cfg.low_confidence_thresh_bps > max_conf_bps) return Error.InvalidArg;
    if (cfg.expected_ocr_model != .none) {
        if (@backingInt(cfg.expected_ocr_model) != charset.header.ocr_model) return Error.ValidationFailed;
    }

    const class_count: usize = @intCast(charset.header.class_count);
    const class_stride: usize = if (cfg.class_stride == 0)
        class_count
    else if (cfg.class_stride < charset.header.class_count)
        return Error.InvalidArg
    else
        @intCast(cfg.class_stride);

    const time_steps: usize = @intCast(cfg.time_steps);
    const prefix_stride = try checkedMul(time_steps - 1, class_stride);
    const needed_elems = try checkedAdd(prefix_stride, class_count);
    if (elem_count < needed_elems) return Error.InvalidSize;

    return .{
        .time_steps = time_steps,
        .class_count = class_count,
        .class_stride = class_stride,
        .score_mode = mode,
        .decode_flags = cfg.decode_flags,
        .low_thresh_bps = cfg.low_confidence_thresh_bps,
    };
}

fn validateWriteInputs(opts: CharsetWriteOpts, glyphs: []const []const u8) Error!void {
    if (opts.ocr_model == .none) return Error.InvalidArg;
    if (opts.flags != 0) return Error.InvalidArg;
    if (glyphs.len < 2 or glyphs.len > max_classes) return Error.InvalidArg;
    if (opts.blank_index >= glyphs.len) return Error.InvalidArg;
    if (opts.unk_index != index_none and
        (opts.unk_index >= glyphs.len or opts.unk_index == opts.blank_index))
    {
        return Error.InvalidArg;
    }
    for (glyphs, 0..) |glyph, idx| {
        if (glyph.len > max_glyph_bytes) return Error.InvalidArg;
        if (idx != opts.blank_index and idx != opts.unk_index and glyph.len == 0) {
            return Error.InvalidArg;
        }
        if (!std.unicode.utf8ValidateSlice(glyph)) return Error.InvalidArg;
    }
}

fn parseScriptOcrModel(raw: u8) ?OcrModel {
    return switch (raw) {
        @backingInt(OcrModel.korean) => .korean,
        @backingInt(OcrModel.japanese) => .japanese,
        @backingInt(OcrModel.chinese) => .chinese,
        else => null,
    };
}

/// Pure IEEE-754 `exp(d)` for `d <= 0.0` avoiding external `libm` calls on bare-metal targets.
pub const expNegF32 = util.expNegF32;

fn probToBps(prob: f32) u16 {
    const clamped = std.math.clamp(prob, @as(f32, 0.0), @as(f32, 1.0));
    const scaled = std.math.clamp(
        clamped * @as(f32, @floatFromInt(max_conf_bps)) + @as(f32, 0.5),
        @as(f32, 0.0),
        @as(f32, @floatFromInt(max_conf_bps)),
    );
    return @intFromFloat(scaled);
}

const checkedAdd = util.checkedAddSize;
const checkedMul = util.checkedMulSize;
const readU16 = util.readU16;
const readU32 = util.readU32;
const writeU16 = util.writeU16;
const writeU32 = util.writeU32;
