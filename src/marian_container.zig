//! SPDX-License-Identifier: MIT
//! Copyright (c) 2026 Brighton Sikarskie
//!
//! `TMNT` int8 Marian NMT container reader, CRC-32 validator, shortlist CSR
//! validator, and deterministic test/tool serializer.

const std = @import("std");
const crc32 = @import("crc32.zig");
const err_mod = @import("err.zig");
const tokenizer = @import("tokenizer.zig");
const util = @import("util.zig");

pub const Error = err_mod.TranslateError;

pub const magic: u32 = 0x544E_4D54; // Little-endian "TMNT".
pub const version: u16 = 1;
pub const header_bytes: usize = 84;
pub const tensor_desc_bytes: usize = 24;
pub const max_layers: u8 = 32;
pub const max_d_model: u16 = 2048;
pub const max_d_ff: u16 = 8192;
pub const max_seq_len: u16 = 2048;

pub const flag_pre_norm: u16 = 0x01;
pub const flag_scale_embed: u16 = 0x02;
pub const flag_tied_embed: u16 = 0x04;
pub const flag_decoder_ssru: u16 = 0x08;
pub const flag_zero_bos: u16 = 0x10;
pub const flag_valid_mask: u16 = 0x1F;

pub const open_fast: u8 = 0x00;
pub const open_verify_payload: u8 = 0x01;
pub const open_valid_mask: u8 = 0x01;
/// Upper bound on tensor quantization scale accepted by `TmntView.open` to avoid extreme overflow.
pub const max_tensor_scale: f32 = 1.0e18;

pub const global_tensor_count: usize = 8;
pub const enc_layer_tensor_count: usize = 16;
pub const dec_layer_tensor_count: usize = 26;
pub const ssru_dec_layer_tensor_count: usize = 21;

pub const shortlist_magic: u32 = 0x544C_5354; // Little-endian "TSLT".
pub const shortlist_version: u16 = 1;
pub const shortlist_header_bytes: usize = 16;

/// Validated CSR lexical shortlist view embedded inside `TMNT`.
pub const ShortlistView = struct {
    bytes: []const u8,
    src_vocab_size: u32,
    entry_count: u32,
    first_k: u16,

    /// Parse and bounds-validate a serialized `TSLT` lexical shortlist blob.
    pub fn parse(bytes: []const u8, vocab_size: u32) Error!ShortlistView {
        if (bytes.len < shortlist_header_bytes) return Error.InvalidSize;
        if (readU32(bytes, 0) != shortlist_magic) return Error.ValidationFailed;
        const ver = readU16(bytes, 4);
        const first_k = readU16(bytes, 6);
        const src_vocab = readU32(bytes, 8);
        const entry_count = readU32(bytes, 12);
        if (ver != shortlist_version or first_k > vocab_size) return Error.ValidationFailed;
        if (src_vocab != vocab_size) return Error.ValidationFailed;

        const row_offs_count = try checkedAdd(@as(usize, src_vocab), 1);
        const total_u32 = try checkedAdd(row_offs_count, @as(usize, entry_count));
        const expected_bytes = try checkedAdd(shortlist_header_bytes, try checkedMul(total_u32, 4));
        if (bytes.len != expected_bytes) return Error.InvalidSize;

        var prev: u32 = readU32(bytes, shortlist_header_bytes);
        if (prev != 0) return Error.ValidationFailed;
        var i: usize = 1;
        while (i < row_offs_count) : (i += 1) {
            const cur = readU32(bytes, shortlist_header_bytes + i * 4);
            if (cur < prev or cur > entry_count) return Error.ValidationFailed;
            prev = cur;
        }
        if (prev != entry_count) return Error.ValidationFailed;

        const entries_off = shortlist_header_bytes + row_offs_count * 4;
        var e: usize = 0;
        while (e < entry_count) : (e += 1) {
            if (readU32(bytes, entries_off + e * 4) >= vocab_size) return Error.ValidationFailed;
        }

        return .{
            .bytes = bytes,
            .src_vocab_size = src_vocab,
            .entry_count = entry_count,
            .first_k = first_k,
        };
    }

    /// Return CSR `(start, end)` entry range for `src_tok`.
    pub fn rowRange(self: ShortlistView, src_tok: u32) Error!struct { start: u32, end: u32 } {
        if (src_tok >= self.src_vocab_size) return Error.OutOfRange;
        const base = shortlist_header_bytes + @as(usize, src_tok) * 4;
        return .{
            .start = readU32(self.bytes, base),
            .end = readU32(self.bytes, base + 4),
        };
    }

    /// Bounds-checked alignment-safe `u32` candidate target token ID at entry index `idx`.
    pub fn entryAt(self: ShortlistView, idx: u32) Error!u32 {
        if (idx >= self.entry_count) return Error.OutOfRange;
        const off = shortlist_header_bytes + (@as(usize, self.src_vocab_size) + 1 + @as(usize, idx)) * 4;
        return readU32(self.bytes, off);
    }
};

/// Wire element encoding inside `TMNT` tensor descriptors.
pub const DType = enum(u8) {
    none = 0,
    i8 = 1,
    f32 = 2,

    /// Parse raw byte into `DType`.
    pub fn fromRaw(raw: u8) ?DType {
        return switch (raw) {
            0 => .none,
            1 => .i8,
            2 => .f32,
            else => null,
        };
    }
};

/// Parsed `TMNT` container header metadata.
pub const MarianHeader = struct {
    total_bytes: u32 = 0,
    meta_crc32: u32 = 0,
    payload_crc32: u32 = 0,
    vocab_size: u32 = 0,
    unk_id: u32 = 0,
    bos_id: u32 = 0,
    eos_id: u32 = 0,
    pad_id: u32 = 0,
    vocab_off: u32 = 0,
    vocab_bytes: u32 = 0,
    shortlist_off: u32 = 0,
    shortlist_bytes: u32 = 0,
    ln_eps: f32 = 1e-5,
    version: u16 = 0,
    model_flags: u16 = 0,
    d_model: u16 = 0,
    d_ff: u16 = 0,
    max_seq: u16 = 0,
    nmt_model: u8 = 0,
    num_heads: u8 = 0,
    num_enc_layers: u8 = 0,
    num_dec_layers: u8 = 0,
    reserved: [6]u8 = .{ 0, 0, 0, 0, 0, 0 },
};

/// Decode execution statistics.
pub const MarianStats = struct {
    weight_bytes_read: u64 = 0,
    generated_tokens: u32 = 0,
    stopped_on_eos: bool = false,
    used_helium_mve: bool = false,
};

/// Parsed tensor slice metadata referencing bytes inside a `TMNT` container.
pub const TensorRef = struct {
    dtype: DType,
    data_off: usize,
    data_bytes: usize,
    rows: usize,
    cols: usize,
    scale: f32,
    zero_point: i8,
};

/// Builder input descriptor for writing deterministic test/tool `TMNT` containers.
pub const TensorInput = struct {
    dtype: DType = .none,
    rows: u32 = 0,
    cols: u32 = 0,
    scale: f32 = 1.0,
    zero_point: i8 = 0,
    i8_data: []const i8 = &.{},
    f32_data: []const f32 = &.{},
    alias_slot: ?usize = null,
};

/// Builder options for `writeContainer()`.
pub const WriteOpts = struct {
    nmt_model: u8 = 1,
    model_flags: u16 = 0,
    num_heads: u8 = 1,
    num_enc_layers: u8 = 1,
    num_dec_layers: u8 = 1,
    d_model: u16 = 4,
    d_ff: u16 = 8,
    max_seq_len: u16 = 16,
    vocab_size: u32 = 8,
    unk_id: u32 = 0,
    bos_id: u32 = 1,
    eos_id: u32 = 2,
    pad_id: u32 = 3,
    ln_eps: f32 = 1e-5,
};

/// Zero-copy validated view over a `TMNT` Marian NMT container in external memory.
pub const TmntView = struct {
    pub const open_fast: u8 = 0x00;
    pub const open_verify_payload: u8 = 0x01;

    bytes: []const u8,
    header: MarianHeader,
    dir_off: usize,
    tensor_count: usize,
    weights_off: usize,
    weights_bytes: usize,

    /// Open and validate a `TMNT` container (`open_flags` controls full payload CRC-32 check).
    pub fn open(bytes: []const u8, open_flags: u8) Error!TmntView {
        if ((open_flags & ~open_valid_mask) != 0) return Error.InvalidArg;
        if (bytes.len < header_bytes) return Error.InvalidSize;
        if (readU32(bytes, 0) != magic) return Error.ValidationFailed;

        const ver = readU16(bytes, 4);
        const model_flags = readU16(bytes, 6);
        const total_bytes = readU32(bytes, 8);
        const meta_crc = readU32(bytes, 12);
        const payload_crc = readU32(bytes, 16);
        const nmt_model = bytes[20];
        const num_heads = bytes[21];
        const num_enc = bytes[22];
        const num_dec = bytes[23];
        const d_model = readU16(bytes, 24);
        const d_ff = readU16(bytes, 26);
        const max_seq = readU16(bytes, 28);
        const reserved0 = readU16(bytes, 30);
        const vocab_size = readU32(bytes, 32);
        const unk_id = readU32(bytes, 36);
        const bos_id = readU32(bytes, 40);
        const eos_id = readU32(bytes, 44);
        const pad_id = readU32(bytes, 48);
        const ln_eps = readF32(bytes, 52);
        const vocab_off = readU32(bytes, 56);
        const vocab_bytes = readU32(bytes, 60);
        const sl_off = readU32(bytes, 64);
        const sl_bytes = readU32(bytes, 68);
        const tensor_count = readU32(bytes, 72);
        const weights_off = readU32(bytes, 76);
        const weights_bytes = readU32(bytes, 80);

        if (ver != version or reserved0 != 0) return Error.ValidationFailed;
        if ((model_flags & ~flag_valid_mask) != 0) return Error.ValidationFailed;
        if (total_bytes != bytes.len) return Error.InvalidSize;
        if (nmt_model < 1 or nmt_model > 3) return Error.ValidationFailed;
        if (num_heads == 0 or d_model == 0 or d_model > max_d_model or (d_model % num_heads) != 0) {
            return Error.ValidationFailed;
        }
        if (d_ff == 0 or d_ff > max_d_ff) return Error.ValidationFailed;
        if (num_enc == 0 or num_enc > max_layers or num_dec == 0 or num_dec > max_layers) {
            return Error.ValidationFailed;
        }
        if (max_seq < 2 or max_seq > max_seq_len) return Error.ValidationFailed;
        if (vocab_size < 4) return Error.ValidationFailed;
        if (unk_id >= vocab_size or bos_id >= vocab_size or eos_id >= vocab_size or pad_id >= vocab_size) {
            return Error.ValidationFailed;
        }
        if ((model_flags & flag_zero_bos) == 0 and bos_id == eos_id) {
            return Error.ValidationFailed;
        }
        if (!std.math.isFinite(ln_eps) or ln_eps <= 0.0) return Error.ValidationFailed;

        const expected_tensors = expectedTensorCountForFlags(model_flags, num_enc, num_dec);
        if (tensor_count != expected_tensors) return Error.ValidationFailed;

        const dir_bytes = try checkedMul(@as(usize, tensor_count), tensor_desc_bytes);
        const dir_end = try checkedAdd(header_bytes, dir_bytes);
        const aligned_weights_off = alignUp4(dir_end);
        if (weights_off != aligned_weights_off) return Error.ValidationFailed;
        if (dir_end > bytes.len or weights_off > total_bytes) return Error.InvalidSize;
        const weights_end = try checkedAdd(@as(usize, weights_off), weights_bytes);
        if (weights_end > total_bytes) return Error.InvalidSize;

        // Verify metadata CRC-32 unconditionally (`[0..dir_end)` with field `[12..16)` zeroed).
        const got_meta_crc = crc32.crc32WithZeroWindow(bytes[0..dir_end], 12, 4);
        if (got_meta_crc != meta_crc) return Error.CrcMismatch;

        // Verify full payload CRC-32 (`[weights_off .. total_bytes)`) when requested.
        if ((open_flags & TmntView.open_verify_payload) != 0) {
            const got_payload_crc = crc32.crc32(bytes[weights_off..total_bytes]);
            if (got_payload_crc != payload_crc) return Error.CrcMismatch;
        }

        // Optional trailing sections must fit cleanly inside `[weights_end .. total_bytes]` without overlapping.
        try validateSpan(vocab_off, vocab_bytes, weights_end, total_bytes);
        try validateSpan(sl_off, sl_bytes, weights_end, total_bytes);
        if (sl_bytes > 0 and (sl_off & 3) != 0) return Error.ValidationFailed;
        if (vocab_bytes > 0 and sl_bytes > 0) {
            const vocab_end = try checkedAdd(@as(usize, vocab_off), vocab_bytes);
            const sl_end = try checkedAdd(@as(usize, sl_off), sl_bytes);
            if (!(vocab_end <= sl_off or sl_end <= vocab_off)) return Error.ValidationFailed;
        }

        const view: TmntView = .{
            .bytes = bytes,
            .header = .{
                .total_bytes = total_bytes,
                .meta_crc32 = meta_crc,
                .payload_crc32 = payload_crc,
                .vocab_size = vocab_size,
                .unk_id = unk_id,
                .bos_id = bos_id,
                .eos_id = eos_id,
                .pad_id = pad_id,
                .vocab_off = vocab_off,
                .vocab_bytes = vocab_bytes,
                .shortlist_off = sl_off,
                .shortlist_bytes = sl_bytes,
                .ln_eps = ln_eps,
                .version = ver,
                .model_flags = model_flags,
                .d_model = d_model,
                .d_ff = d_ff,
                .max_seq = max_seq,
                .nmt_model = nmt_model,
                .num_heads = num_heads,
                .num_enc_layers = num_enc,
                .num_dec_layers = num_dec,
                .reserved = .{ 0, 0, 0, 0, 0, 0 },
            },
            .dir_off = header_bytes,
            .tensor_count = @intCast(tensor_count),
            .weights_off = @intCast(weights_off),
            .weights_bytes = @intCast(weights_bytes),
        };
        try view.validateAllTensors();
        return view;
    }

    /// Read validated tensor metadata at `slot`.
    pub fn tensorAt(self: TmntView, slot: usize) Error!TensorRef {
        if (slot >= self.tensor_count) return Error.OutOfRange;
        const off = self.dir_off + slot * tensor_desc_bytes;
        const data_off = readU32(self.bytes, off + 0);
        const data_bytes = readU32(self.bytes, off + 4);
        const rows = readU32(self.bytes, off + 8);
        const cols = readU32(self.bytes, off + 12);
        const scale = readF32(self.bytes, off + 16);
        const dtype = DType.fromRaw(self.bytes[off + 20]) orelse return Error.ValidationFailed;
        const zp: i8 = @bitCast(self.bytes[off + 21]);
        if (self.bytes[off + 22] != 0 or self.bytes[off + 23] != 0) return Error.ValidationFailed;

        return .{
            .dtype = dtype,
            .data_off = @intCast(data_off),
            .data_bytes = @intCast(data_bytes),
            .rows = @intCast(rows),
            .cols = @intCast(cols),
            .scale = scale,
            .zero_point = zp,
        };
    }

    /// Bounds-checked borrow of signed `int8` payload slice for a validated `.i8` tensor.
    pub fn i8Slice(self: TmntView, ref: TensorRef) Error![]const i8 {
        if (ref.dtype != .i8) return Error.ValidationFailed;
        const end = try checkedAdd(ref.data_off, ref.data_bytes);
        if (end > self.bytes.len) return Error.OutOfRange;
        const u8s = self.bytes[ref.data_off..end];
        return std.mem.bytesAsSlice(i8, u8s);
    }

    /// Bounds-checked alignment-safe little-endian `f32` read from a `.f32` tensor element index.
    pub fn f32At(self: TmntView, ref: TensorRef, idx: usize) Error!f32 {
        if (ref.dtype != .f32) return Error.ValidationFailed;
        const byte_off = try checkedMul(idx, 4);
        const elem_end = try checkedAdd(byte_off, 4);
        if (elem_end > ref.data_bytes) return Error.OutOfRange;
        const abs_off = try checkedAdd(ref.data_off, byte_off);
        if (abs_off + 4 > self.bytes.len) return Error.OutOfRange;
        return readF32(self.bytes, abs_off);
    }

    /// Borrow raw embedded `TVOC` vocabulary slice, or `null` when absent.
    pub fn vocabBytes(self: TmntView) ?[]const u8 {
        if (self.header.vocab_off == 0 and self.header.vocab_bytes == 0) return null;
        const off: usize = @intCast(self.header.vocab_off);
        const len: usize = @intCast(self.header.vocab_bytes);
        return self.bytes[off .. off + len];
    }

    /// Return validated optional embedded `TVOC` tokenizer view, or `null` when absent.
    /// Cross-checks `vocab_size` and special token IDs against the enclosing `TMNT` header.
    pub fn vocabView(self: TmntView) Error!?tokenizer.TvocView {
        const raw = self.vocabBytes() orelse return null;
        const tvoc = try tokenizer.TvocView.open(raw);
        if (tvoc.header.vocab_size != self.header.vocab_size) return Error.ValidationFailed;
        if (tvoc.header.unk_id != self.header.unk_id) return Error.ValidationFailed;
        if (tvoc.header.eos_id != self.header.eos_id) return Error.ValidationFailed;
        if (tvoc.header.bos_id != tokenizer.none_id and tvoc.header.bos_id != self.header.bos_id) {
            return Error.ValidationFailed;
        }
        if (tvoc.header.pad_id != tokenizer.none_id and tvoc.header.pad_id != self.header.pad_id) {
            return Error.ValidationFailed;
        }
        return tvoc;
    }

    /// Return validated optional `TSLT` CSR shortlist view, or `null` when absent.
    pub fn shortlistView(self: TmntView) Error!?ShortlistView {
        return self.shortlist();
    }

    /// Return validated optional `TSLT` CSR shortlist view, or `null` when absent.
    pub fn shortlist(self: TmntView) Error!?ShortlistView {
        if (self.header.shortlist_off == 0 and self.header.shortlist_bytes == 0) return null;
        const off: usize = @intCast(self.header.shortlist_off);
        const len: usize = @intCast(self.header.shortlist_bytes);
        return try ShortlistView.parse(self.bytes[off .. off + len], self.header.vocab_size);
    }

    fn validateAllTensors(self: TmntView) Error!void {
        const h = self.header;
        const d: usize = @intCast(h.d_model);
        const ffn: usize = @intCast(h.d_ff);
        const v: usize = @intCast(h.vocab_size);
        const mseq: usize = @intCast(h.max_seq);

        // Globals (0..7)
        try self.expectTensor(0, true, .i8, v, d);
        try self.expectTensor(1, false, .f32, mseq, d);
        try self.expectTensor(2, true, .i8, v, d);
        try self.expectTensor(3, false, .f32, v, 1);
        try self.expectTensor(4, false, .f32, d, 1);
        try self.expectTensor(5, false, .f32, d, 1);
        try self.expectTensor(6, false, .f32, d, 1);
        try self.expectTensor(7, false, .f32, d, 1);
        const enc_ln_g = try self.tensorAt(4);
        const enc_ln_b = try self.tensorAt(5);
        if ((enc_ln_g.dtype == .none) != (enc_ln_b.dtype == .none)) return Error.ValidationFailed;
        const dec_ln_g = try self.tensorAt(6);
        const dec_ln_b = try self.tensorAt(7);
        if ((dec_ln_g.dtype == .none) != (dec_ln_b.dtype == .none)) return Error.ValidationFailed;

        var slot: usize = global_tensor_count;
        var el: u8 = 0;
        while (el < h.num_enc_layers) : (el += 1) {
            try self.expectProjAndLnBlock(slot, d, d);
            slot += 10;
            try self.expectFfnAndLnBlock(slot, d, ffn);
            slot += 6;
        }
        const dec_ssru = (h.model_flags & flag_decoder_ssru) != 0;
        var dl: u8 = 0;
        while (dl < h.num_dec_layers) : (dl += 1) {
            if (dec_ssru) {
                try self.expectSsruAndLnBlock(slot, d);
                slot += 5;
            } else {
                try self.expectProjAndLnBlock(slot, d, d);
                slot += 10;
            }
            try self.expectProjAndLnBlock(slot, d, d);
            slot += 10;
            try self.expectFfnAndLnBlock(slot, d, ffn);
            slot += 6;
        }
    }

    fn expectSsruAndLnBlock(self: TmntView, base: usize, d: usize) Error!void {
        try self.expectTensor(base + 0, true, .i8, d, d); // rnn_w
        try self.expectTensor(base + 1, true, .i8, d, d); // rnn_wf
        try self.expectTensor(base + 2, false, .f32, d, 1); // rnn_bf
        try self.expectTensor(base + 3, true, .f32, d, 1); // ln_g
        try self.expectTensor(base + 4, true, .f32, d, 1); // ln_b
    }

    fn expectProjAndLnBlock(self: TmntView, base: usize, rows: usize, cols: usize) Error!void {
        try self.expectTensor(base + 0, true, .i8, rows, cols); // q_w
        try self.expectTensor(base + 1, false, .f32, rows, 1); // q_b
        try self.expectTensor(base + 2, true, .i8, rows, cols); // key_w
        try self.expectTensor(base + 3, false, .f32, rows, 1); // key_b
        try self.expectTensor(base + 4, true, .i8, rows, cols); // v_w
        try self.expectTensor(base + 5, false, .f32, rows, 1); // v_b
        try self.expectTensor(base + 6, true, .i8, rows, cols); // o_w
        try self.expectTensor(base + 7, false, .f32, rows, 1); // o_b
        try self.expectTensor(base + 8, true, .f32, cols, 1); // ln_g
        try self.expectTensor(base + 9, true, .f32, cols, 1); // ln_b
    }

    fn expectFfnAndLnBlock(self: TmntView, base: usize, d: usize, ffn: usize) Error!void {
        try self.expectTensor(base + 0, true, .i8, ffn, d); // fc1_w
        try self.expectTensor(base + 1, false, .f32, ffn, 1); // fc1_b
        try self.expectTensor(base + 2, true, .i8, d, ffn); // fc2_w
        try self.expectTensor(base + 3, false, .f32, d, 1); // fc2_b
        try self.expectTensor(base + 4, true, .f32, d, 1); // ln_g
        try self.expectTensor(base + 5, true, .f32, d, 1); // ln_b
    }

    fn expectTensor(
        self: TmntView,
        slot: usize,
        required: bool,
        want_dtype: DType,
        want_rows: usize,
        want_cols: usize,
    ) Error!void {
        const ref = try self.tensorAt(slot);
        if (ref.dtype == .none) {
            if (required or ref.data_bytes != 0) return Error.ValidationFailed;
            return;
        }
        if (ref.dtype != want_dtype) return Error.ValidationFailed;
        if (ref.rows != want_rows or ref.cols != want_cols) return Error.ValidationFailed;
        const elem_bytes: usize = if (want_dtype == .i8) 1 else 4;
        const elems = try checkedMul(want_rows, want_cols);
        const expected_bytes = try checkedMul(elems, elem_bytes);
        if (ref.data_bytes != expected_bytes) return Error.ValidationFailed;
        if ((ref.data_off & 3) != 0) return Error.ValidationFailed;
        const end = try checkedAdd(ref.data_off, ref.data_bytes);
        if (ref.data_off < self.weights_off or end > self.weights_off + self.weights_bytes) {
            return Error.ValidationFailed;
        }
        if (!std.math.isFinite(ref.scale) or ref.scale <= 0.0 or ref.scale > max_tensor_scale) {
            return Error.ValidationFailed;
        }
        if (want_dtype == .f32) {
            var i: usize = 0;
            while (i < elems) : (i += 1) {
                if (!std.math.isFinite(try self.f32At(ref, i))) return Error.ValidationFailed;
            }
        }
    }
};

/// Compute exact tensor slot count for `(num_enc_layers, num_dec_layers)`.
pub fn decLayerStride(model_flags: u16) usize {
    return if ((model_flags & flag_decoder_ssru) != 0) ssru_dec_layer_tensor_count else dec_layer_tensor_count;
}

pub fn expectedTensorCount(num_enc_layers: u8, num_dec_layers: u8) usize {
    return expectedTensorCountForFlags(0, num_enc_layers, num_dec_layers);
}

pub fn expectedTensorCountForFlags(model_flags: u16, num_enc_layers: u8, num_dec_layers: u8) usize {
    return global_tensor_count +
        @as(usize, num_enc_layers) * enc_layer_tensor_count +
        @as(usize, num_dec_layers) * decLayerStride(model_flags);
}

/// Serialize a deterministic CRC-32-protected `TMNT` container into `out`.
pub fn writeContainer(
    opts: WriteOpts,
    inputs: []const TensorInput,
    out: []u8,
) Error!usize {
    return writeContainerWithShortlist(opts, inputs, null, out);
}

/// Serialize a deterministic `TMNT` container with optional `TSLT` CSR shortlist section.
pub fn writeContainerWithShortlist(
    opts: WriteOpts,
    inputs: []const TensorInput,
    shortlist_rows: ?[]const []const u32,
    out: []u8,
) Error!usize {
    return writeContainerWithShortlistFirstK(opts, inputs, shortlist_rows, 0, out);
}

/// Serialize a deterministic `TMNT` container with optional `TSLT` CSR shortlist and top-K seed.
pub fn writeContainerWithShortlistFirstK(
    opts: WriteOpts,
    inputs: []const TensorInput,
    shortlist_rows: ?[]const []const u32,
    first_k: u16,
    out: []u8,
) Error!usize {
    return writeContainerWithVocabAndShortlist(opts, inputs, null, shortlist_rows, first_k, out);
}

/// Serialize a deterministic single-file `TMNT` container embedding optional `TVOC` vocabulary
/// (`0x38`/`0x3C`) and optional `TSLT` CSR shortlist (`0x40`/`0x44`) under `payload_crc32`.
pub fn writeContainerWithVocabAndShortlist(
    opts: WriteOpts,
    inputs: []const TensorInput,
    vocab_blob: ?[]const u8,
    shortlist_rows: ?[]const []const u32,
    first_k: u16,
    out: []u8,
) Error!usize {
    const exp_count = expectedTensorCountForFlags(opts.model_flags, opts.num_enc_layers, opts.num_dec_layers);
    if (inputs.len != exp_count) return Error.InvalidArg;

    const dir_bytes = exp_count * tensor_desc_bytes;
    const weights_off = alignUp4(header_bytes + dir_bytes);
    if (out.len < weights_off) return Error.InvalidSize;

    var cursor: usize = weights_off;

    for (inputs, 0..) |inp, idx| {
        const slot_off = header_bytes + idx * tensor_desc_bytes;
        if (inp.dtype == .none) {
            writeDesc(out, slot_off, 0, 0, 0, 0, 1.0, 0, 0);
            continue;
        }
        if (inp.alias_slot) |src_idx| {
            if (src_idx >= idx or inputs[src_idx].dtype == .none) return Error.InvalidArg;
            const src_desc_off = header_bytes + src_idx * tensor_desc_bytes;
            const src_off = readU32(out, src_desc_off + 0);
            const byte_len = readU32(out, src_desc_off + 4);
            writeDesc(out, slot_off, src_off, byte_len, inp.rows, inp.cols, inp.scale, @backingInt(inp.dtype), inp.zero_point);
            continue;
        }

        const aligned_cursor = std.math.add(usize, cursor, 3) catch return Error.InvalidSize;
        const next_cursor = aligned_cursor & ~@as(usize, 3);
        if (next_cursor > out.len) return Error.InvalidSize;
        if (next_cursor > cursor) @memset(out[cursor..next_cursor], 0);
        cursor = next_cursor;
        const start_off_u32 = std.math.cast(u32, cursor) orelse return Error.InvalidSize;
        if (inp.dtype == .i8) {
            const len_u32 = std.math.cast(u32, inp.i8_data.len) orelse return Error.InvalidSize;
            if (inp.i8_data.len > out.len - cursor) return Error.InvalidSize;
            for (inp.i8_data, 0..) |v, k| {
                out[cursor + k] = @bitCast(v);
            }
            cursor += inp.i8_data.len;
            writeDesc(out, slot_off, start_off_u32, len_u32, inp.rows, inp.cols, inp.scale, 1, inp.zero_point);
        } else {
            const byte_len = std.math.mul(usize, inp.f32_data.len, 4) catch return Error.InvalidSize;
            const len_u32 = std.math.cast(u32, byte_len) orelse return Error.InvalidSize;
            if (byte_len > out.len - cursor) return Error.InvalidSize;
            for (inp.f32_data, 0..) |v, k| {
                writeF32(out, cursor + k * 4, v);
            }
            cursor += byte_len;
            writeDesc(out, slot_off, start_off_u32, len_u32, inp.rows, inp.cols, inp.scale, 2, 0);
        }
    }

    const aligned_end = std.math.add(usize, cursor, 3) catch return Error.InvalidSize;
    const weights_end = aligned_end & ~@as(usize, 3);
    if (out.len < weights_end) return Error.InvalidSize;
    @memset(out[cursor..weights_end], 0);
    const weights_bytes = weights_end - weights_off;
    const dir_end = header_bytes + dir_bytes;
    if (weights_off > dir_end) {
        @memset(out[dir_end..weights_off], 0);
    }

    var vocab_off: u32 = 0;
    var vocab_bytes: u32 = 0;
    var tail_cursor: usize = weights_end;
    if (vocab_blob) |vb| {
        const tvoc = try tokenizer.TvocView.open(vb);
        if (tvoc.header.vocab_size != opts.vocab_size) return Error.ValidationFailed;
        const vocab_end = std.math.add(usize, tail_cursor, vb.len) catch return Error.InvalidSize;
        if (out.len < vocab_end) return Error.InvalidSize;
        vocab_off = std.math.cast(u32, tail_cursor) orelse return Error.InvalidSize;
        vocab_bytes = std.math.cast(u32, vb.len) orelse return Error.InvalidSize;
        @memcpy(out[tail_cursor..vocab_end], vb);
        tail_cursor = vocab_end;
    }

    var sl_off: u32 = 0;
    var sl_bytes: u32 = 0;
    if (shortlist_rows) |rows| {
        if (rows.len != opts.vocab_size) return Error.InvalidArg;
        const sl_start_unaligned = std.math.add(usize, tail_cursor, 3) catch return Error.InvalidSize;
        const sl_start = sl_start_unaligned & ~@as(usize, 3);
        var entry_total: usize = 0;
        for (rows) |r| {
            entry_total = std.math.add(usize, entry_total, r.len) catch return Error.InvalidSize;
        }
        const entry_total_u32 = std.math.cast(u32, entry_total) orelse return Error.InvalidSize;
        const sl_words = std.math.add(usize, rows.len + 1, entry_total) catch return Error.InvalidSize;
        const sl_body = std.math.mul(usize, sl_words, 4) catch return Error.InvalidSize;
        const sl_sz = std.math.add(usize, shortlist_header_bytes, sl_body) catch return Error.InvalidSize;
        const sl_end = std.math.add(usize, sl_start, sl_sz) catch return Error.InvalidSize;
        if (out.len < sl_end) return Error.InvalidSize;
        if (sl_start > tail_cursor) @memset(out[tail_cursor..sl_start], 0);
        sl_off = std.math.cast(u32, sl_start) orelse return Error.InvalidSize;
        sl_bytes = std.math.cast(u32, sl_sz) orelse return Error.InvalidSize;

        if (first_k > opts.vocab_size) return Error.InvalidArg;
        writeU32(out, sl_start + 0, shortlist_magic);
        writeU16(out, sl_start + 4, shortlist_version);
        writeU16(out, sl_start + 6, first_k);
        writeU32(out, sl_start + 8, opts.vocab_size);
        writeU32(out, sl_start + 12, entry_total_u32);

        var running: u32 = 0;
        var ent_cursor: usize = sl_start + shortlist_header_bytes + (rows.len + 1) * 4;
        for (rows, 0..) |r, idx| {
            writeU32(out, sl_start + shortlist_header_bytes + idx * 4, running);
            for (r) |tok| {
                if (tok >= opts.vocab_size) return Error.InvalidArg;
                writeU32(out, ent_cursor, tok);
                ent_cursor += 4;
            }
            running += @intCast(r.len);
        }
        writeU32(out, sl_start + shortlist_header_bytes + rows.len * 4, running);
        tail_cursor = sl_end;
    }
    const total_bytes: usize = tail_cursor;

    const total_bytes_u32 = std.math.cast(u32, total_bytes) orelse return Error.InvalidSize;
    @memset(out[0..header_bytes], 0);
    writeU32(out, 0, magic);
    writeU16(out, 4, version);
    writeU16(out, 6, opts.model_flags);
    writeU32(out, 8, total_bytes_u32);
    out[20] = opts.nmt_model;
    out[21] = opts.num_heads;
    out[22] = opts.num_enc_layers;
    out[23] = opts.num_dec_layers;
    writeU16(out, 24, opts.d_model);
    writeU16(out, 26, opts.d_ff);
    writeU16(out, 28, opts.max_seq_len);
    writeU16(out, 30, 0);
    writeU32(out, 32, opts.vocab_size);
    writeU32(out, 36, opts.unk_id);
    writeU32(out, 40, opts.bos_id);
    writeU32(out, 44, opts.eos_id);
    writeU32(out, 48, opts.pad_id);
    writeF32(out, 52, opts.ln_eps);
    writeU32(out, 56, vocab_off);
    writeU32(out, 60, vocab_bytes);
    writeU32(out, 64, sl_off);
    writeU32(out, 68, sl_bytes);
    writeU32(out, 72, @intCast(exp_count));
    writeU32(out, 76, @intCast(weights_off));
    writeU32(out, 80, @intCast(weights_bytes));

    const payload_crc = crc32.crc32(out[weights_off..total_bytes]);
    writeU32(out, 16, payload_crc);
    const meta_crc = crc32.crc32WithZeroWindow(out[0..dir_end], 12, 4);
    writeU32(out, 12, meta_crc);
    return total_bytes;
}

fn writeDesc(
    out: []u8,
    off: usize,
    data_off: u32,
    data_bytes: u32,
    rows: u32,
    cols: u32,
    scale: f32,
    dtype: u8,
    zp: i8,
) void {
    writeU32(out, off + 0, data_off);
    writeU32(out, off + 4, data_bytes);
    writeU32(out, off + 8, rows);
    writeU32(out, off + 12, cols);
    writeF32(out, off + 16, scale);
    out[off + 20] = dtype;
    out[off + 21] = @bitCast(zp);
    out[off + 22] = 0;
    out[off + 23] = 0;
}

fn validateSpan(off: u32, len: u32, min_off: usize, max_off: usize) Error!void {
    if (off == 0 and len == 0) return;
    if (len == 0 or off < min_off) return Error.ValidationFailed;
    const end = try checkedAdd(@as(usize, off), len);
    if (end > max_off) return Error.InvalidSize;
}

/// Seekable byte-source callback for streaming `.tmnt` weights from SD / OSPI NOR
/// without loading multi-tens-of-MiB models whole into SDRAM (RA8FW-2506).
pub const StreamReader = struct {
    ctx: *anyopaque,
    read_at: *const fn (ctx: *anyopaque, offset: u64, dst: []u8) Error!usize,
    total_bytes: u64,

    pub fn readExact(self: StreamReader, offset: u64, dst: []u8) Error!void {
        const end = std.math.add(u64, offset, dst.len) catch return Error.OutOfRange;
        if (end > self.total_bytes) return Error.InvalidSize;
        var done: usize = 0;
        while (done < dst.len) {
            const n = try self.read_at(self.ctx, offset + done, dst[done..]);
            if (n == 0 or n > dst.len - done) return Error.InvalidSize;
            done += n;
        }
    }
};

/// Validated metadata-only `TMNT` handle backed by a caller-supplied `meta_buf`
/// (holding `[0..dir_end)`, typically ~2-6 KiB) + `StreamReader` for paged/row-chunked
/// reads of weights, `TVOC`, and `TSLT` directly from flash/SD.
pub const TmntStreamView = struct {
    reader: StreamReader,
    meta_bytes: []const u8,
    header: MarianHeader,
    dir_off: usize,
    tensor_count: usize,
    weights_off: usize,
    weights_bytes: usize,

    /// Minimum `meta_buf` capacity needed to hold the header + full tensor directory.
    pub fn requiredMetaBytes(num_enc_layers: u8, num_dec_layers: u8, model_flags: u16) Error!usize {
        if (num_enc_layers == 0 or num_enc_layers > max_layers or
            num_dec_layers == 0 or num_dec_layers > max_layers)
        {
            return Error.ValidationFailed;
        }
        const count = expectedTensorCountForFlags(model_flags, num_enc_layers, num_dec_layers);
        const dir_bytes = try checkedMul(count, tensor_desc_bytes);
        return checkedAdd(header_bytes, dir_bytes);
    }

    /// Open and validate `TMNT` header + directory CRC-32 from `reader` into `meta_buf`.
    /// Does not require loading weight payloads into RAM.
    pub fn open(reader: StreamReader, meta_buf: []u8) Error!TmntStreamView {
        if (reader.total_bytes < header_bytes or meta_buf.len < header_bytes) return Error.InvalidSize;
        try reader.readExact(0, meta_buf[0..header_bytes]);

        if (readU32(meta_buf, 0) != magic) return Error.ValidationFailed;
        const ver = readU16(meta_buf, 4);
        const model_flags = readU16(meta_buf, 6);
        const total_bytes = readU32(meta_buf, 8);
        const meta_crc = readU32(meta_buf, 12);
        const payload_crc = readU32(meta_buf, 16);
        const nmt_model = meta_buf[20];
        const num_heads = meta_buf[21];
        const num_enc = meta_buf[22];
        const num_dec = meta_buf[23];
        const d_model = readU16(meta_buf, 24);
        const d_ff = readU16(meta_buf, 26);
        const max_seq = readU16(meta_buf, 28);
        const reserved0 = readU16(meta_buf, 30);
        const vocab_size = readU32(meta_buf, 32);
        const unk_id = readU32(meta_buf, 36);
        const bos_id = readU32(meta_buf, 40);
        const eos_id = readU32(meta_buf, 44);
        const pad_id = readU32(meta_buf, 48);
        const ln_eps = readF32(meta_buf, 52);
        const vocab_off = readU32(meta_buf, 56);
        const vocab_bytes = readU32(meta_buf, 60);
        const sl_off = readU32(meta_buf, 64);
        const sl_bytes = readU32(meta_buf, 68);
        const tensor_count = readU32(meta_buf, 72);
        const weights_off = readU32(meta_buf, 76);
        const weights_bytes = readU32(meta_buf, 80);

        if (ver != version or reserved0 != 0) return Error.ValidationFailed;
        if ((model_flags & ~flag_valid_mask) != 0) return Error.ValidationFailed;
        if (@as(u64, total_bytes) != reader.total_bytes) return Error.InvalidSize;
        if (nmt_model < 1 or nmt_model > 3) return Error.ValidationFailed;
        if (num_heads == 0 or d_model == 0 or d_model > max_d_model or (d_model % num_heads) != 0) {
            return Error.ValidationFailed;
        }
        if (d_ff == 0 or d_ff > max_d_ff) return Error.ValidationFailed;
        if (num_enc == 0 or num_enc > max_layers or num_dec == 0 or num_dec > max_layers) {
            return Error.ValidationFailed;
        }
        if (max_seq < 2 or max_seq > max_seq_len) return Error.ValidationFailed;
        if (vocab_size < 4) return Error.ValidationFailed;
        if (unk_id >= vocab_size or bos_id >= vocab_size or eos_id >= vocab_size or pad_id >= vocab_size) {
            return Error.ValidationFailed;
        }
        if ((model_flags & flag_zero_bos) == 0 and bos_id == eos_id) return Error.ValidationFailed;
        if (!std.math.isFinite(ln_eps) or ln_eps <= 0.0) return Error.ValidationFailed;

        const expected_tensors = expectedTensorCountForFlags(model_flags, num_enc, num_dec);
        if (tensor_count != expected_tensors) return Error.ValidationFailed;

        const dir_bytes = try checkedMul(@as(usize, tensor_count), tensor_desc_bytes);
        const dir_end = try checkedAdd(header_bytes, dir_bytes);
        if (meta_buf.len < dir_end) return Error.InvalidSize;
        const aligned_weights_off = alignUp4(dir_end);
        if (weights_off != aligned_weights_off or weights_off > total_bytes) return Error.ValidationFailed;
        const weights_end = try checkedAdd(@as(usize, weights_off), weights_bytes);
        if (weights_end > total_bytes) return Error.InvalidSize;

        try reader.readExact(header_bytes, meta_buf[header_bytes..dir_end]);
        const got_meta_crc = crc32.crc32WithZeroWindow(meta_buf[0..dir_end], 12, 4);
        if (got_meta_crc != meta_crc) return Error.CrcMismatch;

        try validateSpan(vocab_off, vocab_bytes, weights_end, total_bytes);
        try validateSpan(sl_off, sl_bytes, weights_end, total_bytes);
        if (sl_bytes > 0 and (sl_off & 3) != 0) return Error.ValidationFailed;
        if (vocab_bytes > 0 and sl_bytes > 0) {
            const vocab_end = try checkedAdd(@as(usize, vocab_off), vocab_bytes);
            const sl_end = try checkedAdd(@as(usize, sl_off), sl_bytes);
            if (!(vocab_end <= sl_off or sl_end <= vocab_off)) return Error.ValidationFailed;
        }

        const sv: TmntStreamView = .{
            .reader = reader,
            .meta_bytes = meta_buf[0..dir_end],
            .header = .{
                .total_bytes = total_bytes,
                .meta_crc32 = meta_crc,
                .payload_crc32 = payload_crc,
                .vocab_size = vocab_size,
                .unk_id = unk_id,
                .bos_id = bos_id,
                .eos_id = eos_id,
                .pad_id = pad_id,
                .vocab_off = vocab_off,
                .vocab_bytes = vocab_bytes,
                .shortlist_off = sl_off,
                .shortlist_bytes = sl_bytes,
                .ln_eps = ln_eps,
                .version = ver,
                .model_flags = model_flags,
                .d_model = d_model,
                .d_ff = d_ff,
                .max_seq = max_seq,
                .nmt_model = nmt_model,
                .num_heads = num_heads,
                .num_enc_layers = num_enc,
                .num_dec_layers = num_dec,
                .reserved = .{ 0, 0, 0, 0, 0, 0 },
            },
            .dir_off = header_bytes,
            .tensor_count = @intCast(tensor_count),
            .weights_off = @intCast(weights_off),
            .weights_bytes = @intCast(weights_bytes),
        };
        var slot: usize = 0;
        while (slot < sv.tensor_count) : (slot += 1) {
            const ref = try sv.tensorAt(slot);
            if (ref.dtype == .none) {
                if (ref.data_bytes != 0) return Error.ValidationFailed;
                continue;
            }
            const elem_bytes: usize = if (ref.dtype == .i8) 1 else 4;
            const elems = try checkedMul(ref.rows, ref.cols);
            const exp_bytes = try checkedMul(elems, elem_bytes);
            if (ref.data_bytes != exp_bytes or (ref.data_off & 3) != 0) return Error.ValidationFailed;
            const end = try checkedAdd(ref.data_off, ref.data_bytes);
            if (ref.data_off < sv.weights_off or end > sv.weights_off + sv.weights_bytes) {
                return Error.ValidationFailed;
            }
            if (!std.math.isFinite(ref.scale) or ref.scale <= 0.0 or ref.scale > max_tensor_scale) {
                return Error.ValidationFailed;
            }
        }
        const g4 = try sv.tensorAt(4);
        const g5 = try sv.tensorAt(5);
        if ((g4.dtype == .none) != (g5.dtype == .none)) return Error.ValidationFailed;
        const g6 = try sv.tensorAt(6);
        const g7 = try sv.tensorAt(7);
        if ((g6.dtype == .none) != (g7.dtype == .none)) return Error.ValidationFailed;
        return sv;
    }

    /// Read validated tensor metadata descriptor at `slot` from the in-RAM directory cache.
    pub fn tensorAt(self: TmntStreamView, slot: usize) Error!TensorRef {
        if (slot >= self.tensor_count) return Error.OutOfRange;
        const off = self.dir_off + slot * tensor_desc_bytes;
        const data_off = readU32(self.meta_bytes, off + 0);
        const data_bytes = readU32(self.meta_bytes, off + 4);
        const rows = readU32(self.meta_bytes, off + 8);
        const cols = readU32(self.meta_bytes, off + 12);
        const scale = readF32(self.meta_bytes, off + 16);
        const dtype = DType.fromRaw(self.meta_bytes[off + 20]) orelse return Error.ValidationFailed;
        const zp: i8 = @bitCast(self.meta_bytes[off + 21]);
        if (self.meta_bytes[off + 22] != 0 or self.meta_bytes[off + 23] != 0) return Error.ValidationFailed;
        return .{
            .dtype = dtype,
            .data_off = @intCast(data_off),
            .data_bytes = @intCast(data_bytes),
            .rows = @intCast(rows),
            .cols = @intCast(cols),
            .scale = scale,
            .zero_point = zp,
        };
    }

    /// Stream rows `[row_start .. row_start + row_count)` of an `.i8` tensor into `dst_rows`.
    pub fn readI8Rows(
        self: TmntStreamView,
        ref: TensorRef,
        row_start: usize,
        row_count: usize,
        dst_rows: []i8,
    ) Error![]const i8 {
        if (ref.dtype != .i8) return Error.ValidationFailed;
        const row_end = try checkedAdd(row_start, row_count);
        if (row_end > ref.rows) return Error.OutOfRange;
        const byte_off = try checkedMul(row_start, ref.cols);
        const byte_len = try checkedMul(row_count, ref.cols);
        if (dst_rows.len < byte_len) return Error.InvalidSize;
        const abs_off: u64 = @as(u64, ref.data_off) + @as(u64, byte_off);
        const dst_u8: []u8 = std.mem.sliceAsBytes(dst_rows[0..byte_len]);
        try self.reader.readExact(abs_off, dst_u8);
        return dst_rows[0..byte_len];
    }

    /// Stream elements `[elem_start .. elem_start + elem_count)` of an `.f32` tensor into `dst`.
    pub fn readF32Slice(
        self: TmntStreamView,
        ref: TensorRef,
        elem_start: usize,
        elem_count: usize,
        dst: []f32,
        io_tmp: []u8,
    ) Error![]const f32 {
        if (ref.dtype != .f32) return Error.ValidationFailed;
        const total_elems = try checkedMul(ref.rows, ref.cols);
        const elem_end = try checkedAdd(elem_start, elem_count);
        if (elem_end > total_elems) return Error.OutOfRange;
        if (dst.len < elem_count or io_tmp.len < 4) return Error.InvalidSize;

        const chunk_elems_max = io_tmp.len / 4;
        var done: usize = 0;
        while (done < elem_count) {
            const take = @min(chunk_elems_max, elem_count - done);
            const byte_len = take * 4;
            const abs_off: u64 = @as(u64, ref.data_off) + @as(u64, (elem_start + done) * 4);
            try self.reader.readExact(abs_off, io_tmp[0..byte_len]);
            var k: usize = 0;
            while (k < take) : (k += 1) {
                const v = readF32(io_tmp, k * 4);
                if (!std.math.isFinite(v)) return Error.ValidationFailed;
                dst[done + k] = v;
            }
            done += take;
        }
        return dst[0..elem_count];
    }

    /// Verify `payload_crc32` incrementally using a small caller-provided `io_tmp` buffer.
    pub fn verifyPayloadCrc(self: TmntStreamView, io_tmp: []u8) Error!void {
        if (io_tmp.len == 0) return Error.InvalidSize;
        var crc: u32 = 0xFFFF_FFFF;
        var cursor: u64 = self.weights_off;
        const end: u64 = self.header.total_bytes;
        while (cursor < end) {
            const chunk: usize = @intCast(@min(@as(u64, io_tmp.len), end - cursor));
            try self.reader.readExact(cursor, io_tmp[0..chunk]);
            crc = crc32.update(crc, io_tmp[0..chunk]);
            cursor += chunk;
        }
        if ((crc ^ 0xFFFF_FFFF) != self.header.payload_crc32) return Error.CrcMismatch;
    }
};

const alignUp4 = util.alignUp4;
const checkedAdd = util.checkedAddSize;
const checkedMul = util.checkedMulSize;
const readU16 = util.readU16;
const readU32 = util.readU32;
const readF32 = util.readF32;
const writeU16 = util.writeU16;
const writeU32 = util.writeU32;
const writeF32 = util.writeF32;
