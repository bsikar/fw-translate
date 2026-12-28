//! SPDX-License-Identifier: MIT
//! Copyright (c) 2026 Brighton Sikarskie
//!
//! Shared internal wire-encoding, overflow-checked arithmetic, alignment,
//! target feature detection, and zero-libm math helpers for `fw_translate`.

const builtin = @import("builtin");
const std = @import("std");
const err_mod = @import("err.zig");

pub const Error = err_mod.TranslateError;

/// Report whether this target enables ARMv8.1-M Helium MVE floating-point SIMD.
pub fn hasHeliumMve() bool {
    return comptime (builtin.cpu.arch == .thumb) and
        std.Target.arm.featureSetHas(builtin.cpu.features, .mve_fp);
}

/// Pure IEEE-754 `exp(d)` for `d <= 0.0` avoiding external `libm` calls on bare-metal targets.
pub fn expNegF32(d: f32) f32 {
    if (std.math.isNan(d)) return 0.0;
    if (d >= 0.0) return 1.0;
    if (d <= -87.3) return 0.0;
    const log2_e: f32 = 1.4426950408889634;
    const ln2_hi: f32 = 0.693145751953125;
    const ln2_lo: f32 = 1.4286067653301870e-6;
    const z: f32 = d * log2_e;
    const k: i32 = @intFromFloat(z - 0.5);
    const kf: f32 = @floatFromInt(k);
    const r: f32 = (d - kf * ln2_hi) - kf * ln2_lo;
    const poly: f32 = 1.0 + r * (1.0 + r * (0.5 + r * (1.0 / 6.0 + r * (1.0 / 24.0 + r * (1.0 / 120.0 + r * (1.0 / 720.0))))));
    const exp_bits: i32 = std.math.clamp(k + 127, 1, 254);
    const scale: f32 = @bitCast(@as(u32, @intCast(exp_bits)) << 23);
    return scale * poly;
}

/// Round `v` up to the next 4-byte boundary.
pub fn alignUp4(v: usize) usize {
    return (v + 3) & ~@as(usize, 3);
}

/// Return true if every byte in `bytes` is zero.
pub fn allZero(bytes: []const u8) bool {
    for (bytes) |b| {
        if (b != 0) return false;
    }
    return true;
}

/// Checked addition returning `Error.InvalidSize` on overflow.
pub fn checkedAddSize(a: usize, b: usize) Error!usize {
    return std.math.add(usize, a, b) catch Error.InvalidSize;
}

/// Checked multiplication returning `Error.InvalidSize` on overflow.
pub fn checkedMulSize(a: usize, b: usize) Error!usize {
    return std.math.mul(usize, a, b) catch Error.InvalidSize;
}

/// Checked addition returning `Error.OutOfRange` on overflow.
pub fn checkedAddRange(a: usize, b: usize) Error!usize {
    return std.math.add(usize, a, b) catch Error.OutOfRange;
}

/// Checked multiplication returning `Error.OutOfRange` on overflow.
pub fn checkedMulRange(a: usize, b: usize) Error!usize {
    return std.math.mul(usize, a, b) catch Error.OutOfRange;
}

pub fn readU16(bytes: []const u8, off: usize) u16 {
    return std.mem.readInt(u16, bytes[off..][0..2], .little);
}

pub fn readU32(bytes: []const u8, off: usize) u32 {
    return std.mem.readInt(u32, bytes[off..][0..4], .little);
}

pub fn readF32(bytes: []const u8, off: usize) f32 {
    return @bitCast(readU32(bytes, off));
}

pub fn writeU16(bytes: []u8, off: usize, val: u16) void {
    std.mem.writeInt(u16, bytes[off..][0..2], val, .little);
}

pub fn writeU32(bytes: []u8, off: usize, val: u32) void {
    std.mem.writeInt(u32, bytes[off..][0..4], val, .little);
}

pub fn writeF32(bytes: []u8, off: usize, val: f32) void {
    writeU32(bytes, off, @bitCast(val));
}

pub fn readU16Le(bytes: *const [2]u8) u16 {
    return std.mem.readInt(u16, bytes, .little);
}

pub fn readU32Le(bytes: *const [4]u8) u32 {
    return std.mem.readInt(u32, bytes, .little);
}

pub fn writeU16Le(dst: *[2]u8, value: u16) void {
    std.mem.writeInt(u16, dst, value, .little);
}

pub fn writeU32Le(dst: *[4]u8, value: u32) void {
    std.mem.writeInt(u32, dst, value, .little);
}
