//! SPDX-License-Identifier: MIT
//! Copyright (c) 2026 Brighton Sikarskie
//!
//! Pure-Zig smoke test for the `fw_translate` public module surface.

const std = @import("std");
const fw_translate = @import("fw_translate");

test "fw_translate public surface exposes nonzero workspace sizes and CRC-32" {
    try std.testing.expect(fw_translate.chapter_job.requiredWorkBytes() > 0);
    const det_work = try fw_translate.detector_post.minWorkBytes(64, 16);
    try std.testing.expect(det_work > 0);
    try std.testing.expectEqual(@as(u32, 0xCBF4_3926), fw_translate.crc32.crc32("123456789"));
}
