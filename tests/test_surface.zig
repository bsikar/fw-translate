//! SPDX-License-Identifier: MIT
//! Copyright (c) 2026 Brighton Sikarskie
//!
//! Self-contained host framebuffer and bitmap font ladder test surface
//! implementing `overlay.Paint` for ARGB8888 (`Surface`) and packed gray4
//! (`EinkSurface`) without external graphics dependencies.

const std = @import("std");
const overlay = @import("overlay");

pub const Face = overlay.Face;
pub const Weight = overlay.Weight;

pub const Extent = struct {
    width: u32,
    height: u32,
};

pub const Capabilities = struct {
    pub const desktop_argb8888: overlay.CanvasCaps = .{
        .pixel_format = .argb8888,
        .color = 1,
        .alpha = 1,
        .gray4 = 0,
        .dither = 0,
        .line = 1,
        .blit = 1,
        .clip = 1,
    };

    pub const eink_gray4: overlay.CanvasCaps = .{
        .pixel_format = .gray4,
        .color = 0,
        .alpha = 0,
        .gray4 = 1,
        .dither = 1,
        .line = 1,
        .blit = 1,
        .clip = 1,
    };
};

fn fontMetrics(size: u8) struct { char_w: u32, height: u32 } {
    return switch (size) {
        0 => .{ .char_w = 8, .height = 16 },
        1, 10 => .{ .char_w = 18, .height = 36 },
        2 => .{ .char_w = 21, .height = 41 },
        3, 6 => .{ .char_w = 23, .height = 45 },
        4 => .{ .char_w = 26, .height = 52 },
        5 => .{ .char_w = 31, .height = 62 },
        7 => .{ .char_w = 40, .height = 81 },
        8 => .{ .char_w = 70, .height = 141 },
        9 => .{ .char_w = 16, .height = 32 },
        else => .{ .char_w = 8, .height = 16 },
    };
}

fn measureCstr(str: [*:0]const u8, weight: Weight, size: u8) Extent {
    const m = fontMetrics(size);
    const len: u32 = @intCast(std.mem.len(str));
    const bold_pad: u32 = @intFromBool(weight == .bold and len > 0);
    return .{
        .width = len * m.char_w + bold_pad,
        .height = m.height,
    };
}

fn toArgb(rgb: u32) u32 {
    return 0xFF000000 | (rgb & 0x00FFFFFF);
}

fn rgbToGray4(rgb: u32) u4 {
    const r = (rgb >> 16) & 0xFF;
    const g = (rgb >> 8) & 0xFF;
    const b = rgb & 0xFF;
    const luma = (77 * r + 150 * g + 29 * b) >> 8;
    return @intCast(luma >> 4);
}

const ClipStack = struct {
    items: [16]overlay.Rect = undefined,
    len: usize = 0,

    fn push(self: *ClipStack, r: overlay.Rect) void {
        if (self.len == self.items.len) return;
        const eff = if (self.len == 0) r else intersect(self.items[self.len - 1], r);
        self.items[self.len] = eff;
        self.len += 1;
    }

    fn pop(self: *ClipStack) void {
        if (self.len > 0) self.len -= 1;
    }

    fn contains(self: *const ClipStack, x: i32, y: i32) bool {
        if (self.len == 0) return true;
        const r = self.items[self.len - 1];
        return x >= r.x and y >= r.y and x < r.x + r.w and y < r.y + r.h;
    }

    fn intersect(a: overlay.Rect, b: overlay.Rect) overlay.Rect {
        const x0 = @max(a.x, b.x);
        const y0 = @max(a.y, b.y);
        const x1 = @min(a.x + a.w, b.x + b.w);
        const y1 = @min(a.y + a.h, b.y + b.h);
        return .{ .x = x0, .y = y0, .w = @max(x1 - x0, 0), .h = @max(y1 - y0, 0) };
    }
};

fn drawGlyphRun(surf: anytype, str: [*:0]const u8, x: i32, y: i32, size: u8, fg: u32, bg: u32) void {
    const m = fontMetrics(size);
    const cw: i32 = @intCast(m.char_w);
    const ch: i32 = @intCast(m.height);
    var idx: usize = 0;
    while (str[idx] != 0) : (idx += 1) {
        const c = str[idx];
        const gx = x + @as(i32, @intCast(idx)) * cw;
        surf.fill(.{ .x = gx, .y = y, .w = cw, .h = ch }, bg);
        if (c != ' ') {
            const pad_x: i32 = @max(@divFloor(cw, 5), 1);
            const pad_y: i32 = @max(@divFloor(ch, 5), 1);
            const stroke: i32 = @max(@divFloor(cw, 4), 1);
            const gw = @max(cw - 2 * pad_x, 1);
            const gh = @max(ch - 2 * pad_y, 1);
            surf.fill(.{ .x = gx + pad_x, .y = y + pad_y, .w = gw, .h = stroke }, fg);
            surf.fill(.{ .x = gx + pad_x, .y = y + pad_y, .w = stroke, .h = gh }, fg);
            if ((c & 1) != 0) {
                surf.fill(.{ .x = gx + pad_x, .y = y + pad_y + @divFloor(gh, 2), .w = gw, .h = stroke }, fg);
            }
        }
    }
}

pub const Surface = struct {
    pixels: []u32,
    width: u16,
    height: u16,
    clip: ClipStack = .{},

    pub fn init(allocator: std.mem.Allocator, width: u16, height: u16, fill_rgb: u32) !Surface {
        const pixels = try allocator.alloc(u32, @as(usize, width) * @as(usize, height));
        @memset(pixels, toArgb(fill_rgb));
        return .{ .pixels = pixels, .width = width, .height = height };
    }

    pub fn deinit(self: *Surface, allocator: std.mem.Allocator) void {
        allocator.free(self.pixels);
        self.* = undefined;
    }

    pub fn at(self: *const Surface, x: usize, y: usize) u32 {
        return self.pixels[y * @as(usize, self.width) + x];
    }

    pub fn putPixel(self: *Surface, x: i32, y: i32, rgb: u32) void {
        if (x < 0 or y < 0 or x >= @as(i32, self.width) or y >= @as(i32, self.height)) return;
        if (!self.clip.contains(x, y)) return;
        self.pixels[@as(usize, @intCast(y)) * @as(usize, self.width) + @as(usize, @intCast(x))] = toArgb(rgb);
    }

    pub fn fill(self: *Surface, r: overlay.Rect, rgb: u32) void {
        if (r.w <= 0 or r.h <= 0) return;
        var yy = r.y;
        while (yy < r.y + r.h) : (yy += 1) {
            var xx = r.x;
            while (xx < r.x + r.w) : (xx += 1) {
                self.putPixel(xx, yy, rgb);
            }
        }
    }

    pub fn line(self: *Surface, x0_in: i32, y0_in: i32, x1: i32, y1: i32, rgb: u32) void {
        var x0 = x0_in;
        var y0 = y0_in;
        const dx: i32 = @intCast(@abs(x1 - x0));
        const dy: i32 = -@as(i32, @intCast(@abs(y1 - y0)));
        const sx: i32 = if (x0 < x1) 1 else -1;
        const sy: i32 = if (y0 < y1) 1 else -1;
        var err = dx + dy;
        while (true) {
            self.putPixel(x0, y0, rgb);
            if (x0 == x1 and y0 == y1) break;
            const e2 = 2 * err;
            if (e2 >= dy) {
                err += dy;
                x0 += sx;
            }
            if (e2 <= dx) {
                err += dx;
                y0 += sy;
            }
        }
    }

    pub fn pushClip(self: *Surface, r: overlay.Rect) void {
        self.clip.push(r);
    }

    pub fn popClip(self: *Surface) void {
        self.clip.pop();
    }

    pub fn measureText(str: [*:0]const u8, face: Face) Extent {
        _ = face;
        return measureCstr(str, .regular, 0);
    }

    pub fn measureTextStyle(str: [*:0]const u8, face: Face, weight: Weight, size: u8) Extent {
        _ = face;
        return measureCstr(str, weight, size);
    }

    pub fn drawText(self: *Surface, str: [*:0]const u8, x: i32, y: i32, fg: u32, bg: u32) void {
        drawGlyphRun(self, str, x, y, 0, fg, bg);
    }

    pub fn drawTextStyle(
        self: *Surface,
        str: [*:0]const u8,
        x: i32,
        y: i32,
        face: Face,
        weight: Weight,
        size: u8,
        fg: u32,
        bg: u32,
    ) void {
        _ = face;
        _ = weight;
        drawGlyphRun(self, str, x, y, size, fg, bg);
    }
};

pub const EinkSurface = struct {
    pixels: []u8,
    width: u16,
    height: u16,
    stride: u16,
    clip: ClipStack = .{},

    pub fn packedRowBytes(width: u16) u16 {
        return (width + 1) / 2;
    }

    pub fn init(pixels: []u8, width: u16, height: u16, stride: u16, fill_rgb: u32) EinkSurface {
        const nib = rgbToGray4(fill_rgb);
        const packed_byte: u8 = (@as(u8, nib) << 4) | @as(u8, nib);
        @memset(pixels, packed_byte);
        return .{ .pixels = pixels, .width = width, .height = height, .stride = stride };
    }

    pub fn nibbleAt(self: *const EinkSurface, x: usize, y: usize) u4 {
        const byte = self.pixels[y * @as(usize, self.stride) + (x / 2)];
        return if ((x & 1) == 0) @intCast(byte >> 4) else @intCast(byte & 0x0F);
    }

    pub fn putPixel(self: *EinkSurface, x: i32, y: i32, rgb: u32) void {
        if (x < 0 or y < 0 or x >= @as(i32, self.width) or y >= @as(i32, self.height)) return;
        if (!self.clip.contains(x, y)) return;
        const ux: usize = @intCast(x);
        const uy: usize = @intCast(y);
        const idx = uy * @as(usize, self.stride) + (ux / 2);
        const nib: u8 = rgbToGray4(rgb);
        if ((ux & 1) == 0) {
            self.pixels[idx] = (self.pixels[idx] & 0x0F) | (nib << 4);
        } else {
            self.pixels[idx] = (self.pixels[idx] & 0xF0) | nib;
        }
    }

    pub fn fill(self: *EinkSurface, r: overlay.Rect, rgb: u32) void {
        if (r.w <= 0 or r.h <= 0) return;
        var yy = r.y;
        while (yy < r.y + r.h) : (yy += 1) {
            var xx = r.x;
            while (xx < r.x + r.w) : (xx += 1) {
                self.putPixel(xx, yy, rgb);
            }
        }
    }

    pub fn line(self: *EinkSurface, x0_in: i32, y0_in: i32, x1: i32, y1: i32, rgb: u32) void {
        var x0 = x0_in;
        var y0 = y0_in;
        const dx: i32 = @intCast(@abs(x1 - x0));
        const dy: i32 = -@as(i32, @intCast(@abs(y1 - y0)));
        const sx: i32 = if (x0 < x1) 1 else -1;
        const sy: i32 = if (y0 < y1) 1 else -1;
        var err = dx + dy;
        while (true) {
            self.putPixel(x0, y0, rgb);
            if (x0 == x1 and y0 == y1) break;
            const e2 = 2 * err;
            if (e2 >= dy) {
                err += dy;
                x0 += sx;
            }
            if (e2 <= dx) {
                err += dx;
                y0 += sy;
            }
        }
    }

    pub fn pushClip(self: *EinkSurface, r: overlay.Rect) void {
        self.clip.push(r);
    }

    pub fn popClip(self: *EinkSurface) void {
        self.clip.pop();
    }

    pub fn drawText(self: *EinkSurface, str: [*:0]const u8, x: i32, y: i32, fg: u32, bg: u32) void {
        drawGlyphRun(self, str, x, y, 0, fg, bg);
    }

    pub fn drawTextStyle(
        self: *EinkSurface,
        str: [*:0]const u8,
        x: i32,
        y: i32,
        face: Face,
        weight: Weight,
        size: u8,
        fg: u32,
        bg: u32,
    ) void {
        _ = face;
        _ = weight;
        drawGlyphRun(self, str, x, y, size, fg, bg);
    }
};

pub fn paintTable(comptime Target: type, target: *Target, caps: *const overlay.CanvasCaps) overlay.Paint {
    const Callbacks = struct {
        fn cast(user: ?*anyopaque) *Target {
            return @ptrCast(@alignCast(user.?));
        }
        fn fillRect(user: ?*anyopaque, x: i32, y: i32, w: i32, h: i32, color: u32) callconv(.c) void {
            cast(user).fill(.{ .x = x, .y = y, .w = w, .h = h }, color);
        }
        fn drawText(user: ?*anyopaque, x: i32, y: i32, str: [*:0]const u8, fg: u32, bg: u32) callconv(.c) void {
            cast(user).drawText(str, x, y, fg, bg);
        }
        fn textSize(_: ?*anyopaque, str: [*:0]const u8, out_w: *i32, out_h: *i32) callconv(.c) void {
            const ext = measureCstr(str, .regular, 0);
            out_w.* = @intCast(ext.width);
            out_h.* = @intCast(ext.height);
        }
        fn drawTextFace(user: ?*anyopaque, x: i32, y: i32, str: [*:0]const u8, _: u8, fg: u32, bg: u32) callconv(.c) void {
            cast(user).drawText(str, x, y, fg, bg);
        }
        fn textSizeFace(_: ?*anyopaque, str: [*:0]const u8, _: u8, out_w: *i32, out_h: *i32) callconv(.c) void {
            const ext = measureCstr(str, .regular, 0);
            out_w.* = @intCast(ext.width);
            out_h.* = @intCast(ext.height);
        }
        fn drawTextStyle(user: ?*anyopaque, x: i32, y: i32, str: [*:0]const u8, face: u8, weight: u8, size: u8, fg: u32, bg: u32) callconv(.c) void {
            cast(user).drawTextStyle(
                str,
                x,
                y,
                Face.fromRaw(face) orelse .sans,
                Weight.fromRaw(weight) orelse .regular,
                size,
                fg,
                bg,
            );
        }
        fn textSizeStyle(_: ?*anyopaque, str: [*:0]const u8, _: u8, weight: u8, size: u8, out_w: *i32, out_h: *i32) callconv(.c) void {
            const ext = measureCstr(str, Weight.fromRaw(weight) orelse .regular, size);
            out_w.* = @intCast(ext.width);
            out_h.* = @intCast(ext.height);
        }
        fn drawLine(user: ?*anyopaque, x0: i32, y0: i32, x1: i32, y1: i32, color: u32) callconv(.c) void {
            cast(user).line(x0, y0, x1, y1, color);
        }
        fn pushClip(user: ?*anyopaque, x: i32, y: i32, w: i32, h: i32) callconv(.c) void {
            cast(user).pushClip(.{ .x = x, .y = y, .w = w, .h = h });
        }
        fn popClip(user: ?*anyopaque) callconv(.c) void {
            cast(user).popClip();
        }
    };

    return .{
        .user = target,
        .fill_rect = Callbacks.fillRect,
        .draw_text = Callbacks.drawText,
        .text_size = Callbacks.textSize,
        .draw_text_face = Callbacks.drawTextFace,
        .text_size_face = Callbacks.textSizeFace,
        .draw_text_style = Callbacks.drawTextStyle,
        .text_size_style = Callbacks.textSizeStyle,
        .draw_line = Callbacks.drawLine,
        .push_clip = Callbacks.pushClip,
        .pop_clip = Callbacks.popClip,
        .caps = caps,
    };
}
