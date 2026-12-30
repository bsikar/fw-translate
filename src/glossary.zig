//! SPDX-License-Identifier: MIT
//! Copyright (c) 2026 Brighton Sikarskie
//!
//! Per-series plain UTF-8 TSV glossary (`source\ttarget\n`, optional `#`
//! comments), recurring-name candidate extraction, consistent honorific
//! policy, and placeholder substitution / restoration. Zero dynamic memory
//! allocation and zero stack-buffer churn across both in-memory tables and
//! read-only TSV slice views.

const std = @import("std");
const err_mod = @import("err.zig");
const sidecar = @import("sidecar.zig");
const util = @import("util.zig");
const lang_mod = @import("lang.zig");

pub const Error = err_mod.TranslateError;
pub const Language = sidecar.Language;

pub const max_entries: usize = 256;
pub const max_pool_bytes: usize = 16384;
pub const max_plan_items: usize = 64;
pub const max_candidates: usize = 128;
pub const max_view_entries: usize = 2048;
pub const placeholder_len: usize = 7; // "__G00__" .. "__G63__".

/// Canonical honorific policy applied uniformly when substituting and restoring names.
pub const Honorific = enum(u8) {
    none = 0,
    ja_san = 1,
    ja_sama = 2,
    ja_kun = 3,
    ja_chan = 4,
    ja_sensei = 5,
    ja_senpai = 6,
    ja_dono = 7,
    ko_nim = 8,
    ko_ssi = 9,
    ko_gun = 10,
    ko_yang = 11,
    ko_seonsaengnim = 12,
    ko_sunbae = 13,
    ko_hyung = 14,
    ko_oppa = 15,
    ko_noona = 16,
    ko_unnie = 17,
    ja_shi = 18,
    zh_ge = 19,
    zh_jie = 20,
    zh_shixiong = 21,
    zh_shijie = 22,
    zh_laoshi = 23,
    zh_daren = 24,
    zh_qianbei = 25,

    /// Consistent ASCII suffix policy (keeps `-san`/`-nim`/`-shixiong` style suffixes).
    pub fn englishSuffix(self: Honorific) []const u8 {
        return switch (self) {
            .none => "",
            .ja_san => "-san",
            .ja_sama => "-sama",
            .ja_kun => "-kun",
            .ja_chan => "-chan",
            .ja_sensei => "-sensei",
            .ja_senpai => "-senpai",
            .ja_dono => "-dono",
            .ja_shi => "-shi",
            .ko_nim => "-nim",
            .ko_ssi => "-ssi",
            .ko_gun => "-gun",
            .ko_yang => "-yang",
            .ko_seonsaengnim => "-seonsaengnim",
            .ko_sunbae => "-sunbae",
            .ko_hyung => "-hyung",
            .ko_oppa => "-oppa",
            .ko_noona => "-noona",
            .ko_unnie => "-unnie",
            .zh_ge => "-ge",
            .zh_jie => "-jie",
            .zh_shixiong => "-shixiong",
            .zh_shijie => "-shijie",
            .zh_laoshi => "-laoshi",
            .zh_daren => "-daren",
            .zh_qianbei => "-qianbei",
        };
    }

    pub fn fromRaw(raw: u8) ?Honorific {
        return switch (raw) {
            0 => .none,
            1 => .ja_san,
            2 => .ja_sama,
            3 => .ja_kun,
            4 => .ja_chan,
            5 => .ja_sensei,
            6 => .ja_senpai,
            7 => .ja_dono,
            8 => .ko_nim,
            9 => .ko_ssi,
            10 => .ko_gun,
            11 => .ko_yang,
            12 => .ko_seonsaengnim,
            13 => .ko_sunbae,
            14 => .ko_hyung,
            15 => .ko_oppa,
            16 => .ko_noona,
            17 => .ko_unnie,
            18 => .ja_shi,
            19 => .zh_ge,
            20 => .zh_jie,
            21 => .zh_shixiong,
            22 => .zh_shijie,
            23 => .zh_laoshi,
            24 => .zh_daren,
            25 => .zh_qianbei,
            else => null,
        };
    }
};

const HonorificPattern = struct {
    lang: Language,
    raw: []const u8,
    kind: Honorific,
};

// Ordered longest-first per language so multi-char honorifics match before 1-char suffixes.
const honorific_patterns = [_]HonorificPattern{
    .{ .lang = .japanese, .raw = "\xe3\x81\x9b\xe3\x82\x93\xe3\x81\x9b\xe3\x81\x84", .kind = .ja_sensei },
    .{ .lang = .japanese, .raw = "\xe3\x81\x9b\xe3\x82\x93\xe3\x81\xb1\xe3\x81\x84", .kind = .ja_senpai },
    .{ .lang = .japanese, .raw = "\xe3\x81\xa1\xe3\x82\x83\xe3\x82\x93", .kind = .ja_chan },
    .{ .lang = .japanese, .raw = "\xe5\x85\x88\xe7\x94\x9f", .kind = .ja_sensei },
    .{ .lang = .japanese, .raw = "\xe5\x85\x88\xe8\xbc\xa9", .kind = .ja_senpai },
    .{ .lang = .japanese, .raw = "\xe3\x81\x95\xe3\x82\x93", .kind = .ja_san },
    .{ .lang = .japanese, .raw = "\xe3\x81\x95\xe3\x81\xbe", .kind = .ja_sama },
    .{ .lang = .japanese, .raw = "\xe3\x81\x8f\xe3\x82\x93", .kind = .ja_kun },
    .{ .lang = .japanese, .raw = "\xe3\x81\xa9\xe3\x81\xae", .kind = .ja_dono },
    .{ .lang = .japanese, .raw = "\xe6\xa7\x98", .kind = .ja_sama },
    .{ .lang = .japanese, .raw = "\xe5\x90\x9b", .kind = .ja_kun },
    .{ .lang = .japanese, .raw = "\xe6\xae\xbf", .kind = .ja_dono },
    .{ .lang = .japanese, .raw = "\xe6\xb0\x8f", .kind = .ja_shi },
    .{ .lang = .chinese, .raw = "\xe5\xb8\x88\xe5\x85\x84", .kind = .zh_shixiong },
    .{ .lang = .chinese, .raw = "\xe5\xb8\xab\xe5\x85\x84", .kind = .zh_shixiong },
    .{ .lang = .chinese, .raw = "\xe5\xb8\x88\xe5\xa7\x90", .kind = .zh_shijie },
    .{ .lang = .chinese, .raw = "\xe5\xb8\xab\xe5\xa7\x90", .kind = .zh_shijie },
    .{ .lang = .chinese, .raw = "\xe8\x80\x81\xe5\xb8\x88", .kind = .zh_laoshi },
    .{ .lang = .chinese, .raw = "\xe8\x80\x81\xe5\xb8\xab", .kind = .zh_laoshi },
    .{ .lang = .chinese, .raw = "\xe5\xa4\xa7\xe4\xba\xba", .kind = .zh_daren },
    .{ .lang = .chinese, .raw = "\xe5\x89\x8d\xe8\xbe\x88", .kind = .zh_qianbei },
    .{ .lang = .chinese, .raw = "\xe5\x89\x8d\xe8\xbc\xa9", .kind = .zh_qianbei },
    .{ .lang = .chinese, .raw = "\xe5\x93\xa5", .kind = .zh_ge },
    .{ .lang = .chinese, .raw = "\xe5\xa7\x90", .kind = .zh_jie },
    .{ .lang = .korean, .raw = "\xec\x84\xa0\xec\x83\x9d\xeb\x8b\x98", .kind = .ko_seonsaengnim },
    .{ .lang = .korean, .raw = "\xec\x84\xa0\xeb\xb0\xb0", .kind = .ko_sunbae },
    .{ .lang = .korean, .raw = "\xec\x98\xa4\xeb\xb9\xa0", .kind = .ko_oppa },
    .{ .lang = .korean, .raw = "\xeb\x88\x84\xeb\x82\x98", .kind = .ko_noona },
    .{ .lang = .korean, .raw = "\xec\x96\xb8\xeb\x8b\x88", .kind = .ko_unnie },
    .{ .lang = .korean, .raw = "\xeb\x8b\x98", .kind = .ko_nim },
    .{ .lang = .korean, .raw = "\xec\x94\xa8", .kind = .ko_ssi },
    .{ .lang = .korean, .raw = "\xea\xb5\xb0", .kind = .ko_gun },
    .{ .lang = .korean, .raw = "\xec\x96\x91", .kind = .ko_yang },
    .{ .lang = .korean, .raw = "\xed\x98\x95", .kind = .ko_hyung },
};

/// In-memory record indexing one source -> English term inside `GlossaryTable.pool`.
pub const EntryRecord = struct {
    src_off: u16,
    src_len: u16,
    eng_off: u16,
    eng_len: u16,
};

/// Borrowed UTF-8 source/target pair parsed from a plain TSV glossary line.
pub const EntryPair = struct {
    source: []const u8,
    english: []const u8,
};

/// Prefix match result for masking glossary stems and optional honorifics.
pub const PrefixMatch = struct {
    entry_idx: u16,
    consumed: usize,
    honorific: Honorific,
};

/// Substituted placeholder mapping recorded during masking and consumed during restore.
pub const SubstitutionItem = struct {
    entry_index: u16,
    honorific: Honorific,
};

/// Result of masking glossary terms into caller-owned UTF-8 storage.
pub const MaskResult = struct {
    masked_len: usize,
    plan: SubstitutionPlan,
};

/// Fixed-capacity caller-owned substitution plan (`max_plan_items` entries).
pub const SubstitutionPlan = struct {
    count: usize = 0,
    items: [max_plan_items]SubstitutionItem = undefined,

    /// Encode plan entries into flat little-endian bytes (`4 * count` bytes).
    pub fn serialize(self: *const SubstitutionPlan, out: []u8) Error!usize {
        if (self.count > max_plan_items) return Error.InvalidArg;
        const need = self.count * 4;
        if (out.len < need) return Error.InvalidSize;
        var i: usize = 0;
        while (i < self.count) : (i += 1) {
            const slot = out[i * 4 ..][0..4];
            writeU16Le(slot[0..2], self.items[i].entry_index);
            slot[2] = @backingInt(self.items[i].honorific);
            slot[3] = 0;
        }
        return need;
    }

    /// Decode flat serialized plan bytes back into a `SubstitutionPlan`.
    pub fn deserialize(bytes: []const u8) Error!SubstitutionPlan {
        if ((bytes.len % 4) != 0) return Error.InvalidSize;
        const count = bytes.len / 4;
        if (count > max_plan_items) return Error.InvalidSize;
        var plan = SubstitutionPlan{ .count = count };
        var i: usize = 0;
        while (i < count) : (i += 1) {
            const slot = bytes[i * 4 ..][0..4];
            if (slot[3] != 0) return Error.InvalidArg;
            const hon = Honorific.fromRaw(slot[2]) orelse return Error.InvalidArg;
            plan.items[i] = .{
                .entry_index = readU16Le(slot[0..2]),
                .honorific = hon,
            };
        }
        return plan;
    }
};

/// Discovered chapter candidate name awaiting optional isolated translation.
pub const Candidate = struct {
    stem_slice: []const u8,
    occurrences: u16,
    saw_honorific: bool,
};

/// Validated zero-allocation view over a plain UTF-8 TSV glossary buffer
/// (`source\ttarget\n`, optional `#` comments including `# lang:` and `# rev:`).
pub const GlossaryView = struct {
    bytes: []const u8,
    source_lang: Language,
    revision: u32,
    entry_count: u16,
    pool_bytes: usize,

    /// Validate UTF-8, optional `#` metadata/comment lines, and every `source\ttarget` row.
    pub fn open(bytes: []const u8) Error!GlossaryView {
        if (!std.unicode.utf8ValidateSlice(bytes)) return Error.InvalidArg;

        var source_lang: Language = .unknown;
        var revision: u32 = 1;
        var entry_count: u16 = 0;
        var pool_bytes: usize = 0;

        // 512-byte (4096-bit) double-hashed bloom filter avoids O(N^2) re-parsing on distinct keys
        // while keeping stack usage tiny on Cortex-M85; exact verification runs only on bloom hits.
        var bloom: [512]u8 = @splat(0);
        var lines = std.mem.splitScalar(u8, bytes, '\n');
        var line_idx: usize = 0;
        while (lines.next()) |raw_line| : (line_idx += 1) {
            const line = stripTrailingCr(raw_line);
            if (line.len == 0) continue;
            if (line[0] == '#') {
                try parseHeaderComment(line, &source_lang, &revision);
                continue;
            }
            if (entry_count >= max_view_entries) return Error.InvalidSize;
            const pair = try parseTsvEntryLine(line);
            const h1 = fnv1aHash(pair.source, 0x811c9dc5);
            const h2 = fnv1aHash(pair.source, 0x050c5d1f);
            const b1: usize = h1 & 4095;
            const b2: usize = h2 & 4095;
            const hit1 = (bloom[b1 >> 3] & (@as(u8, 1) << @intCast(b1 & 7))) != 0;
            const hit2 = (bloom[b2 >> 3] & (@as(u8, 1) << @intCast(b2 & 7))) != 0;
            if (hit1 and hit2) {
                var prev_lines = std.mem.splitScalar(u8, bytes, '\n');
                var prev_idx: usize = 0;
                while (prev_idx < line_idx) : (prev_idx += 1) {
                    const prev_raw = prev_lines.next() orelse break;
                    const prev_line = stripTrailingCr(prev_raw);
                    if (prev_line.len == 0 or prev_line[0] == '#') continue;
                    const tab = std.mem.indexOfScalar(u8, prev_line, '\t') orelse continue;
                    if (std.mem.eql(u8, prev_line[0..tab], pair.source)) return Error.InvalidArg;
                }
            }
            bloom[b1 >> 3] |= @as(u8, 1) << @intCast(b1 & 7);
            bloom[b2 >> 3] |= @as(u8, 1) << @intCast(b2 & 7);
            entry_count += 1;
            pool_bytes = std.math.add(usize, pool_bytes, pair.source.len + pair.english.len) catch
                return Error.InvalidSize;
        }

        return .{
            .bytes = bytes,
            .source_lang = source_lang,
            .revision = revision,
            .entry_count = entry_count,
            .pool_bytes = pool_bytes,
        };
    }

    /// Borrow source and English slices for entry `idx`.
    pub fn entryAt(self: GlossaryView, idx: u16) Error!EntryPair {
        if (idx >= self.entry_count) return Error.OutOfRange;
        var seen: u16 = 0;
        var lines = std.mem.splitScalar(u8, self.bytes, '\n');
        while (lines.next()) |raw_line| {
            const line = stripTrailingCr(raw_line);
            if (line.len == 0 or line[0] == '#') continue;
            if (seen == idx) return parseTsvEntryLine(line);
            seen += 1;
        }
        return Error.OutOfRange;
    }

    pub fn sourceAt(self: GlossaryView, idx: u16) Error![]const u8 {
        return (try self.entryAt(idx)).source;
    }

    pub fn englishAt(self: GlossaryView, idx: u16) Error![]const u8 {
        return (try self.entryAt(idx)).english;
    }

    /// Borrow stored English string for exact `source_utf8`, or `null` when absent.
    pub fn lookup(self: GlossaryView, source_utf8: []const u8) Error!?[]const u8 {
        if (!std.unicode.utf8ValidateSlice(source_utf8)) return Error.InvalidArg;
        var lines = std.mem.splitScalar(u8, self.bytes, '\n');
        while (lines.next()) |raw_line| {
            const line = stripTrailingCr(raw_line);
            if (line.len == 0 or line[0] == '#') continue;
            const pair = try parseTsvEntryLine(line);
            if (std.mem.eql(u8, pair.source, source_utf8)) return pair.english;
        }
        return null;
    }

    /// Find longest matching glossary stem at the start of `remaining`, plus optional trailing honorific.
    pub fn matchPrefix(self: GlossaryView, remaining: []const u8) Error!?PrefixMatch {
        var best_idx: u16 = 0;
        var best_src_len: usize = 0;
        var found = false;
        var idx: u16 = 0;
        var lines = std.mem.splitScalar(u8, self.bytes, '\n');
        while (lines.next()) |raw_line| {
            const line = stripTrailingCr(raw_line);
            if (line.len == 0 or line[0] == '#') continue;
            const pair = try parseTsvEntryLine(line);
            if (pair.source.len > best_src_len and
                pair.source.len <= remaining.len and
                std.mem.eql(u8, remaining[0..pair.source.len], pair.source))
            {
                best_idx = idx;
                best_src_len = pair.source.len;
                found = true;
            }
            idx += 1;
        }
        if (!found) return null;

        const tail = remaining[best_src_len..];
        const hon = matchLeadingHonorific(self.source_lang, tail);
        return .{
            .entry_idx = best_idx,
            .consumed = best_src_len + hon.bytes,
            .honorific = hon.kind,
        };
    }

    /// Replace known glossary terms (with optional honorifics) in `src_utf8` with `__Gdd__` placeholders.
    pub fn maskText(self: GlossaryView, src_utf8: []const u8, out_masked: []u8) Error!MaskResult {
        return maskTextImpl(self, src_utf8, out_masked);
    }

    /// Atomically validate capacities and emit both masked UTF-8 and serialized substitution plan bytes.
    pub fn maskTextWire(
        self: GlossaryView,
        src_utf8: []const u8,
        out_masked: []u8,
        out_plan_bytes: []u8,
    ) Error!struct { masked_len: usize, plan_len: usize } {
        var plan = SubstitutionPlan{};
        const need_len = try measureMaskImpl(self, src_utf8, &plan);
        const need_plan_bytes = plan.count * 4;
        if (need_len > out_masked.len or need_plan_bytes > out_plan_bytes.len) return Error.InvalidSize;
        const masked_len = try writeMaskedImpl(self, src_utf8, out_masked);
        const plan_len = try plan.serialize(out_plan_bytes);
        return .{ .masked_len = masked_len, .plan_len = plan_len };
    }

    /// Restore `__Gdd__` placeholder tokens back to canonical English terms plus consistent honorific suffix.
    pub fn restoreText(
        self: GlossaryView,
        plan: *const SubstitutionPlan,
        eng_utf8: []const u8,
        out_restored: []u8,
    ) Error!usize {
        return restoreTextImpl(self, plan, eng_utf8, out_restored);
    }
};

/// Caller-owned in-memory series glossary table with plain UTF-8 TSV persistence
/// and zero stack-buffer churn on upsert, load, save, mask, and restore.
pub const GlossaryTable = struct {
    source_lang: Language = .unknown,
    revision: u32 = 1,
    entry_count: u16 = 0,
    pool_used: u16 = 0,
    entries: [max_entries]EntryRecord = undefined,
    pool: [max_pool_bytes]u8 = undefined,

    pub fn init(source_lang: Language, revision: u32) GlossaryTable {
        return .{ .source_lang = source_lang, .revision = revision };
    }

    /// Reset table state in place without constructing a stack temporary.
    pub fn reset(self: *GlossaryTable, source_lang: Language, revision: u32) void {
        self.source_lang = source_lang;
        self.revision = revision;
        self.entry_count = 0;
        self.pool_used = 0;
    }

    pub fn sourceAt(self: *const GlossaryTable, idx: u16) Error![]const u8 {
        if (idx >= self.entry_count) return Error.OutOfRange;
        const r = self.entries[idx];
        return self.pool[r.src_off..][0..r.src_len];
    }

    pub fn englishAt(self: *const GlossaryTable, idx: u16) Error![]const u8 {
        if (idx >= self.entry_count) return Error.OutOfRange;
        const r = self.entries[idx];
        return self.pool[r.eng_off..][0..r.eng_len];
    }

    pub fn lookup(self: *const GlossaryTable, source_utf8: []const u8) ?[]const u8 {
        var i: u16 = 0;
        while (i < self.entry_count) : (i += 1) {
            const r = self.entries[i];
            const s = self.pool[r.src_off..][0..r.src_len];
            if (std.mem.eql(u8, s, source_utf8)) {
                return self.pool[r.eng_off..][0..r.eng_len];
            }
        }
        return null;
    }

    /// Find longest matching glossary stem at the start of `remaining`, plus optional trailing honorific.
    pub fn matchPrefix(self: *const GlossaryTable, remaining: []const u8) Error!?PrefixMatch {
        var best_idx: u16 = 0;
        var best_src_len: usize = 0;
        var found = false;
        var i: u16 = 0;
        while (i < self.entry_count) : (i += 1) {
            const r = self.entries[i];
            const src = self.pool[r.src_off..][0..r.src_len];
            if (src.len > best_src_len and src.len <= remaining.len and std.mem.eql(u8, remaining[0..src.len], src)) {
                best_idx = i;
                best_src_len = src.len;
                found = true;
            }
        }
        if (!found) return null;

        const tail = remaining[best_src_len..];
        const hon = matchLeadingHonorific(self.source_lang, tail);
        return .{
            .entry_idx = best_idx,
            .consumed = best_src_len + hon.bytes,
            .honorific = hon.kind,
        };
    }

    /// Add a new term or replace an existing term's English mapping directly in place.
    pub fn upsert(self: *GlossaryTable, source_utf8: []const u8, english_utf8: []const u8) Error!void {
        try validateTsvField(source_utf8);
        if (source_utf8[0] == '#') return Error.InvalidArg;
        try validateTsvField(english_utf8);
        if (source_utf8.len > max_pool_bytes or english_utf8.len > max_pool_bytes) {
            return Error.InvalidSize;
        }
        if (slicesOverlap(source_utf8, &self.pool) or slicesOverlap(english_utf8, &self.pool)) {
            return self.upsertAliased(source_utf8, english_utf8);
        }
        return self.upsertUnaliased(source_utf8, english_utf8);
    }

    noinline fn upsertAliased(self: *GlossaryTable, source_utf8: []const u8, english_utf8: []const u8) Error!void {
        const pair_len = std.math.add(usize, source_utf8.len, english_utf8.len) catch return Error.InvalidSize;
        // Fast zero-stack path when free pool tail can stage the copy safely before compaction.
        if (@as(usize, self.pool_used) + pair_len <= max_pool_bytes) {
            const tmp_src_off: usize = self.pool_used;
            const tmp_eng_off: usize = tmp_src_off + source_utf8.len;
            @memcpy(self.pool[tmp_src_off..][0..source_utf8.len], source_utf8);
            @memcpy(self.pool[tmp_eng_off..][0..english_utf8.len], english_utf8);
            // Temporarily hold copies in unused pool tail while upsertUnaliased reads them before writing.
            if (pair_len <= 512) {
                var small: [512]u8 = undefined;
                @memcpy(small[0..source_utf8.len], self.pool[tmp_src_off..][0..source_utf8.len]);
                @memcpy(small[source_utf8.len..pair_len], self.pool[tmp_eng_off..][0..english_utf8.len]);
                return self.upsertUnaliased(small[0..source_utf8.len], small[source_utf8.len..pair_len]);
            }
            return Error.InvalidSize;
        }
        if (pair_len > 512) return Error.InvalidSize;
        var small: [512]u8 = undefined;
        @memcpy(small[0..source_utf8.len], source_utf8);
        @memcpy(small[source_utf8.len..pair_len], english_utf8);
        return self.upsertUnaliased(small[0..source_utf8.len], small[source_utf8.len..pair_len]);
    }

    fn upsertUnaliased(self: *GlossaryTable, source_utf8: []const u8, english_utf8: []const u8) Error!void {
        var match_idx: ?u16 = null;
        var i: u16 = 0;
        while (i < self.entry_count) : (i += 1) {
            const r = self.entries[i];
            if (std.mem.eql(u8, self.pool[r.src_off..][0..r.src_len], source_utf8)) {
                match_idx = i;
                break;
            }
        }

        const new_pair_bytes = source_utf8.len + english_utf8.len;
        if (match_idx) |mi| {
            const old = self.entries[mi];
            const old_start: usize = old.src_off;
            const old_bytes: usize = @as(usize, old.src_len) + @as(usize, old.eng_len);
            const compacted_used = @as(usize, self.pool_used) - old_bytes;
            if (compacted_used + new_pair_bytes > max_pool_bytes) return Error.InvalidSize;

            // Compact old contiguous [src | eng] span out of `self.pool` in place.
            const tail_start = old_start + old_bytes;
            const tail_len = @as(usize, self.pool_used) - tail_start;
            if (tail_len > 0) {
                std.mem.copyForwards(
                    u8,
                    self.pool[old_start..][0..tail_len],
                    self.pool[tail_start..][0..tail_len],
                );
            }
            var j: u16 = 0;
            while (j < self.entry_count) : (j += 1) {
                if (j == mi) continue;
                if (self.entries[j].src_off > old_start) {
                    self.entries[j].src_off -= @intCast(old_bytes);
                    self.entries[j].eng_off -= @intCast(old_bytes);
                }
            }

            const src_off: u16 = @intCast(compacted_used);
            @memcpy(self.pool[src_off..][0..source_utf8.len], source_utf8);
            const eng_off: u16 = @intCast(compacted_used + source_utf8.len);
            @memcpy(self.pool[eng_off..][0..english_utf8.len], english_utf8);
            self.entries[mi] = .{
                .src_off = src_off,
                .src_len = @intCast(source_utf8.len),
                .eng_off = eng_off,
                .eng_len = @intCast(english_utf8.len),
            };
            self.pool_used = @intCast(compacted_used + new_pair_bytes);
            self.revision = bumpRevision(self.revision);
            return;
        }

        if (self.entry_count >= max_entries) return Error.InvalidSize;
        if (@as(usize, self.pool_used) + new_pair_bytes > max_pool_bytes) return Error.InvalidSize;

        const src_off: u16 = self.pool_used;
        @memcpy(self.pool[src_off..][0..source_utf8.len], source_utf8);
        const eng_off: u16 = src_off + @as(u16, @intCast(source_utf8.len));
        @memcpy(self.pool[eng_off..][0..english_utf8.len], english_utf8);
        self.entries[self.entry_count] = .{
            .src_off = src_off,
            .src_len = @intCast(source_utf8.len),
            .eng_off = eng_off,
            .eng_len = @intCast(english_utf8.len),
        };
        self.entry_count += 1;
        self.pool_used = eng_off + @as(u16, @intCast(english_utf8.len));
        self.revision = bumpRevision(self.revision);
    }

    /// Persist this series glossary as plain UTF-8 TSV (`source\ttarget\n`) with optional `#` metadata comments.
    pub fn save(self: *const GlossaryTable, out_buf: []u8) Error!usize {
        var hdr_buf: [48]u8 = undefined;
        const hdr_len = formatTsvHeader(self.source_lang, self.revision, &hdr_buf);

        var total: usize = hdr_len;
        var i: u16 = 0;
        while (i < self.entry_count) : (i += 1) {
            const r = self.entries[i];
            total += @as(usize, r.src_len) + 1 + @as(usize, r.eng_len) + 1;
        }
        if (out_buf.len < total) return Error.InvalidSize;

        var cursor: usize = 0;
        if (hdr_len > 0) {
            @memcpy(out_buf[0..hdr_len], hdr_buf[0..hdr_len]);
            cursor = hdr_len;
        }
        i = 0;
        while (i < self.entry_count) : (i += 1) {
            const r = self.entries[i];
            const src = self.pool[r.src_off..][0..r.src_len];
            const eng = self.pool[r.eng_off..][0..r.eng_len];
            @memcpy(out_buf[cursor..][0..src.len], src);
            cursor += src.len;
            out_buf[cursor] = '\t';
            cursor += 1;
            @memcpy(out_buf[cursor..][0..eng.len], eng);
            cursor += eng.len;
            out_buf[cursor] = '\n';
            cursor += 1;
        }
        return cursor;
    }

    /// Reload a validated plain UTF-8 TSV glossary directly into this table without allocation or stack churn.
    pub fn load(self: *GlossaryTable, bytes: []const u8) Error!void {
        const view = try GlossaryView.open(bytes);
        if (view.entry_count > max_entries or view.pool_bytes > max_pool_bytes) {
            return Error.InvalidSize;
        }

        // All validation passed; populate `self` directly in place.
        self.source_lang = view.source_lang;
        self.revision = view.revision;
        self.entry_count = 0;
        self.pool_used = 0;

        var lines = std.mem.splitScalar(u8, bytes, '\n');
        while (lines.next()) |raw_line| {
            const line = stripTrailingCr(raw_line);
            if (line.len == 0 or line[0] == '#') continue;
            const pair = try parseTsvEntryLine(line);
            const src_off: u16 = self.pool_used;
            @memcpy(self.pool[src_off..][0..pair.source.len], pair.source);
            const eng_off: u16 = src_off + @as(u16, @intCast(pair.source.len));
            @memcpy(self.pool[eng_off..][0..pair.english.len], pair.english);
            self.entries[self.entry_count] = .{
                .src_off = src_off,
                .src_len = @intCast(pair.source.len),
                .eng_off = eng_off,
                .eng_len = @intCast(pair.english.len),
            };
            self.entry_count += 1;
            self.pool_used = eng_off + @as(u16, @intCast(pair.english.len));
        }
    }

    /// Mask known terms in `src_utf8`, returning masked bytes length and substitution plan.
    pub fn maskText(self: *const GlossaryTable, src_utf8: []const u8, out_masked: []u8) Error!MaskResult {
        return maskTextImpl(self, src_utf8, out_masked);
    }

    /// Restore masked placeholder tokens in `eng_utf8` using this table's canonical English strings.
    pub fn restoreText(self: *const GlossaryTable, plan: *const SubstitutionPlan, eng_utf8: []const u8, out_restored: []u8) Error!usize {
        return restoreTextImpl(self, plan, eng_utf8, out_restored);
    }
};

fn maskTextImpl(source: anytype, src_utf8: []const u8, out_masked: []u8) Error!MaskResult {
    var plan = SubstitutionPlan{};
    const need_len = try measureMaskImpl(source, src_utf8, &plan);
    if (need_len > out_masked.len) return Error.InvalidSize;
    const written = try writeMaskedImpl(source, src_utf8, out_masked);
    return .{ .masked_len = written, .plan = plan };
}

fn measureMaskImpl(source: anytype, src_utf8: []const u8, plan: *SubstitutionPlan) Error!usize {
    if (!std.unicode.utf8ValidateSlice(src_utf8)) return Error.InvalidArg;
    plan.* = SubstitutionPlan{};
    var need_len: usize = 0;
    var cursor: usize = 0;

    while (cursor < src_utf8.len) {
        if (try source.matchPrefix(src_utf8[cursor..])) |hit| {
            if (plan.count >= max_plan_items) return Error.InvalidSize;
            need_len += placeholder_len;
            plan.items[plan.count] = .{
                .entry_index = hit.entry_idx,
                .honorific = hit.honorific,
            };
            plan.count += 1;
            cursor += hit.consumed;
            continue;
        }
        const cp_len = std.unicode.utf8ByteSequenceLength(src_utf8[cursor]) catch return Error.InvalidArg;
        if (cursor + cp_len > src_utf8.len) return Error.InvalidArg;
        need_len += cp_len;
        cursor += cp_len;
    }
    return need_len;
}

fn writeMaskedImpl(source: anytype, src_utf8: []const u8, out_masked: []u8) Error!usize {
    var out_len: usize = 0;
    var slot: u8 = 0;
    var cursor: usize = 0;
    while (cursor < src_utf8.len) {
        if (try source.matchPrefix(src_utf8[cursor..])) |hit| {
            writePlaceholderToken(out_masked[out_len..][0..placeholder_len], slot);
            out_len += placeholder_len;
            slot += 1;
            cursor += hit.consumed;
            continue;
        }
        const cp_len = std.unicode.utf8ByteSequenceLength(src_utf8[cursor]) catch return Error.InvalidArg;
        @memcpy(out_masked[out_len..][0..cp_len], src_utf8[cursor..][0..cp_len]);
        out_len += cp_len;
        cursor += cp_len;
    }
    return out_len;
}

fn restoreTextImpl(
    source: anytype,
    plan: *const SubstitutionPlan,
    eng_utf8: []const u8,
    out_restored: []u8,
) Error!usize {
    if (!std.unicode.utf8ValidateSlice(eng_utf8)) return Error.InvalidArg;
    if (plan.count > max_plan_items) return Error.InvalidArg;

    // Pass 1 validates every placeholder token and checks output capacity before any write.
    // Out-of-range placeholder tokens (e.g. NMT hallucinated `__G09__`) are preserved literally.
    var need_len: usize = 0;
    var cursor: usize = 0;
    while (cursor < eng_utf8.len) {
        if (parsePlaceholderToken(eng_utf8[cursor..])) |slot_idx| {
            if (slot_idx < plan.count) {
                const item = plan.items[slot_idx];
                const base = try source.englishAt(item.entry_index);
                const suffix = honorificToAppend(base, item.honorific);
                need_len = std.math.add(usize, need_len, base.len + suffix.len) catch return Error.InvalidSize;
                cursor += placeholder_len;
                continue;
            }
        }
        need_len = std.math.add(usize, need_len, 1) catch return Error.InvalidSize;
        cursor += 1;
    }
    if (need_len > out_restored.len) return Error.InvalidSize;

    var out_len: usize = 0;
    cursor = 0;
    while (cursor < eng_utf8.len) {
        if (parsePlaceholderToken(eng_utf8[cursor..])) |slot_idx| {
            if (slot_idx < plan.count) {
                const item = plan.items[slot_idx];
                const base = try source.englishAt(item.entry_index);
                const suffix = honorificToAppend(base, item.honorific);
                @memcpy(out_restored[out_len..][0..base.len], base);
                out_len += base.len;
                if (suffix.len > 0) {
                    @memcpy(out_restored[out_len..][0..suffix.len], suffix);
                    out_len += suffix.len;
                }
                cursor += placeholder_len;
                continue;
            }
        }
        out_restored[out_len] = eng_utf8[cursor];
        out_len += 1;
        cursor += 1;
    }
    return out_len;
}

fn stripTrailingCr(line: []const u8) []const u8 {
    if (line.len > 0 and line[line.len - 1] == '\r') {
        return line[0 .. line.len - 1];
    }
    return line;
}

fn slicesOverlap(a: []const u8, b: []const u8) bool {
    if (a.len == 0 or b.len == 0) return false;
    const a_start = @intFromPtr(a.ptr);
    const a_end = a_start + a.len;
    const b_start = @intFromPtr(b.ptr);
    const b_end = b_start + b.len;
    return a_start < b_end and b_start < a_end;
}

fn bumpRevision(rev: u32) u32 {
    const next = rev +% 1;
    return if (next == 0) 1 else next;
}

fn validateTsvField(field: []const u8) Error!void {
    if (field.len == 0) return Error.InvalidArg;
    if (!std.unicode.utf8ValidateSlice(field)) return Error.InvalidArg;
    for (field) |b| {
        if (b == '\t' or b == '\n' or b == '\r' or b == 0) return Error.InvalidArg;
    }
}

fn fnv1aHash(bytes: []const u8, seed: u32) u32 {
    var h: u32 = seed;
    for (bytes) |b| {
        h ^= b;
        h *%= 0x01000193;
    }
    return h;
}

fn parseTsvEntryLine(line: []const u8) Error!EntryPair {
    const tab_pos = std.mem.indexOfScalar(u8, line, '\t') orelse return Error.InvalidArg;
    const src = line[0..tab_pos];
    const eng = line[tab_pos + 1 ..];
    if (src.len == 0 or eng.len == 0) return Error.InvalidArg;
    if (std.mem.indexOfScalar(u8, eng, '\t') != null) return Error.InvalidArg;
    if (std.mem.indexOfScalar(u8, line, '\r') != null) return Error.InvalidArg;
    if (std.mem.indexOfScalar(u8, line, 0) != null) return Error.InvalidArg;
    return .{ .source = src, .english = eng };
}

fn parseHeaderComment(line: []const u8, source_lang: *Language, revision: *u32) Error!void {
    const body = std.mem.trim(u8, line[1..], " \t");
    if (std.mem.startsWith(u8, body, "lang:")) {
        const val = std.mem.trim(u8, body["lang:".len..], " \t");
        if (std.mem.eql(u8, val, "ko") or std.mem.eql(u8, val, "korean")) {
            source_lang.* = .korean;
        } else if (std.mem.eql(u8, val, "ja") or std.mem.eql(u8, val, "japanese")) {
            source_lang.* = .japanese;
        } else if (std.mem.eql(u8, val, "zh") or std.mem.eql(u8, val, "zh-hans") or std.mem.eql(u8, val, "chinese")) {
            source_lang.* = .chinese;
        } else if (std.mem.eql(u8, val, "zh-hant") or std.mem.eql(u8, val, "zh_hant")) {
            source_lang.* = .chinese_trad;
        } else if (std.mem.eql(u8, val, "en") or std.mem.eql(u8, val, "english")) {
            source_lang.* = .english;
        } else if (std.mem.eql(u8, val, "es") or std.mem.eql(u8, val, "spanish")) {
            source_lang.* = .spanish;
        } else if (std.mem.eql(u8, val, "fr") or std.mem.eql(u8, val, "french")) {
            source_lang.* = .french;
        } else if (std.mem.eql(u8, val, "de") or std.mem.eql(u8, val, "german")) {
            source_lang.* = .german;
        } else if (std.mem.eql(u8, val, "unknown")) {
            source_lang.* = .unknown;
        } else {
            return Error.InvalidArg;
        }
    } else if (std.mem.startsWith(u8, body, "rev:")) {
        const val = std.mem.trim(u8, body["rev:".len..], " \t");
        revision.* = std.fmt.parseInt(u32, val, 10) catch return Error.InvalidArg;
    }
}

fn langCode(source_lang: Language) []const u8 {
    return switch (source_lang) {
        .unknown => "unknown",
        .korean => "ko",
        .japanese => "ja",
        .chinese => "zh",
        .chinese_trad => "zh-hant",
        .english => "en",
        .spanish => "es",
        .french => "fr",
        .german => "de",
    };
}

fn formatTsvHeader(source_lang: Language, revision: u32, buf: *[48]u8) usize {
    var cursor: usize = 0;
    if (source_lang != .unknown) {
        const line = std.fmt.bufPrint(buf[cursor..], "# lang: {s}\n", .{langCode(source_lang)}) catch unreachable;
        cursor += line.len;
    }
    if (revision != 1) {
        const line = std.fmt.bufPrint(buf[cursor..], "# rev: {d}\n", .{revision}) catch unreachable;
        cursor += line.len;
    }
    return cursor;
}

/// Scan chapter OCR bubbles for recurring katakana/Hangul runs or honorific-suffixed stems
/// absent from `existing`, returning the deduplicated candidate list in encounter order.
pub fn extractCandidates(
    source_lang: Language,
    existing: *const GlossaryTable,
    bubble_texts: []const []const u8,
    out_candidates: []Candidate,
) Error!usize {
    // Track unique stems directly in caller-supplied `out_candidates` (zero stack array!).
    // If `out_candidates` fills with non-promoted 1-occurrence stems while more tokens arrive,
    // fall back cleanly to checking overflow only when promoted candidates exceed `out_candidates.len`.
    var unique_count: usize = 0;
    var overflow_promoted = false;

    for (bubble_texts) |text| {
        if (!std.unicode.utf8ValidateSlice(text)) return Error.InvalidArg;
        var cursor: usize = 0;
        while (cursor < text.len) {
            const token_opt = scanNextCandidateToken(source_lang, text[cursor..]);
            const token = token_opt orelse {
                const step = std.unicode.utf8ByteSequenceLength(text[cursor]) catch return Error.InvalidArg;
                cursor += step;
                continue;
            };
            cursor += token.consumed;
            if (existing.lookup(token.stem) != null) continue;

            var found = false;
            var idx: usize = 0;
            while (idx < unique_count) : (idx += 1) {
                if (std.mem.eql(u8, out_candidates[idx].stem_slice, token.stem)) {
                    out_candidates[idx].occurrences +|= 1;
                    if (token.has_honorific) out_candidates[idx].saw_honorific = true;
                    found = true;
                    break;
                }
            }
            if (!found) {
                if (unique_count < out_candidates.len and unique_count < max_candidates) {
                    out_candidates[unique_count] = .{
                        .stem_slice = token.stem,
                        .occurrences = 1,
                        .saw_honorific = token.has_honorific,
                    };
                    unique_count += 1;
                } else if (token.has_honorific) {
                    overflow_promoted = true;
                }
            }
        }
    }

    var written: usize = 0;
    var i: usize = 0;
    while (i < unique_count) : (i += 1) {
        const c = out_candidates[i];
        if (!c.saw_honorific and c.occurrences < 2) continue;
        out_candidates[written] = c;
        written += 1;
    }
    if (overflow_promoted and written >= out_candidates.len) return Error.InvalidSize;
    return written;
}

const ScannedToken = struct {
    stem: []const u8,
    consumed: usize,
    has_honorific: bool,
};

fn scanNextCandidateToken(source_lang: Language, text: []const u8) ?ScannedToken {
    if (text.len == 0) return null;
    const first_len = std.unicode.utf8ByteSequenceLength(text[0]) catch return null;
    if (first_len > text.len) return null;
    const first_cp = std.unicode.utf8Decode(text[0..first_len]) catch return null;

    if (isKatakanaNameChar(first_cp)) {
        return scanKatakanaCandidate(source_lang, text);
    }
    if (lang_mod.isHangul(first_cp) or lang_mod.isHan(first_cp)) {
        return scanHangulOrHanCandidate(source_lang, text);
    }
    return null;
}

fn scanKatakanaCandidate(source_lang: Language, text: []const u8) ?ScannedToken {
    var end: usize = 0;
    var cp_count: usize = 0;
    while (end < text.len) {
        const len = std.unicode.utf8ByteSequenceLength(text[end]) catch break;
        if (end + len > text.len) break;
        const cp = std.unicode.utf8Decode(text[end..][0..len]) catch break;
        if (!isKatakanaNameChar(cp)) break;
        end += len;
        cp_count += 1;
    }
    if (cp_count < 2) return null;
    const hon = matchLeadingHonorific(source_lang, text[end..]);
    return .{
        .stem = text[0..end],
        .consumed = end + hon.bytes,
        .has_honorific = hon.kind != .none,
    };
}

fn scanHangulOrHanCandidate(source_lang: Language, text: []const u8) ?ScannedToken {
    var end: usize = 0;
    var cp_count: usize = 0;
    while (end < text.len) {
        const len = std.unicode.utf8ByteSequenceLength(text[end]) catch break;
        if (end + len > text.len) break;
        const cp = std.unicode.utf8Decode(text[end..][0..len]) catch break;
        if (!lang_mod.isHangul(cp) and !lang_mod.isHan(cp)) break;
        end += len;
        cp_count += 1;
    }
    if (cp_count < 2) return null;

    // Check whether the Hangul/Han run ends with an honorific suffix (e.g. "Tanaka-nim").
    const run = text[0..end];
    if (matchTrailingHonorific(source_lang, run)) |trail| {
        if (trail.stem.len > 0) {
            return .{
                .stem = trail.stem,
                .consumed = end,
                .has_honorific = true,
            };
        }
    }
    const post_hon = matchLeadingHonorific(source_lang, text[end..]);
    if (post_hon.kind != .none) {
        return .{
            .stem = run,
            .consumed = end + post_hon.bytes,
            .has_honorific = true,
        };
    }
    return .{
        .stem = run,
        .consumed = end,
        .has_honorific = false,
    };
}

fn isKatakanaNameChar(cp: u21) bool {
    return (cp >= 0x30A1 and cp <= 0x30FA) or
        (cp == 0x30FC) or
        (cp >= 0x30FD and cp <= 0x30FF) or
        (cp >= 0x31F0 and cp <= 0x31FF);
}

fn matchLeadingHonorific(source_lang: Language, slice: []const u8) struct { kind: Honorific, bytes: usize } {
    for (honorific_patterns) |pat| {
        if (source_lang != .unknown and pat.lang != source_lang) continue;
        if (slice.len >= pat.raw.len and std.mem.eql(u8, slice[0..pat.raw.len], pat.raw)) {
            return .{ .kind = pat.kind, .bytes = pat.raw.len };
        }
    }
    return .{ .kind = .none, .bytes = 0 };
}

fn matchTrailingHonorific(source_lang: Language, run: []const u8) ?struct { stem: []const u8, kind: Honorific } {
    for (honorific_patterns) |pat| {
        if (source_lang != .unknown and pat.lang != source_lang) continue;
        if (run.len > pat.raw.len and std.mem.eql(u8, run[run.len - pat.raw.len ..], pat.raw)) {
            return .{ .stem = run[0 .. run.len - pat.raw.len], .kind = pat.kind };
        }
    }
    return null;
}

fn honorificToAppend(english_stem: []const u8, hon: Honorific) []const u8 {
    if (hon == .none) return "";
    const suffix = hon.englishSuffix();
    if (english_stem.len >= suffix.len and std.ascii.eqlIgnoreCase(english_stem[english_stem.len - suffix.len ..], suffix)) {
        return "";
    }
    return suffix;
}

fn writePlaceholderToken(dst: *[placeholder_len]u8, slot: u8) void {
    dst[0] = '_';
    dst[1] = '_';
    dst[2] = 'G';
    dst[3] = '0' + (slot / 10);
    dst[4] = '0' + (slot % 10);
    dst[5] = '_';
    dst[6] = '_';
}

fn parsePlaceholderToken(slice: []const u8) ?usize {
    if (slice.len < placeholder_len) return null;
    if (slice[0] != '_' or slice[1] != '_' or slice[2] != 'G' or slice[5] != '_' or slice[6] != '_') {
        return null;
    }
    const d1 = slice[3];
    const d0 = slice[4];
    if (d1 < '0' or d1 > '9' or d0 < '0' or d0 > '9') return null;
    const value: usize = @as(usize, d1 - '0') * 10 + @as(usize, d0 - '0');
    if (value >= max_plan_items) return null;
    return value;
}

const readU16Le = util.readU16Le;
const writeU16Le = util.writeU16Le;
