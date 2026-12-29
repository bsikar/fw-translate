//! SPDX-License-Identifier: MIT
//! Copyright (c) 2026 Brighton Sikarskie
//!
//! Host unit tests for `fw_translate.glossary`.

const std = @import("std");
const test_sut = @import("fw_translate").glossary;

fn isolateMockTranslate(stem: []const u8) []const u8 {
    // Katakana "tanaka" -> "Tanaka", "ekusukaribaa" -> "Excalibur", Hangul "minjun" -> "Minjun".
    if (std.mem.eql(u8, stem, "\xe3\x82\xbf\xe3\x83\x8a\xe3\x82\xab")) return "Tanaka";
    if (std.mem.eql(u8, stem, "\xe3\x82\xa8\xe3\x82\xaf\xe3\x82\xb9\xe3\x82\xab\xe3\x83\xaa\xe3\x83\x90\xe3\x83\xbc")) return "Excalibur";
    if (std.mem.eql(u8, stem, "\xeb\xaf\xbc\xec\xa4\x80")) return "Minjun";
    return "Unknown";
}

fn mockDriftingNmt(masked_src: []const u8, page_index: usize) []const u8 {
    _ = page_index;
    if (std.mem.eql(u8, masked_src, "__G00__!")) return "Wait, __G00__!";
    if (std.mem.eql(u8, masked_src, "__G00__\xe3\x81\xaf__G01__\xe3\x82\x92")) return "__G00__ holds __G01__";
    if (std.mem.eql(u8, masked_src, "__G00__\xe3\x81\xa0")) return "That is __G00__!";
    return masked_src;
}

test "series glossary persists as plain UTF-8 TSV, supports PC editing, and replaces entries in place" {
    var table = test_sut.GlossaryTable.init(.japanese, 1);
    try table.upsert("\xe3\x82\xbf\xe3\x83\x8a\xe3\x82\xab", "Tanaka");
    try table.upsert("\xe3\x82\xa8\xe3\x82\xaf\xe3\x82\xb9\xe3\x82\xab\xe3\x83\xaa\xe3\x83\x90\xe3\x83\xbc", "Excalibur");

    // In-place replacement compacts pool without stack churn and updates lookup.
    try table.upsert("\xe3\x82\xbf\xe3\x83\x8a\xe3\x82\xab", "Tanaka-san");
    try std.testing.expectEqual(@as(u16, 2), table.entry_count);
    try std.testing.expectEqualStrings("Tanaka-san", table.lookup("\xe3\x82\xbf\xe3\x83\x8a\xe3\x82\xab").?);
    try std.testing.expectEqualStrings("Excalibur", table.lookup("\xe3\x82\xa8\xe3\x82\xaf\xe3\x82\xb9\xe3\x82\xab\xe3\x83\xaa\xe3\x83\x90\xe3\x83\xbc").?);

    // Replace back to "Tanaka" and verify UTF-8 TSV wire output.
    try table.upsert("\xe3\x82\xbf\xe3\x83\x8a\xe3\x82\xab", "Tanaka");
    var tsv: [512]u8 = undefined;
    const saved_len = try table.save(&tsv);
    const expected_tsv =
        "# lang: ja\n# rev: 5\n" ++
        "\xe3\x82\xbf\xe3\x83\x8a\xe3\x82\xab\tTanaka\n" ++
        "\xe3\x82\xa8\xe3\x82\xaf\xe3\x82\xb9\xe3\x82\xab\xe3\x83\xaa\xe3\x83\x90\xe3\x83\xbc\tExcalibur\n";
    try std.testing.expectEqualStrings(expected_tsv, tsv[0..saved_len]);

    var reloaded = test_sut.GlossaryTable.init(.unknown, 0);
    try reloaded.load(tsv[0..saved_len]);
    try std.testing.expectEqual(table.revision, reloaded.revision);
    try std.testing.expectEqual(table.source_lang, reloaded.source_lang);
    try std.testing.expectEqual(@as(u16, 2), reloaded.entry_count);
    try std.testing.expectEqualStrings("Tanaka", reloaded.lookup("\xe3\x82\xbf\xe3\x83\x8a\xe3\x82\xab").?);
    try std.testing.expectEqualStrings("Excalibur", reloaded.lookup("\xe3\x82\xa8\xe3\x82\xaf\xe3\x82\xb9\xe3\x82\xab\xe3\x83\xaa\xe3\x83\x90\xe3\x83\xbc").?);

    // Hand-edited PC TSV with freeform comments, blank lines, and CRLF parses cleanly.
    const hand_edited = "# series notes\r\n\r\n\xe3\x82\xbf\xe3\x83\x8a\xe3\x82\xab\tTanaka\r\n";
    try reloaded.load(hand_edited);
    try std.testing.expectEqual(test_sut.Language.unknown, reloaded.source_lang);
    try std.testing.expectEqual(@as(u32, 1), reloaded.revision);
    try std.testing.expectEqual(@as(u16, 1), reloaded.entry_count);
    try std.testing.expectEqualStrings("Tanaka", reloaded.lookup("\xe3\x82\xbf\xe3\x83\x8a\xe3\x82\xab").?);

    // Malformed TSV lines and invalid UTF-8 fail closed.
    try std.testing.expectError(error.InvalidArg, reloaded.load("missing_tab_line\n"));
    try std.testing.expectError(error.InvalidArg, reloaded.load("a\tb\tc\n"));
    try std.testing.expectError(error.InvalidArg, reloaded.load("\xff\xfe\tbad\n"));
    try std.testing.expectError(error.InvalidArg, table.upsert("bad\tkey", "val"));
    try std.testing.expectError(error.InvalidArg, table.upsert("key", "bad\nval"));
}

test "multi-page Japanese golden chapter extracts candidates, translates once, and renders names consistently" {
    var series_table = test_sut.GlossaryTable.init(.japanese, 1);
    const page0_b0 = "\xe3\x82\xbf\xe3\x83\x8a\xe3\x82\xab\xe3\x81\x95\xe3\x82\x93!";
    const page0_b1 = "\xe3\x82\xbf\xe3\x83\x8a\xe3\x82\xab\xe3\x81\xaf\xe3\x82\xa8\xe3\x82\xaf\xe3\x82\xb9\xe3\x82\xab\xe3\x83\xaa\xe3\x83\x90\xe3\x83\xbc\xe3\x82\x92";
    const page1_b0 = "\xe3\x82\xa8\xe3\x82\xaf\xe3\x82\xb9\xe3\x82\xab\xe3\x83\xaa\xe3\x83\x90\xe3\x83\xbc\xe3\x81\x95\xe3\x81\xbe";
    const page2_b0 = "\xe3\x82\xbf\xe3\x83\x8a\xe3\x82\xab\xe3\x81\x8f\xe3\x82\x93\xe3\x81\xa0";
    const chapter_bubbles = [_][]const u8{ page0_b0, page0_b1, page1_b0, page2_b0 };

    var candidates: [16]test_sut.Candidate = undefined;
    const found = try test_sut.extractCandidates(.japanese, &series_table, &chapter_bubbles, &candidates);
    try std.testing.expectEqual(@as(usize, 2), found);
    try std.testing.expectEqualStrings("\xe3\x82\xbf\xe3\x83\x8a\xe3\x82\xab", candidates[0].stem_slice);
    try std.testing.expect(candidates[0].saw_honorific);
    try std.testing.expectEqualStrings("\xe3\x82\xa8\xe3\x82\xaf\xe3\x82\xb9\xe3\x82\xab\xe3\x83\xaa\xe3\x83\x90\xe3\x83\xbc", candidates[1].stem_slice);

    for (candidates[0..found]) |cand| {
        try series_table.upsert(cand.stem_slice, isolateMockTranslate(cand.stem_slice));
    }

    const found_again = try test_sut.extractCandidates(.japanese, &series_table, &chapter_bubbles, &candidates);
    try std.testing.expectEqual(@as(usize, 0), found_again);

    const expected_renders = [_][]const u8{
        "Wait, Tanaka-san!",
        "Tanaka holds Excalibur",
        "__G00__sama-check",
        "That is Tanaka-kun!",
    };
    var mask_buf: [128]u8 = undefined;
    var rest_buf: [128]u8 = undefined;
    const m0 = try series_table.maskText(page0_b0, &mask_buf);
    try std.testing.expectEqualStrings("__G00__!", mask_buf[0..m0.masked_len]);
    const r0 = try series_table.restoreText(&m0.plan, mockDriftingNmt(mask_buf[0..m0.masked_len], 0), &rest_buf);
    try std.testing.expectEqualStrings(expected_renders[0], rest_buf[0..r0]);

    const m1 = try series_table.maskText(page0_b1, &mask_buf);
    try std.testing.expectEqualStrings("__G00__\xe3\x81\xaf__G01__\xe3\x82\x92", mask_buf[0..m1.masked_len]);
    const r1 = try series_table.restoreText(&m1.plan, mockDriftingNmt(mask_buf[0..m1.masked_len], 0), &rest_buf);
    try std.testing.expectEqualStrings(expected_renders[1], rest_buf[0..r1]);

    const m3 = try series_table.maskText(page2_b0, &mask_buf);
    try std.testing.expectEqualStrings("__G00__\xe3\x81\xa0", mask_buf[0..m3.masked_len]);
    const r3 = try series_table.restoreText(&m3.plan, mockDriftingNmt(mask_buf[0..m3.masked_len], 2), &rest_buf);
    try std.testing.expectEqualStrings(expected_renders[3], rest_buf[0..r3]);
}

test "Korean honorific policy keeps -nim/-ssi suffixes and avoids double suffixes" {
    var table = test_sut.GlossaryTable.init(.korean, 1);
    const minjun = "\xeb\xaf\xbc\xec\xa4\x80";
    try table.upsert(minjun, isolateMockTranslate(minjun));

    const bub0 = "\xeb\xaf\xbc\xec\xa4\x80\xeb\x8b\x98";
    const bub1 = "\xeb\xaf\xbc\xec\xa4\x80\xec\x94\xa8";
    var cands: [8]test_sut.Candidate = undefined;
    var empty_tbl = test_sut.GlossaryTable.init(.korean, 1);
    const n = try test_sut.extractCandidates(.korean, &empty_tbl, &.{ bub0, bub1 }, &cands);
    try std.testing.expectEqual(@as(usize, 1), n);
    try std.testing.expectEqualStrings(minjun, cands[0].stem_slice);

    var mask_buf: [64]u8 = undefined;
    var rest_buf: [64]u8 = undefined;
    const ml0 = try table.maskText(bub0, &mask_buf);
    try std.testing.expectEqualStrings("__G00__", mask_buf[0..ml0.masked_len]);
    const rl0 = try table.restoreText(&ml0.plan, "Hello __G00__", &rest_buf);
    try std.testing.expectEqualStrings("Hello Minjun-nim", rest_buf[0..rl0]);

    const ml1 = try table.maskText(bub1, &mask_buf);
    try std.testing.expectEqualStrings("__G00__", mask_buf[0..ml1.masked_len]);
    const rl1 = try table.restoreText(&ml1.plan, "Call __G00__", &rest_buf);
    try std.testing.expectEqualStrings("Call Minjun-ssi", rest_buf[0..rl1]);

    var pre_suffixed = test_sut.GlossaryTable.init(.korean, 1);
    try pre_suffixed.upsert(minjun, "Minjun-nim");
    const ml2 = try pre_suffixed.maskText(bub0, &mask_buf);
    try std.testing.expectEqualStrings("__G00__", mask_buf[0..ml2.masked_len]);
    const rl2 = try pre_suffixed.restoreText(&ml2.plan, "Hi __G00__", &rest_buf);
    try std.testing.expectEqualStrings("Hi Minjun-nim", rest_buf[0..rl2]);
}

test "GlossaryView maskText and restoreText operate directly on plain UTF-8 TSV and preserve buffers on error" {
    const tsv = "# lang: ja\n\xe3\x82\xbf\xe3\x83\x8a\xe3\x82\xab\tTanaka\n";
    const view = try test_sut.GlossaryView.open(tsv);

    var tiny_mask = [_]u8{ 0xAA, 0xBB };
    try std.testing.expectError(error.InvalidSize, view.maskText("\xe3\x82\xbf\xe3\x83\x8a\xe3\x82\xab", &tiny_mask));
    try std.testing.expectEqualSlices(u8, &.{ 0xAA, 0xBB }, &tiny_mask);

    var mask_ok: [32]u8 = undefined;
    const ml = try view.maskText("\xe3\x82\xbf\xe3\x83\x8a\xe3\x82\xab\xe3\x81\x95\xe3\x82\x93", &mask_ok);
    try std.testing.expectEqualStrings("__G00__", mask_ok[0..ml.masked_len]);

    var tiny_rest = [_]u8{ 0x55, 0x66 };
    try std.testing.expectError(error.InvalidSize, view.restoreText(&ml.plan, "__G00__", &tiny_rest));
    try std.testing.expectEqualSlices(u8, &.{ 0x55, 0x66 }, &tiny_rest);

    var rest_ok: [32]u8 = undefined;
    const rl = try view.restoreText(&ml.plan, "Hi __G00__", &rest_ok);
    try std.testing.expectEqualStrings("Hi Tanaka-san", rest_ok[0..rl]);
}

test "GlossaryView propagates parse errors instead of panicking on unvalidated bytes" {
    const view = test_sut.GlossaryView{
        .bytes = "broken_line_without_tab\n",
        .source_lang = .japanese,
        .revision = 1,
        .entry_count = 1,
        .pool_bytes = 23,
    };
    try std.testing.expectError(error.InvalidArg, view.entryAt(0));
    try std.testing.expectError(error.InvalidArg, view.lookup("broken"));
    try std.testing.expectError(error.InvalidArg, view.matchPrefix("broken"));
}
