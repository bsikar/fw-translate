//! SPDX-License-Identifier: MIT
//! Copyright (c) 2026 Brighton Sikarskie
//!
//! Build graph for `tools/translate_eval`: host evaluation harness scoring
//! detection IoU P/R, OCR CER, and Marian chrF across float reference,
//! host int8 (`fw_translate`), and optional emulator traces.

const std = @import("std");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});

    const translate_mod = b.dependency("fw_translate", .{}).module("fw_translate");

    const exe_mod = b.createModule(.{
        .root_source_file = b.path("src/main.zig"),
        .target = target,
        .optimize = optimize,
    });
    exe_mod.addImport("fw_translate", translate_mod);
    exe_mod.addAnonymousImport("eval_corpus", .{
        .root_source_file = b.path("corpus/eval_corpus.json"),
    });

    const executable = b.addExecutable(.{
        .name = "translate_eval",
        .root_module = exe_mod,
    });
    b.installArtifact(executable);

    const run_tool = b.addRunArtifact(executable);
    run_tool.step.dependOn(b.getInstallStep());
    run_tool.addPassthruArgs();
    const run_step = b.step("run", "Run multilingual translation evaluation harness");
    run_step.dependOn(&run_tool.step);

    const test_options = b.addOptions();
    test_options.addOptionPath("tool_exe", executable.getEmittedBin());

    const eval_mod = b.createModule(.{
        .root_source_file = b.path("src/cli.zig"),
        .target = target,
        .optimize = optimize,
    });
    eval_mod.addImport("fw_translate", translate_mod);
    eval_mod.addAnonymousImport("eval_corpus", .{
        .root_source_file = b.path("corpus/eval_corpus.json"),
    });

    const eval_test_mod = b.createModule(.{
        .root_source_file = b.path("tests/eval.zig"),
        .target = target,
        .optimize = optimize,
    });
    eval_test_mod.addOptions("tool_options", test_options);
    eval_test_mod.addImport("eval", eval_mod);

    const eval_tests = b.addTest(.{ .root_module = eval_test_mod });
    const test_step = b.step("test", "Run translate_eval unit and CLI integration tests");
    test_step.dependOn(&b.addRunArtifact(eval_tests).step);

    const bounds_test_mod = b.createModule(.{
        .root_source_file = b.path("tests/fixtures_bounds.zig"),
        .target = target,
        .optimize = optimize,
    });
    bounds_test_mod.addImport("eval", eval_mod);
    const bounds_tests = b.addTest(.{ .root_module = bounds_test_mod });
    test_step.dependOn(&b.addRunArtifact(bounds_tests).step);

    // Wire inline unit tests in `src/metrics.zig` into `zig build test` (RA8FW-2135).
    const metrics_test_mod = b.createModule(.{
        .root_source_file = b.path("src/metrics.zig"),
        .target = target,
        .optimize = optimize,
    });
    const metrics_tests = b.addTest(.{ .root_module = metrics_test_mod });
    test_step.dependOn(&b.addRunArtifact(metrics_tests).step);
}
