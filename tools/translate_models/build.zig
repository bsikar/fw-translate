//! SPDX-License-Identifier: MIT
//! Copyright (c) 2026 Brighton Sikarskie
//!
//! Host golden test build graph for `tools/translate_models`.

const std = @import("std");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});

    const translate_mod = b.dependency("fw_translate", .{}).module("fw_translate");

    const goldens_mod = b.createModule(.{
        .root_source_file = b.path("generated/translate_model_goldens.zig"),
        .target = target,
        .optimize = optimize,
    });

    const test_mod = b.createModule(.{
        .root_source_file = b.path("tests/goldens.zig"),
        .target = target,
        .optimize = optimize,
    });
    test_mod.addImport("goldens", goldens_mod);
    test_mod.addImport("fw_translate", translate_mod);

    const golden_tests = b.addTest(.{
        .name = "translate_models_goldens",
        .root_module = test_mod,
    });
    b.installArtifact(golden_tests);
    const test_step = b.step("test", "Verify real-model goldens against fw_translate");
    test_step.dependOn(&b.addRunArtifact(golden_tests).step);
}
