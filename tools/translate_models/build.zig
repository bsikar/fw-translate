//! SPDX-License-Identifier: MIT
//! Copyright (c) 2026 Brighton Sikarskie
//!
//! Host ABI golden test build graph for `tools/translate_models`.

const std = @import("std");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});

    const translate_dep = b.dependency("fw_translate", .{
        .target = target,
        .optimize = optimize,
    });
    const translate_lib = translate_dep.artifact("fw_translate");

    const goldens_mod = b.createModule(.{
        .root_source_file = b.path("generated/translate_model_goldens.zig"),
        .target = target,
        .optimize = optimize,
    });

    const test_mod = b.createModule(.{
        .root_source_file = b.path("tests/golden_abi.zig"),
        .target = target,
        .optimize = optimize,
    });
    test_mod.addImport("goldens", goldens_mod);
    test_mod.linkLibrary(translate_lib);

    const abi_tests = b.addTest(.{ .root_module = test_mod });
    const test_step = b.step("test", "Verify real-model goldens against fw_translate C ABI");
    test_step.dependOn(&b.addRunArtifact(abi_tests).step);
}
