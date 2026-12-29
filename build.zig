//! SPDX-License-Identifier: MIT
//! Copyright (c) 2026 Brighton Sikarskie
//!
//! Standalone freestanding Zig 0.17.0 offline translation runtime (`fw_translate`):
//! TRN1 sidecar & in-progress checkpoint, plain UTF-8 TSV glossary, OCR preprocess,
//! DB detector post-process, NPU1-embedded TCHR CTC decode, unified TMNT quantized
//! Marian inference (embedded TVOC + TSLT), resumable chapter job engine, and
//! bubble overlay renderer.

const std = @import("std");

pub fn build(b: *std.Build) void {
    const translate_mod = b.addModule("fw_translate", .{
        .root_source_file = b.path("src/root.zig"),
    });
    if (b.dep_prefix.len != 0) return;

    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});

    const lib_module = b.createModule(.{
        .root_source_file = b.path("src/root.zig"),
        .target = target,
        .optimize = optimize,
        .pic = true,
    });
    const library = b.addLibrary(.{
        .name = "fw_translate",
        .linkage = .static,
        .root_module = lib_module,
    });
    library.link_function_sections = true;
    library.link_data_sections = true;
    library.bundle_compiler_rt = library.root_module.resolved_target.?.result.os.tag != .freestanding;
    b.installArtifact(library);

    // Freestanding Cortex-M85 compile check (zero heap / zero OS).
    const cm85_target = b.resolveTargetQuery(.{
        .cpu_arch = .thumb,
        .os_tag = .freestanding,
        .abi = .eabihf,
        .cpu_model = .{ .explicit = &std.Target.arm.cpu.cortex_m85 },
    });
    const freestanding_mod = b.createModule(.{
        .root_source_file = b.path("src/root.zig"),
        .target = cm85_target,
        .optimize = .ReleaseSmall,
    });
    const freestanding_lib = b.addLibrary(.{
        .name = "fw_translate_freestanding",
        .linkage = .static,
        .root_module = freestanding_mod,
    });
    freestanding_lib.link_function_sections = true;
    freestanding_lib.link_data_sections = true;
    freestanding_lib.bundle_compiler_rt = false;
    const freestanding_step = b.step(
        "check-freestanding",
        "Compile fw_translate for thumb-freestanding-eabihf (cortex_m85)",
    );
    freestanding_step.dependOn(&freestanding_lib.step);

    const test_step = b.step("test", "Run fw_translate unit and integration tests");
    const inline_test_mod = b.createModule(.{
        .root_source_file = b.path("src/root.zig"),
        .target = target,
        .optimize = optimize,
    });
    test_step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = inline_test_mod })).step);

    const test_roots = [_][]const u8{
        "tests/fw_translate_smoke.zig",
        "tests/sidecar.zig",
        "tests/glossary.zig",
        "tests/lang.zig",
        "tests/overlay.zig",
        "tests/ctc_decode.zig",
        "tests/detector_post.zig",
        "tests/chapter_job.zig",
        "tests/marian.zig",
        "tests/marian_batch.zig",
        "tests/adversarial_hardening.zig",
    };
    for (test_roots) |root_path| {
        const test_mod = b.createModule(.{
            .root_source_file = b.path(root_path),
            .target = target,
            .optimize = optimize,
        });
        test_mod.addImport("fw_translate", translate_mod);
        test_step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = test_mod })).step);
    }
}
