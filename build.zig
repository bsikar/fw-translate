//! SPDX-License-Identifier: MIT
//! Copyright (c) 2026 Brighton Sikarskie
//!
//! Build graph for `fw_translate`: standalone freestanding offline translation
//! runtime (TRN1 sidecar, OCR preprocess, DB detector post-process, CTC decode,
//! SentencePiece TVOC tokenizer, quantized Marian TMNT inference, glossary,
//! chapter checkpoint/job engine, and bubble overlay renderer).

const std = @import("std");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});

    const err_mod = b.createModule(.{
        .root_source_file = b.path("src/internal/err.zig"),
        .target = target,
        .optimize = optimize,
    });

    const crc32_mod = b.createModule(.{
        .root_source_file = b.path("src/internal/crc32.zig"),
        .target = target,
        .optimize = optimize,
    });

    const sidecar_mod = b.createModule(.{
        .root_source_file = b.path("src/internal/sidecar.zig"),
        .target = target,
        .optimize = optimize,
    });
    sidecar_mod.addImport("crc32", crc32_mod);
    sidecar_mod.addImport("err", err_mod);

    const lang_mod = b.createModule(.{
        .root_source_file = b.path("src/internal/lang.zig"),
        .target = target,
        .optimize = optimize,
    });
    lang_mod.addImport("err", err_mod);
    lang_mod.addImport("sidecar", sidecar_mod);

    const glossary_mod = b.createModule(.{
        .root_source_file = b.path("src/internal/glossary.zig"),
        .target = target,
        .optimize = optimize,
    });
    glossary_mod.addImport("crc32", crc32_mod);
    glossary_mod.addImport("err", err_mod);
    glossary_mod.addImport("sidecar", sidecar_mod);
    glossary_mod.addImport("lang", lang_mod);

    const ocr_mod = b.createModule(.{
        .root_source_file = b.path("src/internal/ocr_preprocess.zig"),
        .target = target,
        .optimize = optimize,
    });
    ocr_mod.addImport("err", err_mod);

    const vocab_mod = b.createModule(.{
        .root_source_file = b.path("src/internal/vocab.zig"),
        .target = target,
        .optimize = optimize,
    });
    vocab_mod.addImport("crc32", crc32_mod);
    vocab_mod.addImport("err", err_mod);

    const tok_mod = b.createModule(.{
        .root_source_file = b.path("src/internal/tokenizer.zig"),
        .target = target,
        .optimize = optimize,
    });
    tok_mod.addImport("vocab", vocab_mod);
    tok_mod.addImport("err", err_mod);

    const overlay_mask_mod = b.createModule(.{
        .root_source_file = b.path("src/internal/overlay_mask.zig"),
        .target = target,
        .optimize = optimize,
    });
    overlay_mask_mod.addImport("sidecar", sidecar_mod);

    const overlay_mod = b.createModule(.{
        .root_source_file = b.path("src/internal/overlay.zig"),
        .target = target,
        .optimize = optimize,
    });
    overlay_mod.addImport("err", err_mod);
    overlay_mod.addImport("sidecar", sidecar_mod);
    overlay_mod.addImport("overlay_mask", overlay_mask_mod);

    const ctc_mod = b.createModule(.{
        .root_source_file = b.path("src/internal/ctc_decode.zig"),
        .target = target,
        .optimize = optimize,
    });
    ctc_mod.addImport("crc32", crc32_mod);
    ctc_mod.addImport("err", err_mod);
    ctc_mod.addImport("lang", lang_mod);

    const det_grp_mod = b.createModule(.{
        .root_source_file = b.path("src/internal/detector_group.zig"),
        .target = target,
        .optimize = optimize,
    });

    const det_mod = b.createModule(.{
        .root_source_file = b.path("src/internal/detector_post.zig"),
        .target = target,
        .optimize = optimize,
    });
    det_mod.addImport("detector_group", det_grp_mod);
    det_mod.addImport("err", err_mod);

    const ckpt_mod = b.createModule(.{
        .root_source_file = b.path("src/internal/chapter_checkpoint.zig"),
        .target = target,
        .optimize = optimize,
    });
    ckpt_mod.addImport("crc32", crc32_mod);
    ckpt_mod.addImport("err", err_mod);
    ckpt_mod.addImport("glossary", glossary_mod);
    ckpt_mod.addImport("sidecar", sidecar_mod);

    const job_mod = b.createModule(.{
        .root_source_file = b.path("src/internal/chapter_job.zig"),
        .target = target,
        .optimize = optimize,
    });
    job_mod.addImport("chapter_checkpoint", ckpt_mod);
    job_mod.addImport("err", err_mod);
    job_mod.addImport("glossary", glossary_mod);
    job_mod.addImport("lang", lang_mod);
    job_mod.addImport("overlay", overlay_mod);
    job_mod.addImport("sidecar", sidecar_mod);

    const job_abi_mod = b.createModule(.{
        .root_source_file = b.path("src/chapter_job.zig"),
        .target = target,
        .optimize = optimize,
        .pic = true,
    });
    job_abi_mod.addImport("err", err_mod);
    job_abi_mod.addImport("chapter_job", job_mod);
    job_abi_mod.addImport("sidecar", sidecar_mod);
    job_abi_mod.addImport("overlay", overlay_mod);

    const abi_mod = b.createModule(.{
        .root_source_file = b.path("src/translate.zig"),
        .target = target,
        .optimize = optimize,
        .pic = true,
    });
    abi_mod.addImport("err", err_mod);
    abi_mod.addImport("sidecar", sidecar_mod);
    abi_mod.addImport("lang", lang_mod);
    abi_mod.addImport("glossary", glossary_mod);
    abi_mod.addImport("ocr", ocr_mod);
    abi_mod.addImport("vocab", vocab_mod);
    abi_mod.addImport("tokenizer", tok_mod);
    abi_mod.addImport("overlay", overlay_mod);

    const ctc_abi_mod = b.createModule(.{
        .root_source_file = b.path("src/ctc_decode.zig"),
        .target = target,
        .optimize = optimize,
        .pic = true,
    });
    ctc_abi_mod.addImport("ctc_decode", ctc_mod);
    ctc_abi_mod.addImport("err", err_mod);

    const det_abi_mod = b.createModule(.{
        .root_source_file = b.path("src/detector_post.zig"),
        .target = target,
        .optimize = optimize,
        .pic = true,
    });
    det_abi_mod.addImport("detector_post", det_mod);
    det_abi_mod.addImport("err", err_mod);

    const marian_ops_mod = b.createModule(.{
        .root_source_file = b.path("src/internal/marian_ops.zig"),
        .target = target,
        .optimize = optimize,
    });

    const marian_cont_mod = b.createModule(.{
        .root_source_file = b.path("src/internal/marian_container.zig"),
        .target = target,
        .optimize = optimize,
    });
    marian_cont_mod.addImport("crc32", crc32_mod);
    marian_cont_mod.addImport("err", err_mod);

    const marian_mod = b.createModule(.{
        .root_source_file = b.path("src/internal/marian.zig"),
        .target = target,
        .optimize = optimize,
    });
    marian_mod.addImport("marian_ops", marian_ops_mod);
    marian_mod.addImport("marian_container", marian_cont_mod);
    marian_mod.addImport("err", err_mod);

    const marian_batch_plan_mod = b.createModule(.{
        .root_source_file = b.path("src/internal/marian_batch_plan.zig"),
        .target = target,
        .optimize = optimize,
    });
    marian_batch_plan_mod.addImport("marian_container", marian_cont_mod);
    marian_batch_plan_mod.addImport("err", err_mod);

    const marian_batch_step_mod = b.createModule(.{
        .root_source_file = b.path("src/internal/marian_batch_step.zig"),
        .target = target,
        .optimize = optimize,
    });
    marian_batch_step_mod.addImport("marian_ops", marian_ops_mod);
    marian_batch_step_mod.addImport("marian_container", marian_cont_mod);
    marian_batch_step_mod.addImport("marian_batch_plan", marian_batch_plan_mod);

    const marian_batch_mod = b.createModule(.{
        .root_source_file = b.path("src/internal/marian_batch.zig"),
        .target = target,
        .optimize = optimize,
    });
    marian_batch_mod.addImport("marian_ops", marian_ops_mod);
    marian_batch_mod.addImport("marian_batch_plan", marian_batch_plan_mod);
    marian_batch_mod.addImport("marian_batch_step", marian_batch_step_mod);

    const marian_abi_mod = b.createModule(.{
        .root_source_file = b.path("src/marian.zig"),
        .target = target,
        .optimize = optimize,
        .pic = true,
    });
    marian_abi_mod.addImport("marian", marian_mod);
    marian_abi_mod.addImport("marian_batch", marian_batch_mod);
    marian_abi_mod.addImport("err", err_mod);

    const root_mod = b.createModule(.{
        .root_source_file = b.path("src/root.zig"),
        .target = target,
        .optimize = optimize,
        .pic = true,
    });
    root_mod.addImport("fw_translate_abi", abi_mod);
    root_mod.addImport("ctc_decode_abi", ctc_abi_mod);
    root_mod.addImport("detector_post_abi", det_abi_mod);
    root_mod.addImport("chapter_job_abi", job_abi_mod);
    root_mod.addImport("marian_abi", marian_abi_mod);

    const fw_translate_mod = b.addModule("fw_translate", .{
        .root_source_file = b.path("src/fw_translate.zig"),
        .target = target,
        .optimize = optimize,
    });
    fw_translate_mod.addImport("sidecar", sidecar_mod);
    fw_translate_mod.addImport("vocab", vocab_mod);
    fw_translate_mod.addImport("overlay", overlay_mod);
    fw_translate_mod.addImport("ctc_decode", ctc_mod);
    fw_translate_mod.addImport("detector_post", det_mod);
    fw_translate_mod.addImport("chapter_checkpoint", ckpt_mod);
    fw_translate_mod.addImport("chapter_job", job_mod);
    fw_translate_mod.addImport("marian_container", marian_cont_mod);
    fw_translate_mod.addImport("marian_batch_plan", marian_batch_plan_mod);

    const library = b.addLibrary(.{
        .name = "fw_translate",
        .linkage = .static,
        .root_module = root_mod,
    });
    library.bundle_compiler_rt = false;
    library.link_function_sections = true;
    library.link_data_sections = true;
    library.root_module.pic = true;
    b.installArtifact(library);

    // Keep the cross-target pure-Zig ABI layout smoke compile on default_step.
    const smoke_mod = b.createModule(.{
        .root_source_file = b.path("tests/fw_translate_smoke.zig"),
        .target = target,
        .optimize = optimize,
    });
    smoke_mod.addImport("fw_translate", fw_translate_mod);
    const smoke = b.addObject(.{
        .name = "fw_translate_smoke",
        .root_module = smoke_mod,
    });
    b.default_step.dependOn(&smoke.step);

    const test_step = b.step("test", "Run Zig fw_translate unit and ABI tests");
    if (target.result.os.tag != .freestanding) {
        const smoke_test_mod = b.createModule(.{
            .root_source_file = b.path("tests/fw_translate_smoke.zig"),
            .target = target,
            .optimize = optimize,
        });
        smoke_test_mod.addImport("fw_translate", fw_translate_mod);
        smoke_test_mod.linkLibrary(library);
        test_step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = smoke_test_mod })).step);
    }

    test_step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = crc32_mod })).step);
    test_step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = sidecar_mod })).step);

    const abi_tmod = b.createModule(.{
        .root_source_file = b.path("tests/abi.zig"),
        .target = target,
        .optimize = optimize,
    });
    abi_tmod.addImport("err", err_mod);
    abi_tmod.addImport("fw_translate_abi", abi_mod);
    abi_tmod.addImport("tokenizer", tok_mod);
    test_step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = abi_tmod })).step);

    const lang_tmod = b.createModule(.{
        .root_source_file = b.path("tests/lang.zig"),
        .target = target,
        .optimize = optimize,
    });
    lang_tmod.addImport("lang", lang_mod);
    lang_tmod.addImport("sidecar", sidecar_mod);
    test_step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = lang_tmod })).step);

    test_step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = glossary_mod })).step);
    test_step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = ocr_mod })).step);
    test_step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = tok_mod })).step);

    const overlay_tmod = b.createModule(.{
        .root_source_file = b.path("tests/overlay.zig"),
        .target = target,
        .optimize = optimize,
    });
    overlay_tmod.addImport("overlay", overlay_mod);
    overlay_tmod.addImport("sidecar", sidecar_mod);
    test_step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = overlay_tmod })).step);

    const ctc_tmod = b.createModule(.{
        .root_source_file = b.path("tests/ctc_decode.zig"),
        .target = target,
        .optimize = optimize,
    });
    ctc_tmod.addImport("ctc_decode_abi", ctc_abi_mod);
    ctc_tmod.addImport("ctc_decode", ctc_mod);
    ctc_tmod.addImport("err", err_mod);
    test_step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = ctc_tmod })).step);

    const det_tmod = b.createModule(.{
        .root_source_file = b.path("tests/detector_post.zig"),
        .target = target,
        .optimize = optimize,
    });
    det_tmod.addImport("detector_post_abi", det_abi_mod);
    det_tmod.addImport("detector_post", det_mod);
    det_tmod.addImport("err", err_mod);
    test_step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = det_tmod })).step);

    const job_tmod = b.createModule(.{
        .root_source_file = b.path("tests/chapter_job.zig"),
        .target = target,
        .optimize = optimize,
    });
    job_tmod.addImport("err", err_mod);
    job_tmod.addImport("chapter_checkpoint", ckpt_mod);
    job_tmod.addImport("chapter_job", job_mod);
    job_tmod.addImport("chapter_job_abi", job_abi_mod);
    job_tmod.addImport("sidecar", sidecar_mod);
    job_tmod.addImport("glossary", glossary_mod);
    job_tmod.addImport("overlay", overlay_mod);
    test_step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = job_tmod })).step);

    const marian_tmod = b.createModule(.{
        .root_source_file = b.path("tests/marian.zig"),
        .target = target,
        .optimize = optimize,
    });
    marian_tmod.addImport("marian_ops", marian_ops_mod);
    marian_tmod.addImport("marian_container", marian_cont_mod);
    marian_tmod.addImport("marian", marian_mod);
    marian_tmod.addImport("err", err_mod);
    test_step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = marian_tmod })).step);

    const marian_batch_tmod = b.createModule(.{
        .root_source_file = b.path("tests/marian_batch.zig"),
        .target = target,
        .optimize = optimize,
    });
    marian_batch_tmod.addImport("marian_ops", marian_ops_mod);
    marian_batch_tmod.addImport("marian_container", marian_cont_mod);
    marian_batch_tmod.addImport("marian", marian_mod);
    marian_batch_tmod.addImport("marian_batch", marian_batch_mod);
    test_step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = marian_batch_tmod })).step);

    const marian_abi_tmod = b.createModule(.{
        .root_source_file = b.path("tests/marian_abi.zig"),
        .target = target,
        .optimize = optimize,
    });
    marian_abi_tmod.addImport("err", err_mod);
    marian_abi_tmod.addImport("marian_abi", marian_abi_mod);
    test_step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = marian_abi_tmod })).step);
}
