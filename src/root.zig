//! SPDX-License-Identifier: MIT
//! Copyright (c) 2026 Brighton Sikarskie
//!
//! Public surface of `fw_translate` -- pure-Zig, zero-heap, freestanding
//! offline manga/comic translation runtime (`ja`/`zh`/`ko` -> `en`).

pub const err = @import("err.zig");
pub const util = @import("util.zig");
pub const crc32 = @import("crc32.zig");
pub const sidecar = @import("sidecar.zig");
pub const lang = @import("lang.zig");
pub const glossary = @import("glossary.zig");
pub const ocr_preprocess = @import("ocr_preprocess.zig");
pub const vocab = @import("vocab.zig");
pub const tokenizer = @import("tokenizer.zig");
pub const overlay_mask = @import("overlay_mask.zig");
pub const overlay = @import("overlay.zig");
pub const ctc_decode = @import("ctc_decode.zig");
pub const detector_group = @import("detector_group.zig");
pub const detector_post = @import("detector_post.zig");
pub const chapter_checkpoint = @import("chapter_checkpoint.zig");
pub const chapter_job = @import("chapter_job.zig");
pub const marian_ops = @import("marian_ops.zig");
pub const marian_container = @import("marian_container.zig");
pub const marian = @import("marian.zig");
pub const marian_batch_plan = @import("marian_batch_plan.zig");
pub const marian_batch_step = @import("marian_batch_step.zig");
pub const marian_batch = @import("marian_batch.zig");

pub const TranslateError = err.TranslateError;

pub const SidecarHeader = sidecar.SidecarHeader;
pub const SidecarKey = sidecar.SidecarKey;
pub const PageEntry = sidecar.PageEntry;
pub const BubbleRecord = sidecar.BubbleRecord;
pub const VocabHeader = vocab.VocabHeader;
pub const OverlayStyle = overlay.Style;
pub const OverlayBubbleSpec = overlay.BubbleSpec;
pub const OverlayFitResult = overlay.FitResult;
pub const CtcCharsetHeader = ctc_decode.CharsetHeader;
pub const CtcDecodeCfg = ctc_decode.DecodeCfg;
pub const CtcDecodeResult = ctc_decode.DecodeResult;
pub const DetLine = detector_post.DetLine;
pub const DetBubble = detector_post.DetBubble;
pub const DetCfg = detector_post.DetCfg;
pub const DetSummary = detector_post.DetSummary;
pub const JobChapter = chapter_checkpoint.ChapterSpec;
pub const JobPolicy = chapter_job.Policy;
pub const JobEnv = chapter_checkpoint.EnvState;
pub const JobOcrBubble = chapter_checkpoint.OcrBubble;
pub const JobSpan = chapter_checkpoint.Span;
pub const JobStatus = chapter_checkpoint.Status;
pub const JobHooks = chapter_job.Hooks;
pub const MarianHeader = marian_container.MarianHeader;
pub const MarianStats = marian_container.MarianStats;
pub const MarianBatchCfg = marian_batch_plan.MarianBatchCfg;
pub const MarianBatchJob = marian_batch_plan.MarianBatchJob;
pub const MarianBatchStats = marian_batch_plan.MarianBatchStats;

comptime {
    _ = err;
    _ = util;
    _ = crc32;
    _ = sidecar;
    _ = lang;
    _ = glossary;
    _ = ocr_preprocess;
    _ = vocab;
    _ = tokenizer;
    _ = overlay_mask;
    _ = overlay;
    _ = ctc_decode;
    _ = detector_group;
    _ = detector_post;
    _ = chapter_checkpoint;
    _ = chapter_job;
    _ = marian_ops;
    _ = marian_container;
    _ = marian;
    _ = marian_batch_plan;
    _ = marian_batch_step;
    _ = marian_batch;
}

test "fw_translate root wires inline submodule tests" {
    _ = crc32;
    _ = sidecar;
    _ = glossary;
    _ = ocr_preprocess;
    _ = tokenizer;
    const testing = @import("std").testing;
    try testing.expect(chapter_job.requiredWorkBytes() > 0);
}
