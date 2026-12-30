//! SPDX-License-Identifier: MIT
//! Copyright (c) 2026 Brighton Sikarskie
//!
//! Domain error set for `fw_translate`.

/// Recoverable domain errors returned across `fw_translate`.
pub const TranslateError = error{
    InvalidArg,
    InvalidState,
    InvalidSize,
    NotFound,
    NotSupported,
    CrcMismatch,
    ValidationFailed,
    OutOfRange,
    NoSpace,
    IoError,
};
