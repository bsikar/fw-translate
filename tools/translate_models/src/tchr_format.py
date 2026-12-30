# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Brighton Sikarskie
"""TCHR CTC character-table codec and deterministic script-pruning filters."""

from __future__ import annotations

import struct
import zlib
from dataclasses import dataclass

TCHR_MAGIC = 0x52484354
TCHR_VERSION = 1
TCHR_HEADER_BYTES = 36
TCHR_MAX_CLASSES = 65536
TCHR_MAX_GLYPH_BYTES = 64
TCHR_INDEX_NONE = 0xFFFFFFFF

_VALID_OCR_MODELS = (1, 2, 3)
_MIN_CLASSES = 2
_ASCII_LO = 0x20
_ASCII_HI = 0x7F
_HDR_FMT = "<IHHII B3s IIII"


@dataclass(frozen=True)
class TchrTable:
    """Parsed contents of a binary TCHR CTC character table."""

    ocr_model: int
    blank_index: int
    unk_index: int
    tokens: tuple[str, ...]
    container_crc32: int


class DeterministicPrng:
    """Tiny dependency-free 64-bit SplitMix PRNG for reproducible fixtures."""

    def __init__(self, seed: int) -> None:
        """Seed PRNG state from an integer seed."""
        self.state = seed & 0xFFFFFFFFFFFFFFFF

    def next_u64(self) -> int:
        """Advance state and return next 64-bit unsigned integer."""
        self.state = (self.state + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
        z = self.state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
        return (z ^ (z >> 31)) & 0xFFFFFFFFFFFFFFFF

    def randrange(self, stop: int) -> int:
        """Return deterministic integer in [0, stop)."""
        if stop <= 0:
            msg = f"randrange stop must be positive, got {stop}"
            raise ValueError(msg)
        return self.next_u64() % stop

    def randint(self, lo: int, hi: int) -> int:
        """Return deterministic integer in inclusive range [lo, hi]."""
        return lo + self.randrange(hi - lo + 1)

    def randfloat(self) -> float:
        """Return deterministic float in [0.0, 1.0)."""
        return (self.next_u64() >> 11) / float(1 << 53)

    def choice(self, seq: list[str] | tuple[str, ...]) -> str:
        """Pick one deterministic string element from non-empty sequence."""
        return seq[self.randrange(len(seq))]

    def choice_int(self, seq: list[int] | tuple[int, ...]) -> int:
        """Pick one deterministic integer element from non-empty sequence."""
        return seq[self.randrange(len(seq))]


def _validate_tchr_args(
    tokens: list[str] | tuple[str, ...],
    ocr_model: int,
    blank_index: int,
    unk_index: int,
) -> None:
    """Validate class bounds, script ID, blank glyph, and unknown index."""
    class_count = len(tokens)
    if class_count < _MIN_CLASSES or class_count > TCHR_MAX_CLASSES:
        msg = f"invalid class_count={class_count}"
        raise ValueError(msg)
    if ocr_model not in _VALID_OCR_MODELS:
        msg = f"invalid ocr_model={ocr_model}"
        raise ValueError(msg)
    if not (0 <= blank_index < class_count):
        msg = f"blank_index={blank_index} out of range"
        raise ValueError(msg)
    if tokens[blank_index] != "":
        msg = "blank class entry must be empty string"
        raise ValueError(msg)
    if unk_index != TCHR_INDEX_NONE and (unk_index == blank_index or unk_index >= class_count):
        msg = f"invalid unk_index={unk_index}"
        raise ValueError(msg)


def encode_tchr(
    tokens: list[str] | tuple[str, ...],
    *,
    ocr_model: int,
    blank_index: int = 0,
    unk_index: int = TCHR_INDEX_NONE,
) -> bytes:
    """Serialize a token table into canonical TCHR wire bytes.

    Args:
        tokens: Ordered class glyph strings (blank entry must be "").
        ocr_model: Script ID matching `lang.OcrModel` (1=ko, 2=ja, 3=zh).
        blank_index: Class index representing the CTC blank symbol.
        unk_index: Unknown glyph class index or `TCHR_INDEX_NONE`.

    Returns:
        Complete serialized `TCHR` container bytes with IEEE CRC-32 checksum.

    Raises:
        ValueError: Invalid class counts, blank string mismatch, or oversized glyph.
    """
    _validate_tchr_args(tokens, ocr_model, blank_index, unk_index)
    pool = bytearray()
    offsets: list[int] = [0]
    for idx, glyph in enumerate(tokens):
        raw = glyph.encode("utf-8")
        if idx != blank_index and (len(raw) == 0 or len(raw) > TCHR_MAX_GLYPH_BYTES):
            msg = f"glyph[{idx}] utf-8 byte len={len(raw)} out of range [1, {TCHR_MAX_GLYPH_BYTES}]"
            raise ValueError(msg)
        pool.extend(raw)
        offsets.append(len(pool))

    offset_bytes = struct.pack(f"<{len(offsets)}I", *offsets)
    total_bytes = TCHR_HEADER_BYTES + len(offset_bytes) + len(pool)
    frame = bytearray(
        struct.pack(
            _HDR_FMT,
            TCHR_MAGIC,
            TCHR_VERSION,
            0,
            total_bytes,
            0,
            ocr_model,
            b"\x00\x00\x00",
            len(tokens),
            blank_index,
            unk_index,
            len(pool),
        ),
    )
    frame.extend(offset_bytes)
    frame.extend(pool)
    crc = zlib.crc32(frame) & 0xFFFFFFFF
    struct.pack_into("<I", frame, 12, crc)
    return bytes(frame)


def decode_tchr(data: bytes) -> TchrTable:
    """Validate and decode a serialized `TCHR` binary container.

    Args:
        data: Serialized bytes matching `src/ctc_decode.zig` `TCHR` format.

    Returns:
        Decoded `TchrTable` after validating magic, bounds, offsets, UTF-8, and CRC-32.

    Raises:
        ValueError: Malformed header, truncated payload, invalid offsets, or CRC mismatch.
    """
    if len(data) < TCHR_HEADER_BYTES:
        msg = f"TCHR buffer too short: {len(data)} < {TCHR_HEADER_BYTES}"
        raise ValueError(msg)
    (
        magic,
        version,
        flags,
        total_bytes,
        crc_recorded,
        ocr_model,
        _pad,
        class_count,
        blank_index,
        unk_index,
        pool_bytes,
    ) = struct.unpack_from(_HDR_FMT, data, 0)
    if magic != TCHR_MAGIC or version != TCHR_VERSION or flags != 0:
        msg = f"invalid TCHR header magic=0x{magic:08X} version={version} flags={flags}"
        raise ValueError(msg)
    if ocr_model not in _VALID_OCR_MODELS or _pad != b"\x00\x00\x00":
        msg = f"invalid TCHR ocr_model={ocr_model} or non-zero reserved padding"
        raise ValueError(msg)
    if total_bytes != len(data):
        msg = f"TCHR length mismatch: header={total_bytes}, actual={len(data)}"
        raise ValueError(msg)

    masked = bytearray(data)
    masked[12:16] = b"\x00\x00\x00\x00"
    if (zlib.crc32(masked) & 0xFFFFFFFF) != crc_recorded:
        msg = "TCHR CRC-32 mismatch"
        raise ValueError(msg)

    if class_count < _MIN_CLASSES or class_count > TCHR_MAX_CLASSES:
        msg = f"invalid TCHR class_count={class_count}"
        raise ValueError(msg)
    if blank_index >= class_count:
        msg = f"invalid TCHR blank_index={blank_index}"
        raise ValueError(msg)
    if unk_index != TCHR_INDEX_NONE and (unk_index >= class_count or unk_index == blank_index):
        msg = f"invalid TCHR unk_index={unk_index}"
        raise ValueError(msg)

    pool_off = TCHR_HEADER_BYTES + (class_count + 1) * 4
    if pool_off + pool_bytes != total_bytes:
        msg = "TCHR section layout mismatch"
        raise ValueError(msg)
    offsets = struct.unpack_from(f"<{class_count + 1}I", data, TCHR_HEADER_BYTES)
    if offsets[0] != 0 or offsets[-1] != pool_bytes:
        msg = "TCHR offsets boundary mismatch"
        raise ValueError(msg)
    tokens: list[str] = []
    for idx in range(class_count):
        start, end = offsets[idx], offsets[idx + 1]
        if end < start or end > pool_bytes:
            msg = f"TCHR non-monotonic offset at class {idx}"
            raise ValueError(msg)
        glyph_len = end - start
        if glyph_len > TCHR_MAX_GLYPH_BYTES:
            msg = f"TCHR glyph[{idx}] len={glyph_len} exceeds {TCHR_MAX_GLYPH_BYTES}"
            raise ValueError(msg)
        if idx != blank_index and idx != unk_index and glyph_len == 0:
            msg = f"TCHR empty non-blank glyph at class {idx}"
            raise ValueError(msg)
        tokens.append(data[pool_off + start : pool_off + end].decode("utf-8"))
    return TchrTable(
        ocr_model=ocr_model,
        blank_index=blank_index,
        unk_index=unk_index,
        tokens=tuple(tokens),
        container_crc32=crc_recorded,
    )


def _ascii_printable() -> set[str]:
    """Return printable ASCII characters 0x20..0x7E."""
    return {chr(code) for code in range(_ASCII_LO, _ASCII_HI)}


def keep_set_korean() -> set[str]:
    """Build KS X 1001 common Hangul syllables + ASCII/punct keep set."""
    keep = _ascii_printable()
    for hi in range(0xB0, 0xC9):
        for lo in range(0xA1, 0xFF):
            try:
                keep.add(bytes([hi, lo]).decode("euc-kr"))
            except UnicodeDecodeError:
                continue
    return keep


# High-frequency manga/fantasy/action JIS X 0208 Level-2 kanji beyond Level-1 (RA8FW-2440).
_MANGA_EXTRA_KANJI = (
    "\u5486\u54ee\u6bb2\u6ec5\u7149\u7344\u65ac\u546a\u7729\u6688\u75c9\u6523"
    "\u5632\u7b11\u615f\u6144\u8e8d\u8e74\u545f\u5598\u54ac\u63b4\u6bb4\u6c61"
    "\u7259\u8ecc\u9b42\u9b44\u90aa\u9b54\u5996\u7363\u72c2\u6bc0\u7815\u88c2"
    "\u713c\u707c\u51cd\u96f7\u9583\u77ac\u5239\u90a3\u51a5\u5e7d\u95c7\u6697"
    "\u554f\u7b54\u5606\u606f\u5410\u547c\u5438\u6012\u618e\u6068\u61a4\u6168"
    "\u6ce3\u6d99\u54fd\u553e\u8210\u565b\u5642\u5636\u558a\u55a7\u5629\u55f7"
    "\u7738\u77b3\u7768\u7761\u7791\u77a5\u77aa\u775b\u986b\u9802\u9810\u9858"
    "\u5203\u5263\u69cd\u76fe\u93a7\u515c\u7bad\u5f13\u9283\u5f3e\u70ae\u7206"
    "\u6bba\u622e\u5c60\u5265\u5263\u5272\u523a\u8cab\u7a7f\u5d29\u58ca\u5815"
    "\u523b\u5370\u7d0b\u7ae0\u795e\u4ecf\u8056\u7f6a\u7f70\u5951\u7d04\u8a93"
    "\u59eb\u5deb\u5973\u5a18\u59c9\u59b9\u5144\u5f1f\u7236\u6bcd\u7956\u5e2b"
    "\u5f92\u4f8d\u5fcd\u76d7\u8cca\u9a0e\u58eb\u50ad\u5175\u738b\u7687\u5e1d"
    "\u9f8d\u7adc\u9cf3\u51f0\u864e\u72fc\u9df9\u9db4\u86c7\u8718\u86db\u8702"
)


def keep_set_japanese() -> set[str]:
    """Build JIS X 0208 ku 1..5 (punct/kana) + ku 16..47 (Level-1 kanji) keep set."""
    keep = _ascii_printable()
    for ku in (*range(1, 6), *range(16, 48)):
        b1 = 0xA0 + ku
        for ten in range(1, 95):
            try:
                keep.add(bytes([b1, 0xA0 + ten]).decode("euc-jp"))
            except UnicodeDecodeError:
                continue
    return keep


def keep_set_japanese_manga() -> set[str]:
    """JIS X 0208 Level-1 + curated high-frequency manga JIS-L2 kanji keep set (RA8FW-2440)."""
    keep = keep_set_japanese()
    keep.update(_MANGA_EXTRA_KANJI)
    # Include top JIS X 0208 Level-2 blocks (ku 48..54) covering ~500 additional manga kanji.
    for ku in range(48, 55):
        b1 = 0xA0 + ku
        for ten in range(1, 95):
            try:
                keep.add(bytes([b1, 0xA0 + ten]).decode("euc-jp"))
            except UnicodeDecodeError:
                continue
    return keep


def keep_set_chinese() -> set[str]:
    """Build GB2312 Level-1 + Big5 Level-1 Simplified/Traditional Hanzi + punct keep set."""
    keep = _ascii_printable()
    for b1 in range(0xB0, 0xD8):
        for b2 in range(0xA1, 0xFF):
            try:
                keep.add(bytes([b1, b2]).decode("gb2312"))
            except UnicodeDecodeError:
                continue
    for b1 in range(0xA4, 0xC7):
        for b2 in (*range(0x40, 0x7F), *range(0xA1, 0xFF)):
            try:
                keep.add(bytes([b1, b2]).decode("big5"))
            except UnicodeDecodeError:
                continue
    keep.update(
        "\u3002\uff0c\uff01\uff1f\u3001\uff1a\u300c\u300d\u300e\u300f\uff08\uff09\u2014\u2026",
    )
    return keep


def build_keep_set(strategy: str) -> set[str] | None:
    """Resolve named pruning strategy into target character keep set."""
    strategies: dict[str, set[str] | None] = {
        "none": None,
        "korean_ksx1001": keep_set_korean(),
        "japanese_jis_l1": keep_set_japanese(),
        "japanese_jis_l1_plus_manga_top500": keep_set_japanese_manga(),
        "chinese_gb2312_big5": keep_set_chinese(),
    }
    if strategy not in strategies:
        msg = f"unknown prune_strategy={strategy!r}"
        raise ValueError(msg)
    return strategies[strategy]


def build_pruned_vocab(
    dict_lines: list[str],
    output_dim: int,
    strategy: str,
) -> tuple[list[str], list[int], list[str]]:
    """Map an upstream PaddleOCR dictionary and output size to pruned class IDs.

    Args:
        dict_lines: Lines read from an upstream PaddleOCR dictionary text file.
        output_dim: Output class dimension of the upstream ONNX model.
        strategy: Pruning strategy name (`korean_ksx1001`, `japanese_jis_l1`, etc.).

    Returns:
        Tuple of `(full_tokens, keep_class_ids, pruned_tokens)`.

    Raises:
        ValueError: If `output_dim` disagrees with dictionary length by > 2 tokens.
    """
    n_dict = len(dict_lines)
    if output_dim == n_dict + 2:
        full_tokens = ["", *dict_lines, " "]
    elif output_dim == n_dict + 1:
        full_tokens = ["", *dict_lines]
    elif output_dim > n_dict + 2:
        full_tokens = ["", *dict_lines, *[""] * (output_dim - n_dict - 1)]
    else:
        msg = f"dict length {n_dict} exceeds model output_dim={output_dim}"
        raise ValueError(msg)

    keep_chars = build_keep_set(strategy)
    if keep_chars is None:
        all_ids = list(range(len(full_tokens)))
        return full_tokens, all_ids, list(full_tokens)

    want = set(keep_chars) | {" "}
    keep_ids = [0] + [idx for idx in range(1, len(full_tokens)) if full_tokens[idx] in want]
    pruned = [full_tokens[idx] for idx in keep_ids]
    return full_tokens, keep_ids, pruned


NPUB_MAGIC = 0x3155_504E  # "NPU1" little-endian
NPUB_VERSION = 1
NPUB_HEADER_BYTES = 32
NPUB_REGION_DESC_BYTES = 16
NPUB_MAX_REGIONS = 8
NPUB_ROLE_OTHER = 4
NPUB_RFLAG_BAKED = 0x1
NPUB_RFLAG_ALIAS = 0x2
_FNV_OFFSET = 0x811C_9DC5
_FNV_PRIME = 0x0100_0193


def _npub_fnv1a32(data: bytes) -> int:
    digest = _FNV_OFFSET
    for b in data:
        digest = ((digest ^ b) * _FNV_PRIME) & 0xFFFF_FFFF
    return digest


def embed_tchr_in_npub(npub_bytes: bytes, tchr_bytes: bytes) -> bytes:
    """Embed a validated `TCHR` charset payload as a `BAKED` `role=other` region in `NPU1`."""
    decode_tchr(tchr_bytes)
    if len(npub_bytes) < NPUB_HEADER_BYTES:
        msg = "truncated .npub header"
        raise ValueError(msg)
    magic, version, old_total, old_regions, old_cmd_off, cmd_len, accel_macs, old_fnv = (
        struct.unpack_from("<8I", npub_bytes, 0)
    )
    if magic != NPUB_MAGIC or version != NPUB_VERSION:
        msg = f"invalid NPU1 header: magic=0x{magic:08x} version={version}"
        raise ValueError(msg)
    if old_total < NPUB_HEADER_BYTES or old_total > len(npub_bytes):
        msg = f"invalid NPU1 total_bytes={old_total}"
        raise ValueError(msg)
    if old_regions >= NPUB_MAX_REGIONS:
        msg = f"cannot embed TCHR: .npub already has {old_regions} regions (max {NPUB_MAX_REGIONS})"
        raise ValueError(msg)
    if _npub_fnv1a32(npub_bytes[NPUB_HEADER_BYTES:old_total]) != old_fnv:
        msg = "input .npub FNV-1a checksum mismatch"
        raise ValueError(msg)

    old_table_end = NPUB_HEADER_BYTES + old_regions * NPUB_REGION_DESC_BYTES
    if (
        old_table_end > old_total
        or (cmd_len & 3) != 0
        or cmd_len == 0
        or old_cmd_off < old_table_end
        or old_cmd_off + cmd_len > old_total
    ):
        msg = "invalid NPU1 table/cmd bounds"
        raise ValueError(msg)

    descs = bytearray()
    shift = NPUB_REGION_DESC_BYTES
    for i in range(old_regions):
        role, flags, size_bytes, data_off = struct.unpack_from(
            "<4I", npub_bytes, NPUB_HEADER_BYTES + i * NPUB_REGION_DESC_BYTES
        )
        if (flags & ~(NPUB_RFLAG_BAKED | NPUB_RFLAG_ALIAS)) != 0 or (
            (flags & NPUB_RFLAG_BAKED) != 0 and (flags & NPUB_RFLAG_ALIAS) != 0
        ):
            msg = f"invalid NPU1 region flags 0x{flags:x} at index {i}"
            raise ValueError(msg)
        if (flags & NPUB_RFLAG_BAKED) != 0:
            if data_off < old_table_end or data_off + size_bytes > old_total:
                msg = f"NPU1 baked region {i} out of bounds"
                raise ValueError(msg)
            if (
                role == NPUB_ROLE_OTHER
                and size_bytes >= TCHR_HEADER_BYTES
                and struct.unpack_from("<I", npub_bytes, data_off)[0] == TCHR_MAGIC
            ):
                msg = "NPU1 container already carries an embedded TCHR region"
                raise ValueError(msg)
            new_off = data_off + shift
        elif (flags & NPUB_RFLAG_ALIAS) != 0:
            if data_off >= i:
                msg = f"NPU1 alias region {i} references non-preceding region {data_off}"
                raise ValueError(msg)
            new_off = data_off
        else:
            new_off = data_off
        descs.extend(struct.pack("<4I", role, flags, size_bytes, new_off))

    payload = npub_bytes[old_table_end:old_total]
    new_table_end = old_table_end + shift
    shifted_end = new_table_end + len(payload)
    aligned_tchr_off = (shifted_end + 3) & ~3
    pad_len = aligned_tchr_off - shifted_end
    new_total = aligned_tchr_off + len(tchr_bytes)
    if new_total > 0xFFFF_FFFF:
        msg = "NPU1 container exceeds u32 size limit"
        raise ValueError(msg)

    descs.extend(struct.pack("<4I", NPUB_ROLE_OTHER, NPUB_RFLAG_BAKED, len(tchr_bytes), aligned_tchr_off))

    body = bytes(descs) + payload + bytes(pad_len) + tchr_bytes
    digest = _npub_fnv1a32(body)
    header = struct.pack(
        "<8I",
        NPUB_MAGIC,
        NPUB_VERSION,
        new_total,
        old_regions + 1,
        old_cmd_off + shift,
        cmd_len,
        accel_macs,
        digest,
    )
    return header + body


def extract_tchr_from_npub(npub_bytes: bytes) -> TchrTable:
    """Extract and validate an embedded `TCHR` charset from an `NPU1` recognizer container."""
    if len(npub_bytes) < NPUB_HEADER_BYTES:
        msg = "truncated .npub header"
        raise ValueError(msg)
    magic, version, total_bytes, region_count, _, _, _, expected_fnv = struct.unpack_from(
        "<8I", npub_bytes, 0
    )
    if magic != NPUB_MAGIC or version != NPUB_VERSION:
        msg = f"invalid NPU1 header: magic=0x{magic:08x} version={version}"
        raise ValueError(msg)
    if total_bytes < NPUB_HEADER_BYTES or total_bytes > len(npub_bytes):
        msg = "invalid NPU1 total_bytes"
        raise ValueError(msg)
    if region_count > NPUB_MAX_REGIONS:
        msg = f"invalid NPU1 region_count={region_count}"
        raise ValueError(msg)
    table_end = NPUB_HEADER_BYTES + region_count * NPUB_REGION_DESC_BYTES
    if table_end > total_bytes:
        msg = "truncated NPU1 region descriptor table"
        raise ValueError(msg)
    if _npub_fnv1a32(npub_bytes[NPUB_HEADER_BYTES:total_bytes]) != expected_fnv:
        msg = "NPU1 FNV-1a checksum mismatch"
        raise ValueError(msg)

    found: bytes | None = None
    for i in range(region_count):
        role, flags, size_bytes, data_off = struct.unpack_from(
            "<4I", npub_bytes, NPUB_HEADER_BYTES + i * NPUB_REGION_DESC_BYTES
        )
        if (
            role == NPUB_ROLE_OTHER
            and (flags & NPUB_RFLAG_BAKED) != 0
            and size_bytes >= TCHR_HEADER_BYTES
            and data_off >= table_end
            and data_off + size_bytes <= total_bytes
            and struct.unpack_from("<I", npub_bytes, data_off)[0] == TCHR_MAGIC
        ):
            if found is not None:
                msg = "multiple embedded TCHR regions found in NPU1 container"
                raise ValueError(msg)
            found = npub_bytes[data_off : data_off + size_bytes]
    if found is not None:
        return decode_tchr(found)
    msg = "no embedded TCHR region found in NPU1 container"
    raise ValueError(msg)
