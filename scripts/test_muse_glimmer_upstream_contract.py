#!/usr/bin/env python3
"""Tests for the parts of the upstream contract script that do not need a network.

The script itself reads someone else's artefacts and is run by hand. What is checked here is the
machinery it reads them with, because that machinery is what would rot silently: a header parser
that stops decoding early, a constant lookup that finds nothing, or a report that calls an empty
run a pass would all leave the script printing agreement while comparing nothing.

No network call is made from this file. The header it parses is written below, byte by byte.
"""

from __future__ import annotations

import importlib.util
import struct
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def load_script():
    spec = importlib.util.spec_from_file_location(
        "muse_glimmer_upstream_contract", HERE / "muse_glimmer_upstream_contract.py"
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


MG = load_script()


def gguf_string(text: str) -> bytes:
    raw = text.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def gguf_entry(key: str, value_type: int, payload: bytes) -> bytes:
    return gguf_string(key) + struct.pack("<I", value_type) + payload


def synthetic_header(*, architecture: str = "muse-glimmer", layers: int = 4) -> bytes:
    """A GGUF header with the shape this architecture's files have, written here on purpose.

    Not a copy of a real file: a fixture taken from the artefact under test would pass even if the
    parser read the wrong offsets, because both sides would be wrong together.
    """
    entries = [
        gguf_entry("general.architecture", MG.STRING, gguf_string(architecture)),
        gguf_entry("muse-glimmer.block_count", MG.U32, struct.pack("<I", layers)),
        gguf_entry(
            "muse-glimmer.attention.layer_norm_rms_epsilon", MG.F32, struct.pack("<f", 1e-5)
        ),
        gguf_entry("muse-glimmer.attention.key_length", MG.U32, struct.pack("<I", 128)),
        gguf_entry("muse-glimmer.embedding_length", MG.U32, struct.pack("<I", 6656)),
        gguf_entry("muse-glimmer.attention.head_count", MG.U32, struct.pack("<I", 32)),
        gguf_entry("muse-glimmer.logit_scale", MG.F32, struct.pack("<f", 0.196_116_13)),
        # A bool array, which is how the layer pattern is written: three sliding then one full.
        gguf_entry(
            "muse-glimmer.attention.sliding_window_pattern",
            MG.ARRAY,
            struct.pack("<I", MG.BOOL) + struct.pack("<Q", layers) + bytes([1, 1, 1, 0]),
        ),
        # A long array, to check the parser walks past one it does not keep.
        gguf_entry(
            "tokenizer.ggml.tokens",
            MG.ARRAY,
            struct.pack("<I", MG.STRING)
            + struct.pack("<Q", 5000)
            + b"".join(gguf_string(f"t{i}") for i in range(5000)),
        ),
        gguf_entry("general.file_type", MG.U32, struct.pack("<I", 15)),
    ]
    return (
        b"GGUF"
        + struct.pack("<I", 3)
        + struct.pack("<Q", 731)
        + struct.pack("<Q", len(entries))
        + b"".join(entries)
    )


FAILURES: list[str] = []
CHECKS = 0


def check(name: str, condition: bool, detail: str = "") -> None:
    global CHECKS
    CHECKS += 1
    if condition:
        print(f"  ok   {name}")
    else:
        print(f"  FAIL {name}{': ' + detail if detail else ''}")
        FAILURES.append(name)


def test_header_decodes() -> None:
    meta = MG.read_gguf_metadata(synthetic_header())
    check("every entry is decoded", len(meta) == 10, f"got {len(meta)}")
    check("the architecture is read", meta.get("general.architecture") == "muse-glimmer")
    check("a u32 is read", meta.get("muse-glimmer.attention.key_length") == 128)
    check(
        "a bool array becomes a list of the stated length",
        meta.get("muse-glimmer.attention.sliding_window_pattern") == [True, True, True, False],
        repr(meta.get("muse-glimmer.attention.sliding_window_pattern")),
    )
    check(
        "a long array is walked past without being kept",
        isinstance(meta.get("tokenizer.ggml.tokens"), str)
        and "5000 elements" in meta["tokenizer.ggml.tokens"],
        repr(meta.get("tokenizer.ggml.tokens"))[:60],
    )
    check(
        "the entry after the long array is still reached",
        meta.get("general.file_type") == 15,
        "a parser that mis-sized the array would end up here with nonsense",
    )
    check(
        "exactly one key looks like an epsilon",
        len([k for k in meta if "epsilon" in k or k.endswith("_eps")]) == 1,
    )


def test_a_truncated_header_is_refused() -> None:
    whole = synthetic_header()
    try:
        MG.read_gguf_metadata(whole[: len(whole) // 2])
    except MG.Mismatch as exc:
        check("a truncated header raises", "ended inside entry" in str(exc), str(exc)[:80])
    else:
        check("a truncated header raises", False, "it returned instead, which would be read as agreement")


def test_a_duplicate_key_is_refused() -> None:
    """Two entries with the same key must not come back as one.

    They collapse in the dictionary, so the count of decoded entries falls below the count the
    file declares. Without this case the comparison that catches it has nothing to catch: every
    other fixture here has distinct keys, so removing the comparison stays green — measured.
    """
    entries = [
        gguf_entry("general.architecture", MG.STRING, gguf_string("muse-glimmer")),
        gguf_entry("muse-glimmer.block_count", MG.U32, struct.pack("<I", 4)),
        gguf_entry("muse-glimmer.block_count", MG.U32, struct.pack("<I", 52)),
    ]
    header = (
        b"GGUF"
        + struct.pack("<I", 3)
        + struct.pack("<Q", 731)
        + struct.pack("<Q", len(entries))
        + b"".join(entries)
    )
    try:
        decoded = MG.read_gguf_metadata(header)
    except MG.Mismatch as exc:
        check("a repeated key raises", "decoded" in str(exc), str(exc)[:90])
    else:
        check(
            "a repeated key raises",
            False,
            f"it returned {len(decoded)} entries for a declared {len(entries)}",
        )


def test_a_header_that_is_not_one_is_refused() -> None:
    try:
        MG.read_gguf_metadata(b"NOPE" + synthetic_header()[4:])
    except MG.Mismatch:
        check("bytes that are not a header raise", True)
    else:
        check("bytes that are not a header raise", False)


def test_the_constant_is_read_from_the_source() -> None:
    value = MG.crate_constant("MUSE_GLIMMER_POST_NORM_EPS")
    check(
        "the constant is read out of src/llama3.rs",
        float(value) == 1e-8,
        f"read {value!r}",
    )
    try:
        MG.crate_constant("A_CONSTANT_THAT_IS_NOT_THERE")
    except MG.Mismatch:
        check("a constant that is absent raises instead of returning a default", True)
    else:
        check("a constant that is absent raises instead of returning a default", False)


def test_an_empty_run_is_a_failure() -> None:
    report = MG.Report()
    check("a fresh report has compared nothing", report.passed == 0 and not report.failed)
    report.note("something read but not compared", 1)
    check(
        "a value that is only printed does not count as a comparison",
        report.passed == 0,
        "otherwise printing would be enough to pass the empty-run rule",
    )
    report.compare("a comparison that holds", 1, 1)
    check("a comparison that holds counts", report.passed == 1 and not report.failed)
    report.compare("a comparison that does not", 1, 2)
    check(
        "a comparison that fails is recorded",
        report.passed == 1 and len(report.failed) == 1,
        f"passed={report.passed} failed={report.failed}",
    )


def test_a_reported_revision_is_kept() -> None:
    check(
        "a revision the download reported is used as it is",
        MG.repo_revision("unused/unused", "abc123") == "abc123",
        "no request is made when the header already named it",
    )


def main() -> int:
    print("muse_glimmer_upstream_contract (offline parts)")
    test_header_decodes()
    test_a_truncated_header_is_refused()
    test_a_duplicate_key_is_refused()
    test_a_header_that_is_not_one_is_refused()
    test_the_constant_is_read_from_the_source()
    test_an_empty_run_is_a_failure()
    test_a_reported_revision_is_kept()
    print(f"compared: {CHECKS} checks, {len(FAILURES)} failed")
    if CHECKS == 0:
        print("FAIL: nothing was checked", file=sys.stderr)
        return 1
    if FAILURES:
        for name in FAILURES:
            print(f"FAIL: {name}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
