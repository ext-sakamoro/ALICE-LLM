#!/usr/bin/env python3
"""Compare this crate's Muse Glimmer constants and derivations with the upstream artefacts.

Run by hand. **Not part of CI and not part of preflight**, because it makes network calls and
the crate itself makes none: a gate that needs a network is a gate that goes red when the network
does. What it exists for is narrower and more durable — two things this crate states are not
written anywhere a file of the architecture carries, so without this script their only source is
a comment:

1. `MUSE_GLIMMER_POST_NORM_EPS`. The architecture normalises on the output side of both
   sub-layers with an epsilon of its own, and no key of the GGUF holds it. The constant's source
   is the upstream configuration, and this compares the two.
2. The rotary derivation behind `Llama3Config::layer_applies_rope`. A GGUF of this architecture
   carries two rope bases and both are the same non-zero number, so read literally it claims
   every layer rotates. What makes the derivation sound is that upstream states a rope base per
   layer, gives zero on the layers that run full attention, and those are the layers the layer
   pattern marks as not sliding. This checks that those index sets still agree.

Both are statements about someone else's artefacts, so they can stop being true without anything
here changing. That is why the output carries the run date and the revision it read: a result
from this script is evidence about one revision on one day, not a standing guarantee.

Usage:
    python3 scripts/muse_glimmer_upstream_contract.py            # configuration only
    python3 scripts/muse_glimmer_upstream_contract.py --gguf     # also read the GGUF header

Exit status is 0 only when every comparison passed **and at least one comparison was made**. A
run that compares nothing is a failure: it is the shape this script would take if a key were
renamed upstream, and it must not be readable as agreement.
"""

from __future__ import annotations

import argparse
import datetime
import json
import re
import struct
import sys
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

TEXT_REPO = "meta-models/Muse-Glimmer-1.5-30B"
GGUF_REPO = "meta-models/Muse-Glimmer-1.5-30B-GGUF"
GGUF_FILE = "Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"

# The header holds the key/value block before the tensor table, and the token and merge arrays
# inside it run to about 13 MB, so a smaller window stops part way through them and the keys that
# follow cannot be reached. 16 MiB was measured as not enough.
GGUF_HEADER_BYTES = 24 * 1024 * 1024

# GGUF value types, by the number the format writes.
(U8, I8, U16, I16, U32, I32, F32, BOOL, STRING, ARRAY, U64, I64, F64) = range(13)
_FIXED = {
    U8: ("<B", 1),
    I8: ("<b", 1),
    U16: ("<H", 2),
    I16: ("<h", 2),
    U32: ("<I", 4),
    I32: ("<i", 4),
    F32: ("<f", 4),
    BOOL: ("<?", 1),
    U64: ("<Q", 8),
    I64: ("<q", 8),
    F64: ("<d", 8),
}


class Mismatch(Exception):
    """A comparison that was made and did not hold."""


class Report:
    """Collects comparisons so that both failures and an empty run are visible."""

    def __init__(self) -> None:
        self.passed = 0
        self.failed: list[str] = []

    def compare(self, what: str, got: object, want: object, *, note: str = "") -> None:
        ok = got == want
        mark = "ok  " if ok else "FAIL"
        tail = f"  ({note})" if note else ""
        print(f"  [{mark}] {what}: {got!r} vs {want!r}{tail}")
        if ok:
            self.passed += 1
        else:
            self.failed.append(f"{what}: read {got!r}, expected {want!r}")

    def note(self, what: str, value: object) -> None:
        """Print something read but not compared, so the output shows what was seen."""
        print(f"  [read] {what}: {value!r}")


def fetch(url: str, *, byte_range: tuple[int, int] | None = None) -> tuple[bytes, str]:
    """Return the body and the revision the server reports for it."""
    request = urllib.request.Request(url, headers={"User-Agent": "muse-glimmer-contract/1"})
    if byte_range is not None:
        request.add_header("Range", f"bytes={byte_range[0]}-{byte_range[1]}")
    with urllib.request.urlopen(request, timeout=120) as response:  # noqa: S310 - fixed hosts
        body = response.read()
        revision = response.headers.get("X-Repo-Commit", "(not reported)")
    return body, revision


def repo_revision(repo: str, reported: str) -> str:
    """The revision a section read, asking the metadata endpoint when the download did not say.

    A range request for a large file is answered by a redirect to storage, and that answer does
    not carry the header naming the revision. Without the revision the whole output would be a
    result about an unnamed thing, so the endpoint is asked instead of leaving it blank.
    """
    if reported and reported != "(not reported)":
        return reported
    try:
        body, _ = fetch(f"https://huggingface.co/api/models/{repo}")
        return json.loads(body).get("sha", "(not reported)")
    except (urllib.error.URLError, TimeoutError, ValueError) as exc:
        return f"(could not be determined: {exc})"


def crate_constant(name: str) -> str:
    """Read a constant out of the source rather than restating its value here.

    A second copy of the number in this file would make the script agree with itself.
    """
    source = (REPO_ROOT / "src" / "llama3.rs").read_text(encoding="utf-8")
    found = re.findall(rf"pub const {re.escape(name)}: (?:f32|u32) = ([^;]+);", source)
    if len(found) != 1:
        raise Mismatch(f"expected exactly one definition of {name} in src/llama3.rs, found {len(found)}")
    # Rust allows underscores in a number; Python's int() does too, but float() does not.
    return found[0].strip().replace("_", "")


def read_string(buf: bytes, pos: int) -> tuple[str, int]:
    (length,) = struct.unpack_from("<Q", buf, pos)
    pos += 8
    return buf[pos : pos + length].decode("utf-8", "replace"), pos + length


def read_value(buf: bytes, pos: int, value_type: int) -> tuple[object, int]:
    if value_type in _FIXED:
        fmt, size = _FIXED[value_type]
        (value,) = struct.unpack_from(fmt, buf, pos)
        return value, pos + size
    if value_type == STRING:
        return read_string(buf, pos)
    if value_type == ARRAY:
        (element_type,) = struct.unpack_from("<I", buf, pos)
        (count,) = struct.unpack_from("<Q", buf, pos + 4)
        pos += 12
        # Keep the elements only for the small arrays; for the token and merge arrays the count is
        # what matters and holding 200k strings would just cost memory.
        keep = count <= 4096
        kept: list[object] = []
        for _ in range(count):
            element, pos = read_value(buf, pos, element_type)
            if keep:
                kept.append(element)
        return (kept if keep else f"<{count} elements of type {element_type}>"), pos
    raise Mismatch(f"unknown GGUF value type {value_type} at offset {pos}")


def read_gguf_metadata(buf: bytes) -> dict[str, object]:
    if buf[:4] != b"GGUF":
        raise Mismatch(f"not a GGUF header: first four bytes are {buf[:4]!r}")
    version, tensor_count, kv_count = struct.unpack_from("<IQQ", buf, 4)
    print(f"  [read] GGUF version {version}, {tensor_count} tensors, {kv_count} metadata entries")
    pos = 24
    metadata: dict[str, object] = {}
    for index in range(kv_count):
        try:
            key, pos = read_string(buf, pos)
            (value_type,) = struct.unpack_from("<I", buf, pos)
            value, pos = read_value(buf, pos + 4, value_type)
        except struct.error as exc:
            raise Mismatch(
                f"the header window ({len(buf)} bytes) ended inside entry {index} of {kv_count}; "
                f"raise GGUF_HEADER_BYTES"
            ) from exc
        metadata[key] = value
    if len(metadata) != kv_count:
        raise Mismatch(f"declared {kv_count} metadata entries, decoded {len(metadata)}")
    return metadata


def check_configuration(report: Report) -> str:
    print(f"\nupstream configuration: {TEXT_REPO}/config.json")
    body, revision = fetch(f"https://huggingface.co/{TEXT_REPO}/resolve/main/config.json")
    revision = repo_revision(TEXT_REPO, revision)
    print(f"  [read] revision: {revision}")
    text = json.loads(body)["text_config"]

    # 1. The constant this crate holds because no key supplies it.
    stated = text.get("post_norm_eps", "(absent)")
    report.compare(
        "the output-side epsilon upstream states vs the constant in src/llama3.rs",
        stated,
        float(crate_constant("MUSE_GLIMMER_POST_NORM_EPS")),
        note="the GGUF has no key for this, so the constant's only other source is a comment",
    )
    report.compare(
        "the two epsilons differ",
        stated != text.get("rms_norm_eps"),
        True,
        note=f"input side {text.get('rms_norm_eps')!r}",
    )

    # 2. The rotary derivation: three index sets, which agree today and need not tomorrow.
    layer_types = text.get("layer_types")
    layer_theta = text.get("layer_rope_theta")
    layers = text.get("num_hidden_layers")
    if not isinstance(layer_types, list) or not isinstance(layer_theta, list):
        raise Mismatch(
            "upstream no longer states layer_types and layer_rope_theta as lists; the derivation "
            "behind layer_applies_rope rests on them, so it has to be re-established by hand"
        )
    report.compare("layer_types length vs the layer count", len(layer_types), layers)
    report.compare("layer_rope_theta length vs the layer count", len(layer_theta), layers)
    not_sliding = [i for i, kind in enumerate(layer_types) if kind != "sliding_attention"]
    no_rotation = [i for i, theta in enumerate(layer_theta) if theta == 0]
    report.note("layers that are not sliding", not_sliding)
    report.note("layers whose rope base is zero", no_rotation)
    report.compare(
        "the layers that do not slide are exactly the layers that do not rotate",
        not_sliding,
        no_rotation,
        note="this is what layer_applies_rope derives; the GGUF states neither set",
    )
    report.compare(
        "every rope base is either zero or one shared non-zero number",
        len({theta for theta in layer_theta if theta != 0}),
        1,
        note="more than one would mean the file's single base cannot stand for all layers",
    )

    # 3. The other constant this crate holds because no key supplies it: the token that stands
    #    where an image goes. It is stated outside `text_config`, at the top level.
    whole = json.loads(body)
    report.compare(
        "the image token upstream states vs the constant in src/llama3.rs",
        whole.get("image_token_id", "(absent)"),
        int(crate_constant("MUSE_GLIMMER_IMAGE_TOKEN_ID")),
        note="a text-only build cannot turn it into an embedding, and the text file has no key "
        "for it, so the constant's only other source is a comment",
    )
    report.compare(
        "the video token upstream states vs the constant in src/llama3.rs",
        whole.get("video_token_id", "(absent)"),
        int(crate_constant("MUSE_GLIMMER_VIDEO_TOKEN_ID")),
        note="stated next to the image token; refusing one and not the other leaves half the "
        "hole open, which is what happened before this comparison existed",
    )
    for which in ("image_token_id", "video_token_id"):
        report.compare(
            f"the {which.split('_')[0]} token is inside the vocabulary",
            whole.get(which, -1) < text.get("vocab_size", 0),
            True,
            note="which is why reading it succeeds and the answer is wrong rather than a panic",
        )
    report.compare(
        "the two tokens are different numbers",
        whole.get("image_token_id") != whole.get("video_token_id"),
        True,
        note="one value for both would mean refusing half of what should be refused",
    )

    # 4. Numbers this crate reads from the file rather than holding; printed so a rename shows up.
    for key in ("rms_norm_eps", "qk_scale_factor", "final_logit_softcapping", "output_multiplier"):
        report.note(f"upstream {key}", text.get(key, "(absent)"))
    report.note("upstream head_dim", text.get("head_dim", "(absent)"))
    return revision


def check_gguf(report: Report) -> str:
    print(f"\nGGUF header: {GGUF_REPO}/{GGUF_FILE} (first {GGUF_HEADER_BYTES} bytes)")
    body, revision = fetch(
        f"https://huggingface.co/{GGUF_REPO}/resolve/main/{GGUF_FILE}",
        byte_range=(0, GGUF_HEADER_BYTES - 1),
    )
    revision = repo_revision(GGUF_REPO, revision)
    print(f"  [read] revision: {revision}, received {len(body)} bytes")
    metadata = read_gguf_metadata(body)

    report.compare(
        "the architecture the file names",
        metadata.get("general.architecture"),
        "muse-glimmer",
        note="matched exactly; a prefix match would also take the projector and a sibling",
    )
    epsilon_keys = sorted(k for k in metadata if "epsilon" in k or k.endswith("_eps"))
    report.note("metadata keys that look like an epsilon", epsilon_keys)
    report.compare(
        "the file carries exactly one norm epsilon",
        len(epsilon_keys),
        1,
        note="a second one would mean the output-side epsilon need not be a constant here",
    )
    pattern = metadata.get("muse-glimmer.attention.sliding_window_pattern")
    layers = metadata.get("muse-glimmer.block_count")
    report.compare(
        "the layer pattern covers every layer",
        len(pattern) if isinstance(pattern, list) else "(absent or not a list)",
        layers,
        note="the pattern is the only thing in the file that distinguishes the layers",
    )
    if isinstance(pattern, list):
        report.note(
            "layers the pattern marks as not sliding",
            [i for i, sliding in enumerate(pattern) if not sliding],
        )
    head_width = metadata.get("muse-glimmer.attention.key_length")
    report.compare(
        "the attention head width is stated",
        head_width is not None,
        True,
        note="this architecture's head width is not the hidden width over the head count, so a "
        "file that leaves it out would be read with the quotient",
    )
    hidden = metadata.get("muse-glimmer.embedding_length")
    heads = metadata.get("muse-glimmer.attention.head_count")
    if isinstance(hidden, int) and isinstance(heads, int) and heads:
        report.note("the stated head width", head_width)
        report.compare(
            "the stated head width is not the quotient",
            head_width != hidden // heads,
            True,
            note=f"the quotient would be {hidden // heads}; if the two ever agreed, a reader that "
            "falls back to it would look correct on this file and not on the architecture",
        )
    for key in ("muse-glimmer.logit_scale", "muse-glimmer.final_logit_softcapping"):
        report.note(key, metadata.get(key, "(absent)"))
    report.compare(
        "the file does not state the factor folded into the query norm",
        "muse-glimmer.qk_scale_factor" in metadata,
        False,
        note="a file that states it as well would apply it twice",
    )
    return revision


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--gguf",
        action="store_true",
        help=f"also read the GGUF header ({GGUF_HEADER_BYTES // (1024 * 1024)} MiB)",
    )
    args = parser.parse_args()

    print(f"run date: {datetime.date.today().isoformat()}")
    report = Report()
    revisions: dict[str, str] = {}
    try:
        revisions["configuration"] = check_configuration(report)
        if args.gguf:
            revisions["gguf"] = check_gguf(report)
        else:
            print("\nGGUF header: not read (pass --gguf to read it)")
    except Mismatch as exc:
        print(f"\nstopped: {exc}", file=sys.stderr)
        report.failed.append(str(exc))
    except (urllib.error.URLError, TimeoutError) as exc:
        print(f"\nstopped: could not reach the upstream artefacts: {exc}", file=sys.stderr)
        return 2

    for section, value in revisions.items():
        report.compare(
            f"the revision of the {section} could be named",
            not value.startswith("(") ,
            True,
            note=f"read {value}",
        )

    print(f"\ncompared: {report.passed} passed, {len(report.failed)} failed")
    for section, value in revisions.items():
        print(f"revision read for the {section}: {value}")
    if report.passed == 0:
        print(
            "FAIL: nothing was compared. An empty run is not agreement — a key was probably "
            "renamed upstream.",
            file=sys.stderr,
        )
        return 1
    if report.failed:
        for failure in report.failed:
            print(f"FAIL: {failure}", file=sys.stderr)
        return 1
    print("every comparison held, for the revisions and the date above")
    return 0


if __name__ == "__main__":
    sys.exit(main())
