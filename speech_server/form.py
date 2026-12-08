"""multipart/form-data for POST /v1/align: an `audio` file part and a `text` part, read from the spooled body file
without loading it into memory (the audio part is copied to its own file for the decoder)."""
from __future__ import annotations

import mmap
import re

MAX_HEADER = 1024          # longest Content-Type header / form part header line accepted
_NAME = re.compile(r"[A-Za-z0-9_\-*.!#$%&'^`|~+]+")


class FormError(ValueError):
    """A malformed or incomplete form (the caller's 400)."""


def _params(value: str) -> list[tuple[str, str]]:
    """The `; name=value` parameters after a header's first token, in order: each starts after a semicolon outside
    a quoted string; quoted values lose their quotes and backslash escapes. A parameter that is not name=value is a
    FormError."""
    out, i, n = [], value.find(";"), len(value)
    if i < 0:
        return out
    i += 1
    while i < n:
        while i < n and value[i] in " \t":
            i += 1
        if i >= n:
            break
        m = _NAME.match(value, i)
        if not m:
            raise FormError("malformed header parameter")
        name, i = m.group(0).lower(), m.end()
        while i < n and value[i] in " \t":
            i += 1
        if i >= n or value[i] != "=":
            raise FormError("malformed header parameter")
        i += 1
        while i < n and value[i] in " \t":
            i += 1
        if i < n and value[i] == '"':
            i, buf = i + 1, []
            while i < n and value[i] != '"':
                if value[i] == "\\" and i + 1 < n:
                    i += 1
                buf.append(value[i])
                i += 1
            if i >= n:
                raise FormError("unterminated quoted header parameter")
            v, i = "".join(buf), i + 1
        else:
            j = i
            while i < n and value[i] not in "; \t":
                i += 1
            v = value[j:i]
        while i < n and value[i] in " \t":
            i += 1
        if i < n and value[i] != ";":
            raise FormError("malformed header parameter")
        out.append((name, v))
        i += 1
    return out


def boundary(content_type: str | None) -> bytes:
    """The boundary of a multipart/form-data Content-Type header."""
    if content_type and len(content_type) > MAX_HEADER:
        raise FormError("Content-Type header too long")
    if not content_type or content_type.split(";", 1)[0].strip().lower() != "multipart/form-data":
        raise FormError("send multipart/form-data with an `audio` file part and a `text` part")
    found = None
    for key, b in _params(content_type):
        if key == "boundary":
            if found is not None:
                raise FormError("multipart/form-data with a boundary given twice")
            if not 1 <= len(b) <= 70 or b[-1] == " " or any(not 32 <= ord(c) < 127 for c in b):
                raise FormError("bad multipart boundary")
            found = b.encode("ascii")
    if found is not None:
        return found
    raise FormError("multipart/form-data without a boundary")


def _disposition(head: bytes) -> dict:
    """Content-Disposition parameters (name, filename) of one part's headers."""
    found = None
    for line in head.split(b"\r\n"):
        if b"\r" in line or b"\n" in line:
            raise FormError("malformed form part headers")
        if len(line) > MAX_HEADER:
            raise FormError("form part header line too long")
        k, sep, v = line.partition(b":")
        if not sep or not k.strip():
            raise FormError("malformed form part headers")
        if k.strip().lower() == b"content-disposition":
            if found is not None:
                raise FormError("a form part with Content-Disposition given twice")
            s = v.decode("utf-8", "replace")
            if s.split(";", 1)[0].strip().lower() != "form-data":
                raise FormError("a form part without Content-Disposition: form-data")
            found = {}
            for key, v in _params(s):
                if key in found:
                    raise FormError(f"duplicate Content-Disposition parameter {key!r}")
                found[key] = v
    if found is not None:
        return found
    raise FormError("a form part without Content-Disposition: form-data")


def parts(path: str, content_type: str | None, max_parts: int = 8) -> dict:
    """{name: (start, end)} byte ranges of the form's parts in the body file. Each name at most once; at most
    `max_parts` parts; the closing delimiter must be there (a truncated body is refused)."""
    delim = b"--" + boundary(content_type)
    out = {}
    with open(path, "rb") as f:
        try:
            mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        except ValueError:                      # an empty file cannot be mapped
            raise FormError("empty body") from None
        with mm:
            def delimiter_at(pos: int) -> bool:
                if mm[pos:pos + len(delim)] != delim:
                    return False
                after = pos + len(delim)
                tail = mm[after:after + 2]
                if tail == b"\r\n":
                    return True
                if tail != b"--":
                    return False
                end = after + 2
                return end == len(mm) or mm[end:end + 2] == b"\r\n"

            i, seek = (0, 0) if delimiter_at(0) else (-1, 0)
            while i < 0:
                p = mm.find(b"\r\n" + delim, seek)
                if p < 0:
                    break
                if delimiter_at(p + 2):
                    i = p + 2
                    break
                seek = p + 2
            if i < 0:
                raise FormError("no multipart delimiter in the body")
            while True:
                j = i + len(delim)
                if mm[j:j + 2] == b"--":        # closing delimiter
                    end = j + 2
                    if end == len(mm) or mm[end:end + 2] == b"\r\n":
                        return out
                    raise FormError("malformed closing multipart delimiter")
                if mm[j:j + 2] != b"\r\n":
                    raise FormError("malformed multipart delimiter line")
                h = mm.find(b"\r\n\r\n", j + 2, j + 2 + 8192 + 4)   # bounded: headers are at most 8 KB
                if h < 0:
                    raise FormError("a form part without a header end, or headers over 8 KB")
                d = _disposition(mm[j + 2:h])
                start = h + 4
                # Boundary prefixes can occur naturally in binary audio. It is a delimiter only when the complete
                # boundary is followed by CRLF (another part) or "--" (the close marker).
                seek = start
                while True:
                    nxt = mm.find(b"\r\n" + delim, seek)
                    if nxt < 0:
                        raise FormError("truncated form (no closing delimiter)")
                    if delimiter_at(nxt + 2):
                        break
                    seek = nxt + 2
                name = d.get("name")
                if not name:
                    raise FormError("a form part without a name")
                if name in out:
                    raise FormError(f"form part {name!r} given twice")
                out[name] = (start, nxt)
                if len(out) > max_parts:
                    raise FormError("too many form parts")
                i = nxt + 2


def read_text(path: str, span: tuple[int, int], max_bytes: int) -> str:
    """A text part as UTF-8 (BOM dropped), at most max_bytes."""
    a, b = span
    if b - a > max_bytes:
        raise FormError(f"the text part is over {max_bytes} bytes")
    with open(path, "rb") as f:
        f.seek(a)
        raw = f.read(b - a)
    try:
        return raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise FormError("the text part is not UTF-8") from None


def copy_part(path: str, span: tuple[int, int], dst) -> int:
    """Copy one part's bytes to an open binary file; returns the byte count."""
    a, b = span
    n = 0
    with open(path, "rb") as f:
        f.seek(a)
        while n < b - a:
            chunk = f.read(min(1 << 20, b - a - n))
            if not chunk:
                break
            dst.write(chunk)
            n += len(chunk)
    return n
