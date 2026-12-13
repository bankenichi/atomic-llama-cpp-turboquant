#!/usr/bin/env python3
"""Check that the fork's hook sites in upstream-owned files are still present.

The fork adds code to files that upstream also owns (type switches, supports_op lists,
dispatch calls, graph hooks). An upstream merge resolved the wrong way can drop such a hook
without a build error and without a test failure: the operation then runs on the CPU and the
result stays correct. This script reads docs/development/fork-hooks.tsv, which lists every hook
as "file, scope, regex, minimum count", and reports the rows that no longer hold.

Standard library only; it reads the files of the working tree or, with --ref, of any commit
through `git show`, so a merge can be checked without a checkout.

TSV columns (tab separated, '#' starts a comment line, the first non-comment line is the header):
    feature_id  file  scope  regex  min_count  status  note
  scope   '(file)' for the whole file, otherwise one or more steps joined by ' > ':
            NAME        the body of every definition of NAME (function, struct, namespace or
                        array initializer): the identifier followed by balanced () and [] up to a
                        '{' that is not preceded by a ';'
            case LABEL  the statements of every 'case LABEL:' (stacked labels count as one) up to
                        the next case/default of the same block, or the end of the block
          Example: 'ggml_backend_cuda_device_supports_op > case GGML_OP_MUL_MAT'.
          A scope that is not found is an error for that row; the check never falls back to the
          whole file.
  regex   Python regular expression, counted on the scope with comments removed (string literals
          are kept, so an environment variable name inside getenv("...") can be matched)
  status  'required' (a miss fails the run) or 'known-loss' (a hook that is lost today and is
          listed in the output; it does not fail; if it passes again the output says to flip it)

Orphan table (docs/development/fork-orphans.tsv): fork-owned files that must be referenced by
some other source file. Columns: feature_id, files (comma separated; references among them do not
count), regex (ERE for git grep that proves a reference), status ('required' or 'known-loss'),
note. A file group nobody references is a warning, never a failure.

Exit status: 0 all required rows hold, 1 a required row failed, 2 the tables could not be read.
"""

import argparse
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_TSV = ROOT / "docs" / "development" / "fork-hooks.tsv"
DEFAULT_ORPHANS = ROOT / "docs" / "development" / "fork-orphans.tsv"

C_LIKE = {".c", ".cc", ".cpp", ".cxx", ".h", ".hh", ".hpp", ".cu", ".cuh", ".m", ".mm",
          ".metal", ".comp", ".glsl", ".inc", ".cl", ".hip"}
HASH_LIKE = {".py", ".txt", ".cmake", ".sh", ".yml", ".yaml"}


class RowError(Exception):
    """A row that cannot be evaluated (missing file, scope not found, bad regex)."""


# ---------------------------------------------------------------------------------------------
# reading files

class Source:
    def __init__(self, root, ref):
        self.root = root
        self.ref = ref
        self.cache = {}

    def read(self, path):
        if path in self.cache:
            return self.cache[path]
        if self.ref:
            proc = subprocess.run(["git", "-C", str(self.root), "show", "%s:%s" % (self.ref, path)],
                                  capture_output=True)
            data = proc.stdout if proc.returncode == 0 else None
        else:
            p = self.root / path
            data = p.read_bytes() if p.is_file() else None
        text = None if data is None else data.decode("utf-8", "replace").replace("\r\n", "\n")
        self.cache[path] = text
        return text


# ---------------------------------------------------------------------------------------------
# comment / string masking (offsets are preserved: every removed character becomes a space)

def lex_c(text):
    """Return (stripped, masked). stripped: comments blanked. masked: comments, strings and
    character literals blanked as well (used for brace matching and identifier search)."""
    n = len(text)
    strip = list(text)
    mask = list(text)
    i = 0

    def blank(buf, a, b):
        for k in range(a, b):
            if buf[k] != "\n":
                buf[k] = " "

    while i < n:
        c = text[i]
        nxt = text[i + 1] if i + 1 < n else ""
        if c == "/" and nxt == "/":
            j = i
            while j < n and text[j] != "\n":
                if text[j] == "\\" and j + 1 < n and text[j + 1] == "\n":
                    j += 1  # line continuation keeps the comment going
                j += 1
            blank(strip, i, j)
            blank(mask, i, j)
            i = j
        elif c == "/" and nxt == "*":
            j = text.find("*/", i + 2)
            j = n if j < 0 else j + 2
            blank(strip, i, j)
            blank(mask, i, j)
            i = j
        elif c == '"':
            # C++ raw string: R"delim( ... )delim"
            if i > 0 and text[i - 1] == "R" and (i < 2 or not (text[i - 2].isalnum() or text[i - 2] == "_")):
                m = re.compile(r'"([^()\\ \n]{0,16})\(').match(text, i)
                if m:
                    end = text.find(")" + m.group(1) + '"', m.end())
                    j = n if end < 0 else end + len(m.group(1)) + 2
                    blank(mask, i + 1, j - 1)
                    i = j
                    continue
            j = i + 1
            while j < n and text[j] != '"' and text[j] != "\n":
                if text[j] == "\\":
                    j += 1
                j += 1
            blank(mask, i + 1, min(j, n))
            i = j + 1
        elif c == "'":
            if i > 0 and (text[i - 1].isalnum() or text[i - 1] == "_"):
                i += 1  # digit separator (1'000) or a suffix, not a character literal
                continue
            j = i + 1
            while j < n and text[j] != "'" and text[j] != "\n":
                if text[j] == "\\":
                    j += 1
                j += 1
            blank(mask, i + 1, min(j, n))
            i = j + 1
        else:
            i += 1
    return "".join(strip), "".join(mask)


def lex_hash(text):
    """Same for languages with '#' comments and ' " strings (Python, CMake, shell)."""
    n = len(text)
    strip = list(text)
    mask = list(text)
    i = 0

    def blank(buf, a, b):
        for k in range(a, b):
            if buf[k] != "\n":
                buf[k] = " "

    while i < n:
        c = text[i]
        if c == "#":
            j = text.find("\n", i)
            j = n if j < 0 else j
            blank(strip, i, j)
            blank(mask, i, j)
            i = j
        elif c in "\"'":
            q = text[i:i + 3]
            if q in ('"""', "'''"):
                j = text.find(q, i + 3)
                j = n if j < 0 else j + 3
                blank(mask, i + 3, max(i + 3, j - 3))
                i = j
                continue
            j = i + 1
            while j < n and text[j] != c and text[j] != "\n":
                if text[j] == "\\":
                    j += 1
                j += 1
            blank(mask, i + 1, min(j, n))
            i = j + 1
        else:
            i += 1
    return "".join(strip), "".join(mask)


def lex(path, text):
    suffix = Path(path).suffix.lower()
    name = Path(path).name
    if suffix in C_LIKE:
        return lex_c(text), True
    if suffix in HASH_LIKE or name == "CMakeLists.txt":
        return lex_hash(text), False
    return (text, text), False


# ---------------------------------------------------------------------------------------------
# scopes

def match_close(masked, open_pos):
    """Offset of the '}' that closes the '{' at open_pos, or -1."""
    depth = 0
    for k in range(open_pos, len(masked)):
        ch = masked[k]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return k
    return -1


def find_definitions(masked, name, lo, hi):
    """Bodies (start, end) of every definition of NAME inside [lo, hi)."""
    out = []
    rx = re.compile(r"(?<![\w$])" + re.escape(name) + r"(?![\w$])")
    for m in rx.finditer(masked, lo, hi):
        k = m.end()
        depth = 0
        ok = False
        while k < hi:
            ch = masked[k]
            if ch in "([":
                depth += 1
            elif ch in ")]":
                depth -= 1
                if depth < 0:
                    break  # NAME is an argument of an enclosing call
            elif depth == 0 and ch == ";":
                break  # declaration, call or plain use
            elif depth == 0 and ch == "{":
                ok = True
                break
            k += 1
        if not ok:
            continue
        end = match_close(masked, k)
        if end < 0:
            continue
        out.append((k + 1, end))
    return out


def find_case_windows(masked, label, lo, hi):
    """Statement windows of every 'case LABEL:' inside [lo, hi)."""
    out = []
    rx = re.compile(r"(?<![\w$])case\s+" + re.escape(label) + r"\s*:")
    case_rx = re.compile(r"(?<![\w$])(case\s+[^:;{}]*?:(?!:)|default\s*:)")
    for m in rx.finditer(masked, lo, hi):
        start_depth = masked.count("{", lo, m.start()) - masked.count("}", lo, m.start())
        pos = m.end()
        # skip stacked labels directly after this one
        while True:
            nm = re.compile(r"\s*(case\s+[^:;{}]*?:(?!:)|default\s*:)").match(masked, pos, hi)
            if not nm:
                break
            pos = nm.end()
        depth = start_depth
        k = pos
        end = hi
        while k < hi:
            ch = masked[k]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth < start_depth:
                    end = k
                    break
            elif depth == start_depth and ch in "cd":
                cm = case_rx.match(masked, k, hi)
                if cm and (k == 0 or not (masked[k - 1].isalnum() or masked[k - 1] in "_$")):
                    end = k
                    break
            k += 1
        out.append((m.start(), end))
    return out


def merge_intervals(iv):
    iv = sorted(iv)
    out = []
    for a, b in iv:
        if out and a <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return out


def resolve_scope(scope, masked, c_like):
    """Return the list of (start, end) intervals the scope selects."""
    if scope == "(file)":
        return [(0, len(masked))]
    if not c_like:
        raise RowError("scope %r needs a C-like source file; use (file)" % scope)
    iv = [(0, len(masked))]
    for step in [s.strip() for s in scope.split(">")]:
        nxt = []
        for lo, hi in iv:
            if step.startswith("case "):
                nxt += find_case_windows(masked, step[5:].strip(), lo, hi)
            else:
                nxt += find_definitions(masked, step, lo, hi)
        if not nxt:
            raise RowError("scope %r: step %r not found" % (scope, step))
        iv = merge_intervals(nxt)
    return iv


# ---------------------------------------------------------------------------------------------
# tables

def read_table(path, ncols, what):
    rows = []
    header_seen = False
    try:
        lines = Path(path).read_text(encoding="utf-8").splitlines()
    except OSError as e:
        raise SystemExit("%s: cannot read %s: %s" % (what, path, e))
    for no, line in enumerate(lines, 1):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        parts = line.split("\t")
        if not header_seen:
            header_seen = True
            continue
        if len(parts) != ncols:
            raise SystemExit("%s:%d: %d tab-separated columns, expected %d" % (path, no, len(parts), ncols))
        rows.append((no, [p.strip() for p in parts]))
    return rows


def check_hook_rows(rows, src, wanted, known_as_required, tsv_name, file_rx=None):
    results = []
    for no, (fid, file, scope, regex, min_count, status, note) in rows:
        if wanted and fid not in wanted:
            continue
        if file_rx and not file_rx.search(file):
            continue
        if status not in ("required", "known-loss"):
            raise SystemExit("%s:%d: status must be required or known-loss, got %r" % (tsv_name, no, status))
        try:
            need = int(min_count)
        except ValueError:
            raise SystemExit("%s:%d: min_count %r is not a number" % (tsv_name, no, min_count))
        eff = "required" if (known_as_required and status == "known-loss") else status
        res = {"fid": fid, "file": file, "scope": scope, "regex": regex, "need": need,
               "status": status, "eff": eff, "note": note, "found": None, "error": None, "line": no}
        try:
            try:
                rx = re.compile(regex, re.MULTILINE)
            except re.error as e:
                raise RowError("bad regex: %s" % e)
            text = src.read(file)
            if text is None:
                raise RowError("file not found")
            (strip, masked), c_like = lex(file, text)
            iv = resolve_scope(scope, masked, c_like)
            body = "\n".join(strip[a:b] for a, b in iv)
            res["found"] = len(rx.findall(body))
        except RowError as e:
            res["error"] = str(e)
        res["ok"] = res["error"] is None and res["found"] >= need
        results.append(res)
    return results


def ere_grep(src, regex, group):
    """Files (outside group, docs, tests, scripts) whose text matches the ERE."""
    cmd = ["git", "-C", str(src.root), "grep", "-l", "-I", "-E", "-e", regex]
    if src.ref:
        cmd.append(src.ref)
    cmd += ["--", "ggml", "src", "common", "tools", "include", "examples", "cmake", "CMakeLists.txt"]
    proc = subprocess.run(cmd, capture_output=True)
    out = []
    prefix = (src.ref + ":") if src.ref else ""
    for line in proc.stdout.decode("utf-8", "replace").splitlines():
        p = line[len(prefix):] if prefix and line.startswith(prefix) else line
        if p in group or p.startswith(("docs/", "tests/", "scripts/")) or p.endswith(".md"):
            continue
        out.append(p)
    return out


def check_orphans(rows, src, wanted, known_as_required, file_rx=None):
    results = []
    for no, (fid, files, regex, status, note) in rows:
        if wanted and fid not in wanted:
            continue
        group = [f.strip() for f in files.split(",") if f.strip()]
        if file_rx and not any(file_rx.search(f) for f in group):
            continue
        if status not in ("required", "known-loss"):
            raise SystemExit("orphan table:%d: status must be required or known-loss, got %r" % (no, status))
        if known_as_required and status == "known-loss":
            status = "required"
        missing = [f for f in group if src.read(f) is None]
        refs = ere_grep(src, regex, set(group))
        results.append({"fid": fid, "files": group, "regex": regex, "status": status, "note": note,
                        "missing": missing, "refs": refs, "line": no})
    return results


# ---------------------------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description="Check the fork's hook sites (see the module docstring).")
    ap.add_argument("--tsv", default=str(DEFAULT_TSV), help="hook table (default: docs/development/fork-hooks.tsv)")
    ap.add_argument("--orphans", default=str(DEFAULT_ORPHANS),
                    help="orphan table (default: docs/development/fork-orphans.tsv; '' skips it)")
    ap.add_argument("--ref", default=None, help="check this git ref instead of the working tree (read with git show)")
    ap.add_argument("--repo", default=str(ROOT), help="repository to read (default: the one holding this script)")
    ap.add_argument("--features", default="", help="comma separated feature ids; only their rows are checked")
    ap.add_argument("--files", default="", help="regular expression; only rows whose file path matches are checked")
    ap.add_argument("--known-loss-as-required", action="store_true",
                    help="treat known-loss rows as required (shows what a restored or old tree would do)")
    ap.add_argument("-v", "--verbose", action="store_true", help="also print one line per row that holds")
    args = ap.parse_args()

    wanted = {f.strip() for f in args.features.split(",") if f.strip()}
    src = Source(Path(args.repo), args.ref)
    label = args.ref or "working tree"

    rows = [(no, p) for no, p in read_table(args.tsv, 7, "hook table")]
    try:
        file_rx = re.compile(args.files) if args.files else None
    except re.error as e:
        print("fork-hooks: bad --files expression: %s" % e, file=sys.stderr)
        return 2
    results = check_hook_rows(rows, src, wanted, args.known_loss_as_required, Path(args.tsv).name, file_rx)
    if wanted:
        unknown = wanted - {r["fid"] for r in results}
        if unknown:
            print("fork-hooks: no rows for feature id(s): %s" % ", ".join(sorted(unknown)), file=sys.stderr)

    def fmt(r, tag):
        where = r["file"] if r["scope"] == "(file)" else "%s [%s]" % (r["file"], r["scope"])
        if r["error"]:
            return "%s %s %s /%s/ %s" % (tag, r["fid"], where, r["regex"], r["error"].upper() if r["error"] == "file not found" else "ERROR: " + r["error"])
        return "%s %s %s /%s/ found %d, expected >= %d" % (tag, r["fid"], where, r["regex"], r["found"], r["need"])

    failed = [r for r in results if r["eff"] == "required" and not r["ok"]]
    passed = [r for r in results if r["eff"] == "required" and r["ok"]]
    lost = [r for r in results if r["eff"] == "known-loss" and not r["ok"]]
    restored = [r for r in results if r["eff"] == "known-loss" and r["ok"]]

    print("fork-hooks: checking %s, table %s" % (label, Path(args.tsv).name))
    for r in failed:
        print(fmt(r, "FAIL"))
    for r in lost:
        print(fmt(r, "KNOWN-LOSS") + (" -- " + r["note"] if r["note"] else ""))
    for r in restored:
        print(fmt(r, "RESTORED") + " -- restored: flip to required")

    warns = 0
    orphan_rows = []
    if args.orphans:
        try:
            orows = read_table(args.orphans, 5, "orphan table") if Path(args.orphans).is_file() else []
        except SystemExit as e:
            print(str(e), file=sys.stderr)
            return 2
        orphan_rows = check_orphans(orows, src, wanted, args.known_loss_as_required, file_rx)
        for o in orphan_rows:
            files = ", ".join(o["files"])
            if o["missing"]:
                print("WARN-ORPHAN %s %s: file(s) not found: %s" % (o["fid"], files, ", ".join(o["missing"])))
                warns += 1
            elif not o["refs"]:
                tag = "KNOWN-ORPHAN" if o["status"] == "known-loss" else "WARN-ORPHAN"
                print("%s %s %s: no source file matches /%s/" % (tag, o["fid"], files, o["regex"]) +
                      (" -- " + o["note"] if o["note"] else ""))
                if o["status"] != "known-loss":
                    warns += 1
            elif o["status"] == "known-loss":
                print("RESTORED-ORPHAN %s %s: referenced again by %s -- flip to required" % (o["fid"], files, o["refs"][0]))

    if args.verbose:
        for r in passed:
            where = r["file"] if r["scope"] == "(file)" else "%s [%s]" % (r["file"], r["scope"])
            print("ok   %s %s /%s/ found %d" % (r["fid"], where, r["regex"], r["found"]))

    n_orph_known = sum(1 for o in orphan_rows if o["status"] == "known-loss" and not o["refs"] and not o["missing"])
    print("fork-hooks summary: %d rows checked on %s: %d required ok, %d FAIL, %d known-loss still lost, "
          "%d known-loss restored; orphan files: %d warnings, %d known" %
          (len(results), label, len(passed), len(failed), len(lost), len(restored), warns, n_orph_known))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
