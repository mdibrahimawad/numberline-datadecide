import ast
import collections
import csv
import gzip
import hashlib
import io
import json
import pathlib as p
import subprocess as sp
import zipfile

import numpy as np


def git(*a):
    return sp.check_output(["git", *a]).decode().splitlines()


rows = []
paths = {}
for ref in git("for-each-ref", "--format=%(refname:short)", "refs/remotes/origin"):
    if ref in ("origin", "origin/HEAD"):
        continue
    tip = git("rev-parse", ref)[0]
    for line in git("ls-tree", "-r", tip):
        meta, path = line.split("\t", 1)
        h = meta.split()[2]
        paths[h] = path
        rows.append([ref, tip, path, h])
for line in git(
    "log",
    "--all",
    "--full-history",
    "--format=%H",
    "--raw",
    "--no-abbrev",
    "-m",
    "--no-renames",
):
    if not line:
        continue
    if line.startswith(":"):
        meta, path = line.split("\t", 1)
        h = meta.split()[3]
        if h == "0" * 40:
            continue
        paths[h] = path
        rows.append(["change", commit, path, h])
    else:
        commit = line
proc = sp.Popen(["git", "cat-file", "--batch"], stdin=sp.PIPE, stdout=sp.PIPE)
out = {}
for h, name in paths.items():
    proc.stdin.write((h + "\n").encode())
    proc.stdin.flush()
    meta = proc.stdout.readline().split()
    if len(meta) < 3:
        out[h] = ["", "missing", ""]
        continue
    n = int(meta[-1])
    b = proc.stdout.read(n)
    assert proc.stdout.read(1) == b"\n"
    assert hashlib.sha1(b"blob " + str(n).encode() + b"\0" + b).hexdigest() == h
    status = "hash only"
    info = ""
    try:
        ext = p.Path(name).suffix.lower()
        if ext in [
            ".py",
            ".md",
            ".txt",
            ".tex",
            ".sh",
            ".yaml",
            ".json",
            ".jsonl",
            ".ipynb",
            ".csv",
            ".tsv",
            ".bib",
        ]:
            t = b.decode()
            info = str(len(t.splitlines()))
            status = "utf8 lines"
            if ext == ".py":
                ast.parse(t)
                status = "AST parsed"
            if ext in [".json", ".ipynb"]:
                json.loads(t)
                status = "JSON parsed"
            if ext == ".jsonl":
                for l in t.splitlines():
                    json.loads(l)
                status = "jsonl parsed"
            if ext in [".csv", ".tsv"]:
                info = str(
                    collections.Counter(
                        map(
                            len,
                            csv.reader(
                                io.StringIO(t), delimiter="," if ext == ".csv" else "\t"
                            ),
                        )
                    )
                )
                status = "field widths"
        if ext in [".npz", ".npy"]:
            z = np.load(io.BytesIO(b), allow_pickle=False)
            d = {}
            for k in z.files if ext == ".npz" else ["data"]:
                a = z[k] if ext == ".npz" else z
                d[k] = [
                    a.shape,
                    str(a.dtype),
                    int((~np.isfinite(a)).sum()) if a.dtype.kind in "ifcu" else None,
                ]
            info = json.dumps(d)
            status = "array shape dtype nonfinite"
        if ext == ".zip":
            with zipfile.ZipFile(io.BytesIO(b)) as z:
                if sum(m.file_size for m in z.infolist()) < 800000000:
                    bad = z.testzip()
                    if bad:
                        raise ValueError(bad)
                    status = "zip CRC"
        if ext == ".gz":
            info = str(len(gzip.decompress(b)))
            status = "gzip CRC bytes"
    except Exception as e:
        status = "check exception"
        info = str(e)[:200]
    out[h] = [n, status, info]
proc.stdin.close()
proc.wait()
with gzip.open("ledger.csv.gz", "wt") as f:
    w = csv.writer(f)
    w.writerow(
        "branch commit path blob bytes validation evidence dependency claim issue".split()
    )
    for ref, c, path, h in rows:
        w.writerow(
            [
                ref,
                c,
                path,
                h,
                *out[h],
                path.split("/")[0],
                "unmapped",
                "see audit notes",
            ]
        )
print(len(rows), len(out), collections.Counter(x[1] for x in out.values()))
