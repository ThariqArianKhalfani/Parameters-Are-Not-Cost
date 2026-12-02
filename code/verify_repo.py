# -*- coding: utf-8 -*-
"""Re-run the statistical analyses that need only NumPy, SciPy and Matplotlib, in a temporary copy of this repository, and compare what they write
(results/**/*.json, *.csv, *.md) with the files shipped in results/. Nothing in the repository itself is modified.

Usage (from the repository root):   python code/verify_repo.py [--timeout 300] [script.py ...]
Without script names it runs every analyze*/analisis* script whose imports do not reach PyTorch. Prints a Markdown table."""
from __future__ import annotations

import ast
import json
import math
import pathlib
import shutil
import subprocess
import sys
import tempfile
import time

ROOT = pathlib.Path(__file__).resolve().parent.parent
HEAVY = {"torch", "torchvision"}
KINDS = (".json", ".csv", ".md")


def jdiff(a, b, path="", out=None, tol=1e-9):
    """Walk two JSON values; collect ('+', path) for entries only in b (new), ('-', path) only in a (removed), ('~', path) for changed values."""
    out = [] if out is None else out
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b), key=str):
            if k not in a:
                out.append(("+", f"{path}/{k}"))
            elif k not in b:
                out.append(("-", f"{path}/{k}"))
            else:
                jdiff(a[k], b[k], f"{path}/{k}", out, tol)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            out.append(("+" if len(b) > len(a) else "-", f"{path}[len {len(a)}->{len(b)}]"))
        else:
            for i, (x, y) in enumerate(zip(a, b)):
                jdiff(x, y, f"{path}[{i}]", out, tol)
    elif isinstance(a, float) or isinstance(b, float):
        try:
            same_num = (math.isnan(a) and math.isnan(b)) or abs(a - b) <= tol * max(1.0, abs(a), abs(b))
        except TypeError:
            same_num = False
        if not same_num:
            out.append(("~", path))
    elif a != b:
        out.append(("~", path))
    return out


def needs_torch(code_dir: pathlib.Path):
    mods = {p.stem: p for p in code_dir.glob("*.py")}
    graph = {}
    for n, p in mods.items():
        deps = set()
        for node in ast.parse(p.read_text(encoding="utf-8-sig")).body:
            if isinstance(node, ast.Import):
                deps |= {a.name.split(".")[0] for a in node.names}
            elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
                deps.add(node.module.split(".")[0])
        graph[n] = deps

    def heavy(m, seen=()):
        return m not in seen and (bool(graph[m] & HEAVY) or any(heavy(x, seen + (m,)) for x in graph[m] & set(mods)))
    return {n: heavy(n) for n in mods}


def snapshot(res: pathlib.Path):
    return {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in res.rglob("*") if p.is_file() and p.suffix in KINDS}


def main():
    args = sys.argv[1:]
    timeout = 300
    if "--timeout" in args:
        i = args.index("--timeout")
        timeout = int(args[i + 1])
        del args[i:i + 2]
    tmp = pathlib.Path(tempfile.mkdtemp(prefix="verify_repo_"))
    repo = tmp / "repo"
    shutil.copytree(ROOT, repo, ignore=shutil.ignore_patterns(".git", "__pycache__", "*.pt"))
    code, res = repo / "code", repo / "results"
    heavy = needs_torch(code)
    cands = args or sorted(p.name for p in code.glob("*.py") if p.name.startswith(("analyze", "analisis")))
    base = snapshot(res)
    rows, n_ok = [], 0
    for name in cands:
        if heavy.get(name[:-3], False):
            rows.append((name, "needs PyTorch (not run)", 0, 0, ""))
            continue
        t0 = time.time()
        try:
            r = subprocess.run([sys.executable, "-X", "utf8", name], cwd=code, capture_output=True, text=True, timeout=timeout, encoding="utf-8", errors="replace")
            status, tail = ("ran" if r.returncode == 0 else f"failed (exit {r.returncode})"), (r.stderr.strip().split("\n")[-1].replace(str(repo), "<repo>")[:200] if r.returncode else "")
        except subprocess.TimeoutExpired:
            status, tail = f"timeout ({timeout}s)", ""
        now = snapshot(res)
        written = [p for p, (b, m) in now.items() if p not in base or base[p][1] != m]
        diff = []
        for p in written:
            if p not in base:
                diff.append(f"new:{p.relative_to(res).as_posix()}")
            elif now[p][0] != base[p][0]:
                name_p = p.relative_to(res).as_posix()
                try:
                    d = jdiff(json.loads(base[p][0]), json.loads(now[p][0])) if p.suffix == ".json" else [("~", "(not JSON)")]
                except ValueError:
                    d = [("~", "(not JSON)")]
                if d:
                    cnt = {k: sum(1 for x in d if x[0] == k) for k in "+-~"}
                    diff.append(f"{name_p}: +{cnt['+']} new, -{cnt['-']} removed, ~{cnt['~']} changed")
        for p in written:                                   # restore, so that each script is judged on its own
            if p in base:
                p.write_bytes(base[p][0])
            else:
                p.unlink()
        base = snapshot(res)
        if status == "ran" and not diff:
            n_ok += 1
        rows.append((name, status + (f" in {time.time() - t0:.0f}s" if status == "ran" else ""), len(written), len(diff), tail or "; ".join(diff[:4])))
    print("| Script | Result | Files written | Differing from shipped | Note |\n|---|---|---|---|---|")
    for r in rows:
        print("| `{}` | {} | {} | {} | {} |".format(*r))
    ran = sum(1 for r in rows if r[1].startswith("ran"))
    print(f"\n{ran} of {len(rows)} scripts ran; {n_ok} ran and reproduced every file they write (JSON compared to 1e-9). Temporary copy: {tmp}")
    shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
