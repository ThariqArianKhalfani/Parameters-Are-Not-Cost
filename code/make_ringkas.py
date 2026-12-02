# -*- coding: utf-8 -*-
"""Monta a versao condensada do manuscrito (README 30.158): texto principal de docs/_ringkas_main_en.md (<= 20 paginas) + apendices A a E gerados do manuscrito completo v1.4 (docs/08_MANUSKRIP_JURNAL_EN.md; nada
e redigitado). Tabelas/figuras usadas no texto principal saem dos apendices; renumera tabelas e figuras (principal 1.., apendice A1..), secoes (3.x -> A.x; 4.x -> B.x a E.x; 5 -> E.7) e citacoes (ordem de aparicao),
com verificacoes. Saida: docs/09_NASKAH_RINGKAS_EN.md. Uso (em code/): python make_ringkas.py"""
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FULL = (ROOT / "docs" / "08_MANUSKRIP_JURNAL_EN.md").read_text(encoding="utf-8")
MAIN = (ROOT / "docs" / "_ringkas_main_en.md").read_text(encoding="utf-8")
OUT = ROOT / "docs" / "09_NASKAH_RINGKAS_EN.md"
assert "draft v1.4" in FULL

# ------------------------------------------------------------------ separar o manuscrito completo em secoes
lines = FULL.split("\n")
heads = [(i, ln) for i, ln in enumerate(lines) if re.match(r"^#{2,3} ", ln)]
sec = {}
title = {}
for k, (i, ln) in enumerate(heads):
    j = heads[k + 1][0] if k + 1 < len(heads) else len(lines)
    m = re.match(r"^#{2,3} (\d+(?:\.\d+)?)\.? (.*)$", ln)
    key = m.group(1) if m else ln.lstrip("# ")
    sec[key] = "\n".join(lines[i + 1:j]).strip("\n")
    title[key] = m.group(2) if m else key
refs_list = sec["References"]
decl = sec["Declarations"]


def table_block(n):
    idx = [i for i, ln in enumerate(lines) if ln.startswith(f"Table {n}. ")]
    assert len(idx) == 1, n
    a = idx[0]
    b = a + 1
    while lines[b].strip() == "":
        b += 1
    c = b
    while c < len(lines) and lines[c].startswith("|"):
        c += 1
    assert c > b + 2, n
    return lines[a], "\n".join(lines[b:c])


MOVED_T = {"1", "2", "3", "4", "18", "38", "45", "46"}
MOVED_F = {"1", "3", "6", "9", "10", "14", "15", "16"}


def strip_moved(body):
    L = body.split("\n")
    out, i = [], 0
    while i < len(L):
        m = re.match(r"^Table (\d+)\. ", L[i])
        if m and m.group(1) in MOVED_T:
            i += 1
            while i < len(L) and L[i].strip() == "":
                i += 1
            while i < len(L) and L[i].startswith("|"):
                i += 1
            continue
        m = re.match(r"^!\[Fig\. (\d+)\.", L[i])
        if m and m.group(1) in MOVED_F:
            i += 1
            continue
        out.append(L[i])
        i += 1
    return re.sub(r"\n{3,}", "\n\n", "\n".join(out)).strip("\n")


PLAN = [("A", "Extended protocol and related work", ["3.1", "3.2", "3.3", "3.4", "3.5", "2"]),
        ("B", "Cost of tiny networks and its mechanism", ["4.1", "4.2", "4.3", "4.4", "4.5"]),
        ("C", "Training recipe, reproduction, replication and negative results", ["4.6", "4.7", "4.8", "4.9"]),
        ("D", "PLS-Net: development, controls and extensions", ["4.10", "4.11", "4.12", "4.13", "4.14", "4.15", "4.16", "4.17", "4.18", "4.19", "4.20", "4.21"]),
        ("E", "Twenty datasets, significance tests, tuning, predictions and full discussion", ["4.22", "4.23", "4.24", "4.25", "4.26", "5"])]
SMAP = {}
for letter, _, keys in PLAN:
    for n, key in enumerate(keys, 1):
        if key != "2":
            SMAP[key] = f"{letter}.{n}"
TITLES = {"2": "Extended related work", "5": "Full discussion and limitations"}
app = []
for letter, name, keys in PLAN:
    app.append(f"## Appendix {letter}. {name}")
    if letter == "A":
        app.append("The appendices contain the complete protocol, all results and all tables and figures of the study; the main text summarises them. Numbers of sections, tables and figures with a letter refer to the appendices.")
    for n, key in enumerate(keys, 1):
        body = strip_moved(sec[key])
        if key == "4.11":
            body = body.replace("(contribution 1; rule K4)", "(rule K4)").replace("(contribution 5; rules K1 and K2)", "(rules K1 and K2)")
        app.append(f"### {letter}.{n}. {TITLES.get(key, title[key])}\n\n{body}")
APP = "\n\n".join(app)
assert "contribution " not in APP.replace("contributions", ""), re.findall(r".{60}contribution \d.{30}", APP)

# ------------------------------------------------------------------ numeracao de tabelas, figuras e secoes
TMAIN = {"1": "1", "2": "2", "3": "2", "4": "3", "18": "4", "46": "5", "SEL": "6", "45": "7", "38": "8", "CL": "9"}
FMAIN = {"AR": "1", "1": "2", "3": "3", "6": "4", "9": "5", "15": "6", "14": "7", "16": "8", "10": "9"}
NT_MAIN, NF_MAIN = 9, 9
tmap, fmap = dict(TMAIN), dict(FMAIN)
for n, m in enumerate([x for x in re.findall(r"^Table (\d+)\. ", APP, flags=re.M)], 1):
    assert m not in tmap, m
    tmap[m] = f"A{n}"
for n, m in enumerate([x for x in re.findall(r"^!\[Fig\. (\d+)\.", APP, flags=re.M)], 1):
    assert m not in fmap, m
    fmap[m] = f"A{n}"
SEP = r"(?:\s*,\s*(?:and\s+)?|\s+and\s+|\s+to\s+|\s*–\s*)"


def remap(text, word, items, mapping, item_re=r"\d+"):
    item_re = rf"(?:{item_re})(?!\d|,\d{{3}})"          # "Section 4.23, 133,272 parameters": numero com separador de milhar nao e item da lista
    pat = re.compile(rf"\b({word})(\s+)({item_re}(?:{SEP}{item_re})*)")

    def f(m):
        def one(k):
            x = k.group(0)
            assert x in mapping, (word, x, m.group(0))
            return mapping[x]
        return m.group(1) + m.group(2) + re.sub(item_re, one, m.group(3))
    return pat.sub(f, text)


smap_all = {**SMAP, "2": "A.6"}          # "Section 2" dentro dos apendices = o trabalho relacionado completo (A.6)
APP = remap(APP, "Tables?", None, tmap)
APP = remap(APP, r"Figs?\.", None, fmap)
APP = remap(APP, "Sections?", None, smap_all, item_re=r"\d+(?:\.\d+)?")
APP = APP.replace("Tables 2 and 2", "Table 2")

# ------------------------------------------------------------------ texto principal
m_txt = MAIN


def fix_sec(t):
    """Blocos copiados do manuscrito completo para o texto principal: as referencias a secoes (ex.: 'Section 4.21' em uma linha de tabela) passam para a numeracao dos apendices."""
    return remap(t, "Sections?", None, smap_all, item_re=r"\d+(?:\.\d+)?")


for n in ("1", "4", "18", "46"):
    m_txt = m_txt.replace("{{ROWS:%s}}" % n, fix_sec(table_block(n)[1]))


def param_txt():
    """Frase sobre o PLS-Net em varios tamanhos, calculada de results/figures_pls/en/fig1_parametros_5sumbu.csv (os mesmos dados da Figura 9 do manuscrito completo)."""
    import csv
    rows = list(csv.reader(open(ROOT / "results" / "figures_pls" / "en" / "fig1_parametros_5sumbu.csv", encoding="utf-8")))[1:]
    D = {}
    for ser, key, par, val in rows:
        D.setdefault((ser, key), []).append((int(float(par)), float(val)))

    def at(ser, key, lo, hi):
        v = [x for p_, x in D[(ser, key)] if lo <= p_ < hi]
        assert v, (ser, key, lo, hi)
        return v
    cls = [("5 k", 0, 6500), ("10 k", 9000, 12000), ("15 k", 12000, 20000), ("117 k", 100000, 200000)]
    f1 = lambda x: f"{x:.1f}"
    gap_dense = {c: (at("pls", "acc", lo, hi)[0] - max(at("rt", "acc", lo, hi) + at("rp", "acc", lo, hi)), at("pls", "acc", lo, hi)[0] - min(at("rt", "acc", lo, hi) + at("rp", "acc", lo, hi))) for c, lo, hi in cls}
    gap_ecn = {c: at("ecn", "acc", lo, hi)[0] - at("pls", "acc", lo, hi)[0] for c, lo, hi in cls}
    tr = [at("ecn", "min", lo, hi)[0] / at("pls", "min", lo, hi)[0] for _, lo, hi in cls]
    pls_t, dense_t = [at("pls", "min", lo, hi)[0] for _, lo, hi in cls], [max(at("rt", "min", lo, hi) + at("rp", "min", lo, hi)) for _, lo, hi in cls]
    assert all(a <= 1.3 * b for a, b in zip(pls_t, dense_t)), (pls_t, dense_t)
    gpu_p = [x for _, x in D[("pls", "gpu")]]
    gpu_d = [x for k in ("rt", "rp") for _, x in D[(k, "gpu")]]
    assert min(gpu_p) > max(gpu_d) * 0.9 and sum(gpu_p) / len(gpu_p) > sum(gpu_d) / len(gpu_d)
    assert all(gap_dense[c][0] > 0 for c in ("10 k", "15 k", "117 k")) and abs(gap_dense["5 k"][0]) < 1.0 and all(g > 0 for g in gap_ecn.values())
    return (f"Fig. {{{{F:9}}}} follows the best PLS-Net variant at four sizes (Appendices {{{{S:4.17}}}} and {{{{S:4.18}}}}). Its training time is about that of the dense networks at every size, and {f1(min(tr))} to {f1(max(tr))} times shorter than that of ECN (ECN times at 5 k to 15 k come from an earlier state of the machine and are indicative). "
            f"It is more accurate than ResNet-tiny and RepNet from 10 k parameters upwards, by {f1(gap_dense['10 k'][0])} to {f1(gap_dense['10 k'][1])} points at 10 k, {f1(gap_dense['15 k'][0])} to {f1(gap_dense['15 k'][1])} at 15 k and {f1(gap_dense['117 k'][0])} to {f1(gap_dense['117 k'][1])} at 117 k; at 5 k the three are within {f1(gap_dense['5 k'][1])} point of one another (means of three seeds; the 5 k difference is within noise). "
            f"ECN is more accurate than PLS-Net at every size, by {f1(gap_ecn['5 k'])}, {f1(gap_ecn['10 k'])}, {f1(gap_ecn['15 k'])} and {f1(gap_ecn['117 k'])} points, and PLS-Net has higher inference latency than the dense networks, so its niche is cheap training at a given accuracy and not the highest accuracy or the fastest inference.")


def sel_table():
    """Tabela por dataset com 6 modelos, montada das Tabelas 42 e 43 do manuscrito completo (celulas copiadas, sem redigitar)."""
    def parse(n):
        rows = [[c.strip() for c in ln.strip().strip("|").split("|")] for ln in table_block(n)[1].split(chr(10))]
        return rows[0], {r[0]: r for r in rows[2:]}
    h42, b42 = parse("42")
    h43, b43 = parse("43")
    cols = [(h42, b42, "PLS-Net v2028"), (h42, b42, "PLS-Net v2002"), (h43, b43, "ResNet-8"), (h42, b42, "ResNet-tiny"), (h42, b42, "RepNet"), (h43, b43, "ECN")]
    out = ["| Dataset | " + " | ".join(c[2] for c in cols) + " |", "|" + "---|" * 7]
    for d in b42:
        out.append(f"| {d} | " + " | ".join(c[1][d][c[0].index(c[2])] for c in cols) + " |")
    return chr(10).join(out)


m_txt = m_txt.replace("{{ROWS:SEL}}", fix_sec(sel_table()))
m_txt = m_txt.replace("{{PARAM_TXT}}", param_txt())
for n in ("38", "45"):
    capn, rowsn = table_block(n)
    m_txt = m_txt.replace("{{TAB:%s}}" % n, fix_sec(capn.replace(f"Table {n}.", "Table {{T:%s}}." % n, 1)) + chr(10) * 2 + fix_sec(rowsn))
for n in ("14", "10", "9"):
    fl = [ln for ln in lines if ln.startswith(f"![Fig. {n}.")]
    assert len(fl) == 1, n
    m_txt = m_txt.replace("{{FIG:%s}}" % n, fix_sec(fl[0].replace(f"![Fig. {n}.", "![Fig. {{F:%s}}." % n, 1)))


def ph(m):
    kind, key = m.group(1), m.group(2)
    src = {"T": tmap, "F": fmap, "S": SMAP}[kind]
    assert key in src, (kind, key)
    return src[key]


m_txt = re.sub(r"\{\{([TFS]):([^}]+)\}\}", ph, m_txt)
head, tail = m_txt.split("{{DECLARATIONS}}")
assert tail.strip() == "{{REFERENCES}}"
decl_txt = remap(decl, "Sections?", None, smap_all, item_re=r"\d+(?:\.\d+)?").replace("those of Sections E.3 and E.4.", "those of Sections E.3 and E.4 and the script that assembles this condensed version.")
DOC_BODY = [head.rstrip(), "## Declarations\n\n" + decl_txt.strip(), "@@REFS@@", "\\pagebreak", APP]

# ------------------------------------------------------------------ citacoes em ordem de aparicao
whole = "\n\n".join(DOC_BODY)
refs = {int(m.group(1)): m.group(2) for m in re.finditer(r"^\[(\d+)\] (.*)$", refs_list, flags=re.M)}
CIT = re.compile(r"\[(\d+(?:\s*[,–-]\s*\d+)*)\]")


def expand(s):
    out = []
    for part in s.split(","):
        part = part.strip()
        if re.search(r"[–-]", part):
            a, b = (int(x) for x in re.split(r"\s*[–-]\s*", part))
            out += list(range(a, b + 1))
        else:
            out.append(int(part))
    return out


order = []
for m in CIT.finditer(whole):
    for x in expand(m.group(1)):
        assert x in refs, (x, m.group(0))
        if x not in order:
            order.append(x)
missing = sorted(set(refs) - set(order))
assert not missing, f"referencias sem citacao: {missing}"
new = {old: i + 1 for i, old in enumerate(order)}


def fmt(nums):
    nums = sorted(set(nums))
    parts, i = [], 0
    while i < len(nums):
        j = i
        while j + 1 < len(nums) and nums[j + 1] == nums[j] + 1:
            j += 1
        parts += [f"{nums[i]}–{nums[j]}"] if j - i >= 2 else [str(x) for x in nums[i:j + 1]]
        i = j + 1
    return "[" + ",".join(parts) + "]"


whole = CIT.sub(lambda m: fmt([new[x] for x in expand(m.group(1))]), whole)
ref_block = "## References\n\n" + "\n".join(f"[{new[o]}] {refs[o]}" for o in order)
whole = whole.replace("@@REFS@@", ref_block)

# ------------------------------------------------------------------ verificacoes
assert "{{" not in whole and "@@" not in whole
caps_t = re.findall(r"^Table ((?:A)?\d+)\. ", whole, flags=re.M)
caps_f = re.findall(r"^!\[Fig\. ((?:A)?\d+)\.", whole, flags=re.M)
main_t = [c for c in caps_t if not c.startswith("A")]
main_f = [c for c in caps_f if not c.startswith("A")]
assert main_t == [str(i) for i in range(1, NT_MAIN + 1)], main_t
assert main_f == [str(i) for i in range(1, NF_MAIN + 1)], main_f
assert [c for c in caps_t if c.startswith("A")] == [f"A{i}" for i in range(1, len(caps_t) - NT_MAIN + 1)]
assert [c for c in caps_f if c.startswith("A")] == [f"A{i}" for i in range(1, len(caps_f) - NF_MAIN + 1)]
ITEM = r"A?\d+(?!\d|,\d{3})"
for word, caps in (("Tables?", caps_t), (r"Figs?\.", caps_f)):
    pat = re.compile(rf"\b{word}\s+({ITEM}(?:{SEP}{ITEM})*)")
    used = {x for m in pat.finditer(whole) for x in re.findall(ITEM, m.group(1))}
    assert used <= set(caps), (word, sorted(used - set(caps)))
    sem = [c for c in caps if len([m for m in pat.finditer(whole) if c in re.findall(ITEM, m.group(1))]) < (2 if word == "Tables?" else 1)]
    print(f"{word}: {len(caps)} legendas; sem referencia no texto: {sem}")
secs = set(re.findall(r"^### ([A-E]\.\d+|\d\.\d+)\.", whole, flags=re.M)) | {"1", "2", "3", "4", "5", "6"}
usados = set()
for m in re.finditer(rf"\b(?:Sections?|Appendix|Appendices)\s+((?:[A-E]\.\d+|\d(?:\.\d+)?|[A-E])(?:{SEP}(?:[A-E]\.\d+|\d(?:\.\d+)?|[A-E](?![a-z])))*)", whole):
    usados.update(x for x in re.findall(r"[A-E]\.\d+|\d(?:\.\d+)?", m.group(1)))
assert usados <= secs, sorted(usados - secs)
cited = {x for m in CIT.finditer(whole.split("## References")[0] + whole.split("\\pagebreak")[1]) for x in expand(m.group(1))}
assert cited == set(range(1, len(refs) + 1)), sorted(set(range(1, len(refs) + 1)) ^ cited)
OUT.write_text(whole + "\n", encoding="utf-8")
body_main = whole.split("## Declarations")[0]
abstract = [l for l in whole.split("\n") if l.startswith("ABSTRACT:")][0][10:]
high = [l[2:] for l in whole.split("HIGHLIGHTS:")[1].split("## 1.")[0].split("\n") if l.startswith("- ")]
print(f"palavras: resumo {len(abstract.split())} | texto principal {len(body_main.split())} | apendices {len(whole.split(chr(92) + 'pagebreak')[1].split())}")
print("destaques (caracteres):", [len(h) for h in high])
print("tabelas apendice:", len(caps_t) - NT_MAIN, "| figuras apendice:", len(caps_f) - NF_MAIN, "| referencias:", len(refs))

# controle de ancoragem: todo numero do texto principal precisa existir no manuscrito completo
plain = re.sub(r"\{\{[^}]+\}\}", " ", MAIN)
plain = re.sub(r"\[\d+(?:\s*[,–-]\s*\d+)*\]", " ", plain)
plain = re.sub(r"(Sections?|Appendix|Appendices|Table|Fig\.)\s+[A-E]?\d+(\.\d+)?", " ", plain)
nums = sorted(set(re.findall(r"(?<![\w.])\d+(?:,\d{3})*(?:\.\d+)?", plain)))
fora = [n for n in nums if n not in FULL]
print("numeros no texto principal:", len(nums), "| nao encontrados no manuscrito completo:", fora)
