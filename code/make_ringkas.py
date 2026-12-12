# -*- coding: utf-8 -*-
"""Monta a versao condensada do manuscrito (README 30.158; v3.0 README 30.192): texto principal de docs/_ringkas_main_en.md (<= 20 paginas) + apendices A a F gerados do manuscrito completo v1.6 (docs/08_MANUSKRIP_JURNAL_EN.md; nada
e redigitado). Tabelas/figuras usadas no texto principal saem dos apendices; renumera tabelas e figuras (principal 1.., apendice A1..), secoes (3.x -> A.x; 4.x -> B.x a E.x; 5 -> E.7) e citacoes (ordem de aparicao),
com verificacoes. Saida: docs/09_NASKAH_RINGKAS_EN.md. Uso (em code/): python make_ringkas.py"""
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
import os
PREVIEW = bool(os.environ.get("RINGKAS_PREVIEW"))          # ensaio: usa docs/_preview_full_v1.6.md, escreve docs/_preview_ringkas_v3.0.md e aceita marcadores R4b pendentes
FULL = (ROOT / "docs" / ("_preview_full_v1.6.md" if PREVIEW else "08_MANUSKRIP_JURNAL_EN.md")).read_text(encoding="utf-8")
MAIN = (ROOT / "docs" / "_ringkas_main_en.md").read_text(encoding="utf-8")
if PREVIEW:
    MAIN = MAIN.replace("{{R4B_ABS}}", "[R4b pending.]").replace("{{R4B_MAIN}}", "[R4b pending.]")
OUT = ROOT / "docs" / ("_preview_ringkas_v3.0.md" if PREVIEW else "09_NASKAH_RINGKAS_EN.md")
assert re.search(r"draft v1\.\d+", FULL), "manuscrito completo sem linha STATUS de versao"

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


MOVED_T = {"1", "2", "3", "4", "18", "46"}                   # v2.3: a tabela 45 (ranking de cinco eixos) fica no apendice; v3.0: a tabela 38 (receita final) vai para o apendice
MOVED_F = {"1", "3", "14", "15", "16"}                  # v2.3: a figura 9 (tamanhos de modelo) fica no apendice; v3.0: a figura 10 (receita final) vai para o apendice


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


import make_revision_tables as MT

_met, _tot = MT.score_total()
SCORE_TXT = f"{_met} of {_tot}"          # pontuacao da major revision (Tabela 65), dos mesmos dados

LIMS = "**The limits of the main-text findings, in one place.** ECN is the most accurate network on more datasets than PLS-Net (11 against five for v2028, and at every model size tested; Sections 4.17, 4.18 and 4.23), and the mean advantage of v2028 over ECN is small, depends on two datasets (RetinaMNIST and Oxford-IIIT Pets; without them it is −0.17 points) and is not statistically significant (+0.27 points, p = 0.71; Section 4.24); it is +0.73 points on the eleven datasets that took no part in design (p = 0.41) and −0.30 points on the nine design datasets, where ECN is significantly more accurate (p = 0.016; Section 4.27), and it is −0.02 points after equal tuning of all models (Holm p = 0.59; Section 4.28); trained for 200 epochs PLS-Net is not significantly more accurate than ECN trained for 50 (Section 4.32); at about 10 k parameters ECN is 7.5 points more accurate than ResNet-tiny (Sections 4.1 to 4.8). PLS-Net is not faster than dense networks at inference, nor per training step (0.95 to 0.98 of the step time of ResNet-tiny on an idle GPU, with 1.49 times its peak memory; Section 4.29), and at 64×64 with the same stem on both its speed advantage over dense networks disappears (0.88 to 0.89; Section 4.30), v2028 needs 2.29 times the training time of ResNet-8 (v2006 1.80 times; these are the two losses that survive Holm's correction), and most of the speed advantage over dense networks comes from channel alignment and needs a GPU with tensor cores (on the GTX 1650 it disappears, ratio 1.00, while v1 remains 11.7 times faster than ECN and 1.57 points less accurate; Sections 4.12 and 4.20). v2002 is less accurate than ECN (−0.69 points, p = 0.014). Two rules fixed in advance failed: a PLS-Net design leads the mean rank on five axes (v2002: 3.23 against 4.00 for ResNet-8, margin 0.77; Table 45) but not on four axes without memory (margin −0.125), and no variant dominates more than one other network on seven axes (Section 4.23). The final recipe lowers the accuracy of small networks (5 k to 128 k parameters on CIFAR, and on Tiny-ImageNet) and remains below ECN trained with the same recipe (one seed), and automatic tuning with Optuna did not improve v2028 on new seeds (−0.16 points, 95 % CI −0.60 to 0.29; Sections 4.6 to 4.8, 4.19 and 4.25). PLS-Net was designed after the first results and is exploratory; images are 28×28 or 32×32 apart from one pilot at 64×64, and there is no ImageNet-scale or edge-device test (the int8 tests of Section 4.33 are on one laptop CPU); cost was measured on two consumer GPUs and two CPUs; ECN is our reconstruction, tuned with 10 trials against 15 for the others; most cells have three seeds (one for ECN on four datasets) and only the training seed varies (the data split was varied on CIFAR-10 only and added little; Section 4.31), so the intervals understate the total variance [54]; the tests across datasets are post hoc; and the baselines were compared under one recipe and, in Section 4.28, after an equal tuning on CIFAR-10 only, with one seed per trial, without per-dataset tuning. Of the 120 predictions scored in the later stages of the project, 54 were met (Section 4.26), and of the predictions of the major-revision stage " + SCORE_TXT + " were met (Section 4.34). The table of claims below lists every claim with its evidence and status, including those that are not supported."

PLAN = [("A", "Extended protocol and related work", ["3.1", "3.2", "3.3", "3.4", "3.5", "2"]),
        ("B", "Cost of tiny networks and its mechanism", ["4.1", "4.2", "4.3", "4.4", "4.5"]),
        ("C", "Training recipe, reproduction, replication and negative results", ["4.6", "4.7", "4.8", "4.9"]),
        ("D", "PLS-Net: development, controls and extensions", ["4.10", "4.11", "4.12", "4.13", "4.14", "4.15", "4.16", "4.17", "4.18", "4.19", "4.20", "4.21"]),
        ("E", "Twenty datasets, significance tests, tuning, predictions and full discussion", ["4.22", "4.23", "4.24", "4.25", "4.26", "5"]),
        ("F", "Major-revision stage: confirmation, equal tuning, implementation, resolution, variance, long training and inference", ["4.27", "4.28", "4.29", "4.30", "4.31", "4.32", "4.33", "4.34"])]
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
        if key == "5":          # v2.4: limites da secao principal (movidos do corpo) ficam aqui, na numeracao do manuscrito completo
            if "**Contributions.**" in body:          # v1.5 do manuscrito completo: a lista de contribuicoes (8 itens) abre a Secao 5; no condensado as contribuicoes (4) ficam na Secao 5 do corpo, entao aqui sai
                a, b = body.index("**Contributions.**"), body.index("**Summary of the evidence.**")
                assert a < b
                body = body[:a] + body[b:]
            body = LIMS + chr(10) * 2 + body
        if key == "4.11":
            body = body.replace("(contribution 1; rule K4)", "(rule K4)").replace("(contribution 5; rules K1 and K2)", "(rules K1 and K2)")
        app.append(f"### {letter}.{n}. {TITLES.get(key, title[key])}\n\n{body}")
APP = "\n\n".join(app)
assert "contribution " not in APP.replace("contributions", ""), re.findall(r".{60}contribution \d.{30}", APP)

# ------------------------------------------------------------------ numeracao de tabelas, figuras e secoes
TMAIN = {"POS": "1", "1": "2", "2": "3", "3": "3", "4": "4", "18": "5", "46": "6", "SUR": "7"}
FMAIN = {"AR": "1", "1": "2", "3": "3", "15": "4", "14": "5", "16": "6"}
NT_MAIN, NF_MAIN = 7, 6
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


def param_short():
    """v2.3: so a parte favoravel da frase sobre tamanhos (a figura e o resto ficam no apendice D.9), calculada do MESMO CSV e com as mesmas verificacoes de param_txt()."""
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
    dense = lambda lo, hi: at("rt", "acc", lo, hi) + at("rp", "acc", lo, hi)
    gaps = {c: (at("pls", "acc", lo, hi)[0] - max(dense(lo, hi)), at("pls", "acc", lo, hi)[0] - min(dense(lo, hi))) for c, lo, hi in cls}
    assert all(gaps[c][0] > 0 for c in ("10 k", "15 k", "117 k")), gaps                    # mais acurado que os dois densos nesses tres tamanhos
    tr = [at("ecn", "min", lo, hi)[0] / at("pls", "min", lo, hi)[0] for _, lo, hi in cls]
    pls_t, dense_t = [at("pls", "min", lo, hi)[0] for _, lo, hi in cls], [max(at("rt", "min", lo, hi) + at("rp", "min", lo, hi)) for _, lo, hi in cls]
    assert all(a <= 1.3 * b for a, b in zip(pls_t, dense_t)), (pls_t, dense_t)             # "about their training time"
    f1 = lambda x: f"{x:.1f}"
    lo_g = min(gaps[c][0] for c in ("10 k", "15 k", "117 k"))
    hi_g = max(gaps[c][1] for c in ("10 k", "15 k", "117 k"))
    return (f"At 10 k, 15 k and 117 k parameters the best PLS-Net variant is {f1(lo_g)} to {f1(hi_g)} points more accurate than ResNet-tiny and RepNet (means of three seeds) at about their training time, "
            f"and at the four sizes tested its training time is {f1(min(tr))} to {f1(max(tr))} times shorter than that of ECN (indicative at 5 k to 15 k; Appendices {{{{S:4.17}}}} and {{{{S:4.18}}}}).")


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
m_txt = m_txt.replace("{{PARAM_SHORT}}", param_short())
for n in ("14",):
    fl = [ln for ln in lines if ln.startswith(f"![Fig. {n}.")]
    assert len(fl) == 1, n
    m_txt = m_txt.replace("{{FIG:%s}}" % n, fix_sec(fl[0].replace(f"![Fig. {n}.", "![Fig. {{F:%s}}." % n, 1)) + "{w=5.4}")


def ph(m):
    kind, key = m.group(1), m.group(2)
    src = {"T": tmap, "F": fmap, "S": SMAP}[kind]
    assert key in src, (kind, key)
    return src[key]


m_txt = re.sub(r"\{\{([TFS]):([^}]+)\}\}", ph, m_txt)
head, tail = m_txt.split("{{DECLARATIONS}}")
assert tail.strip() == "{{REFERENCES}}"
decl_txt = remap(decl, "Sections?", None, smap_all, item_re=r"\d+(?:\.\d+)?").replace("`build_full_v16.py`).", "`build_full_v16.py`) and the script that assembles this condensed version.")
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
secs = set(re.findall(r"^### ([A-F]\.\d+|\d\.\d+)\.", whole, flags=re.M)) | {"1", "2", "3", "4", "5", "6"}
usados = set()
for m in re.finditer(rf"\b(?:Sections?|Appendix|Appendices)\s+((?:[A-F]\.\d+|\d(?:\.\d+)?|[A-F])(?:{SEP}(?:[A-F]\.\d+|\d(?:\.\d+)?|[A-F](?![a-z])))*)", whole):
    usados.update(x for x in re.findall(r"[A-F]\.\d+|\d(?:\.\d+)?", m.group(1)))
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
