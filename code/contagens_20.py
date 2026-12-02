# -*- coding: utf-8 -*-
"""Contagens unggul/seri/kalah de PLS-Net v2028 e v2002 contra cada um dos outros 11 modelos nos 20 datasets (Welch 95 %; README 30.140) e medias de acuracia por conjunto. Rodar em code/ depois de analyze_20.py. Saida: results/public/contagens_20.json"""
import contextlib, io, json, statistics as st
with contextlib.redirect_stdout(io.StringIO()):
    import analyze_20 as A
q, D, M, S = A.q, A.D, A.M, A.S
res = {}
for v in ("PLS-Net v2028", "PLS-Net v2002"):
    for m in M:
        if m == v: continue
        c = [0, 0, 0]; n1 = 0; dif = []
        for d in S:
            a, b = D[(d, v)]["accs"], D[(d, m)]["accs"]
            dif.append(st.mean(a) - st.mean(b))
            if len(a) < 2 or len(b) < 2:
                n1 += 1; continue
            lo, hi = q.welch(a, b)[1:3]
            c[0 if lo > 0 else (1 if hi < 0 else 2)] += 1
        res[f"{v}|{m}"] = {"unggul": c[0], "kalah": c[1], "seri": c[2], "n1": n1, "dif_media": st.mean(dif)}
        print(f"{v:14s} - {m:18s} unggul {c[0]:2d} | seri {c[2]:2d} | kalah {c[1]:2d} | n=1: {n1} | dif media {st.mean(dif):+.2f}")
json.dump(res, open("../results/public/contagens_20.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
# media de acuracia por modelo e por subconjunto
for m in M:
    allm = st.mean(D[(d, m)]["acc"] for d in S)
    print(f"media acc {m:18s} 20: {allm:.2f}  novos 11: {st.mean(D[(d, m)]['acc'] for d in S if d in A.NEWA + A.NEWB):.2f}  antigos 9: {st.mean(D[(d, m)]['acc'] for d in A.OLD):.2f}")
