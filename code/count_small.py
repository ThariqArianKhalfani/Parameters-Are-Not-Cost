import sys
import torch
from models import build, deploy_params, count_params

LO, HI = 3000, 20000
def show(name, size, blocks=None):
    try:
        m = build(name, 3, 10, size, blocks)
    except Exception as e:
        return
    pt, pd = count_params(m), deploy_params(m)
    if LO <= pd <= HI:
        print(f"{name:11s} size={size!s:6s} blocks={blocks!s:14s} train={pt:6d} deploy={pd:6d}")

print("== resnettiny (w,2w,4w) blocks (1,1,1)")
for w in range(3, 16):
    show("resnettiny", w, (1, 1, 1))
print("== thriftyres T=15/30/45 h=5")
for T in (15, 30, 45):
    for f in range(8, 48):
        show("thriftyres", f, (T, 5))
print("== thrifty (lama) iters=15")
for f in range(8, 48):
    show("thrifty", f)
print("== ecn kind 5 / kind 6, skala 1/2 3/4 7/8")
for kind in (5, 6):
    for (n, d) in ((1, 2), (3, 4), (7, 8)):
        for c in range(4, 33):
            show("ecn", c, (kind, n, d))
print("== mbv3small width")
for i in range(0, 60):
    show("mbv3small", round(0.1 + 0.05 * i, 2))
print("== repnet")
for w in range(3, 20):
    show("repnet", w)
