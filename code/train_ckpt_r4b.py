# -*- coding: utf-8 -*-
"""R4b, Emenda 5 (README 30.190): treina os 11 modelos de bench_ort_v2.py no CIFAR-10 com a receita R0 (50 epocas, seed 0, as mesmas
configuracoes de rv_cfg) SALVANDO o checkpoint, para medir a perda de acuracia da quantizacao int8 (acc_int8_r4b.py).
Motivo: os runs R0 oficiais usam rv_cfg com save_ckpt=False, entao bench_ort.py nao encontra nenhum checkpoint (ckpt_for devolve None para os 11 modelos).
Saidas: results/ckpt/R4BCK_<tag>_cifar10_s0.pt, results/pilot/runs_R4BCK.jsonl (um run por modelo; runs ja gravados sao pulados), failures_R4BCK.jsonl.
Esses runs NAO entram em nenhuma analise de acuracia do artigo (sao so para a perda de quantizacao). Uso (em code/): python train_ckpt_r4b.py [--list]"""
from __future__ import annotations

import json
import sys
import time
import traceback

import run_experiments as RE
from common import RESULTS
from train import train_one

OUT = RESULTS / "pilot"
RUNS, FAIL = OUT / "runs_R4BCK.jsonl", OUT / "failures_R4BCK.jsonl"
TAGS = ("resnettiny", "repnet", "resnet8", "mbv3small", "mbv2", "shufflenetv2", "ghostnet", "pls2002", "pls2006", "pls2028", "ecn")
CK_DIR = RESULTS / "ckpt"


def ckpt_path(tag: str) -> str:
    return str(CK_DIR / f"R4BCK_{tag}_cifar10_s0.pt")


def configuracoes():
    out = []
    for tag in TAGS:
        model, size, blocks = RE.RV_MODELS[tag]
        out.append(RE.rv_cfg("R4BCK", "cifar10", tag, model, size, blocks, 0, 50, {"save_ckpt": True, "ckpt_path": ckpt_path(tag)}))
    return out


def baris(path):
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()] if path.exists() else []


def main() -> None:
    cfgs = configuracoes()
    if "--list" in sys.argv:
        from models import build, deploy_params
        from common import IN_CH, NUM_CLASSES
        print("jumlah", len(cfgs), "run_id unico", len({c.run_id for c in cfgs}))
        for c in cfgs:
            print(c.run_id, "| size", c.size, "blocks", c.blocks, "| deploy params", deploy_params(build(c.model, IN_CH["cifar10"], NUM_CLASSES["cifar10"], c.size, c.blocks)),
                  "| ep", c.epochs, "lr", c.lr, "wd", c.wd, "bs", c.bs, "ckpt", bool(c.save_ckpt))
        return
    OUT.mkdir(parents=True, exist_ok=True)
    done = {r["run_id"] for r in baris(RUNS)}
    for c in cfgs:
        if c.run_id in done:
            print("pulado (ja gravado):", c.run_id, flush=True)
            continue
        t0 = time.time()
        try:
            rec = train_one(c)
        except Exception as e:                                   # noqa: BLE001 - registra e segue; reexecutar o script repete so o que falta
            with open(FAIL, "a", encoding="utf-8") as f:
                f.write(json.dumps({"run_id": c.run_id, "erro": f"{type(e).__name__}: {e}", "traceback": traceback.format_exc()[-1500:], "hora": time.strftime("%Y-%m-%d %H:%M:%S")}, ensure_ascii=False) + "\n")
            print("FALHA", c.run_id, type(e).__name__, str(e)[:200], flush=True)
            continue
        with open(RUNS, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"{c.run_id}: val {rec['val_acc']:.2f} teste {rec['test_acc']:.2f} {rec['train_time_s']:.0f}s (total {time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
