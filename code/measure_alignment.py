# -*- coding: utf-8 -*-
"""Varredura de ALINHAMENTO de largura (XQ; README 30.48). RTX 5060 VAZIA (um unico processo). Mede o tempo de um passo de treino (CUDA graph, batch 256, 32x32, bf16, channels_last; mesmo Rig de
measure_mechanism) para: (a) ResNet-tiny com larguras (w, 2w, 4w), w = 12 a 28; (b) ResNet de tres estagios (16, 32, c3) com c3 de 48 a 80; (c) PLS-Net v1 com c3 de 48 a 80. Registra tambem parametros de
inferencia, MACs e volume de ativacao (mesmo metodo de analyze_mechanism_fit). Saida: results/mechanism_5060_align.json (idempotente; --force remede). Hipotese a testar: larguras multiplas de 8 ou 16 usam
kernels de tensor core mais rapidos, e a vantagem de velocidade do PLS-Net sobre o ResNet-tiny (larguras 19, 38, 76) e em grande parte esse efeito."""
from __future__ import annotations

import argparse
import json
import platform
import time

import torch

import analyze_mechanism_fit as amf
import measure_mechanism as mm
from common import RESULTS
from infer import macs
from models import ResNetTiny, deploy_params, to_deploy
from models_extra import PLSNet

WIDTHS = tuple(range(12, 29))
C3S = (48, 52, 56, 60, 62, 63, 64, 65, 66, 68, 72, 76, 80)


def configs():
    out = []
    for w in WIDTHS:
        out.append(("resnettiny", f"w{w}", (w, 2 * w, 4 * w), lambda w=w: ResNetTiny(3, 10, (w, 2 * w, 4 * w), (1, 1, 1))))
    for c3 in C3S:
        out.append(("resnet_16_32_c3", f"c3_{c3}", (16, 32, c3), lambda c3=c3: ResNetTiny(3, 10, (16, 32, c3), (1, 1, 1))))
    for c3 in C3S:
        out.append(("pls1_c3", f"c3_{c3}", (16, 32, c3), lambda c3=c3: PLSNet(3, 10, c=(16, 32, c3), stem="s1", share=3, n1=1, kind="basic")))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    out_path = RESULTS / "mechanism_5060_align.json"
    if out_path.exists() and not a.force:
        print(f"{out_path.name} sudah ada; lewati (gunakan --force)", flush=True)
        return
    dev = torch.device("cuda")
    torch.backends.cudnn.benchmark = True
    res = {"meta": {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "host": platform.node(), "inicio": time.strftime("%Y-%m-%d %H:%M:%S"), "bs": 256, "res": 32, "amp_bf16": True,
                    "channels_last": True}, "pontos": []}
    for fam, label, widths, ctor in configs():
        m = ctor()
        rig = None
        try:
            rig = mm.Rig(m, 256, 32, dev, True, True)
            rig.capture()
            ms, reps = rig.time_ms(30, 5)
            vol = amf.activation_volume(ctor, 32)[0]
            rec = {"familia": fam, "rotulo": label, "larguras": list(widths), "params": int(deploy_params(m)), "macs": int(macs(to_deploy(m), (3, 32, 32), "cpu")), "volume": float(vol), "ms_passo": ms,
                   "reps_ms": reps, "ms_por_Melem": ms / (vol / 1e6)}
            res["pontos"].append(rec)
            print(f"{fam:16s} {label:8s} larguras {widths} par {rec['params']:>8,d} vol {vol / 1e6:5.3f} M | passo {ms:6.2f} ms | {rec['ms_por_Melem']:6.2f} ms por M elementos", flush=True)
        except Exception as ex:  # noqa: BLE001
            res["pontos"].append({"familia": fam, "rotulo": label, "erro": f"{type(ex).__name__}: {str(ex)[:120]}"})
            print(f"{fam} {label}: GALAT {type(ex).__name__}: {str(ex)[:100]}", flush=True)
        finally:
            rig = None
            torch.cuda.empty_cache()
    res["meta"]["fim"] = time.strftime("%Y-%m-%d %H:%M:%S")
    out_path.write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    print("tersimpan", out_path, flush=True)


if __name__ == "__main__":
    main()
