# -*- coding: utf-8 -*-
"""R4b, Emenda 5 (README 30.190): perda de acuracia int8 no CIFAR-10 para os checkpoints de train_ckpt_r4b.py.
Usa as MESMAS funcoes de bench_ort_v3.py (v3: README 30.191) (exportacao ONNX opset 17 do modelo to_deploy, quantizacao estatica QDQ, por canal, QUInt8/QInt8,
500 imagens de calibracao do conjunto de TREINO com benih 20261209, acuracia no teste de 10.000 imagens, batch 1). Nada e treinado aqui.
Confere tambem a acuracia fp32 do ONNX contra o test_acc registrado no run de treino (deve coincidir ate ~0,1 ponto; se nao, o pipeline esta errado).
Saida: results/public/acc_int8_r4b.json. Uso (em code/): python acc_int8_r4b.py"""
from __future__ import annotations

import json
import sys
import time

sys.argv = [sys.argv[0]]                                     # bench_ort_v2 le --smoke de sys.argv; aqui nunca
import torch  # noqa: E402

import bench_ort_v3 as B  # noqa: E402
import train_ckpt_r4b as T  # noqa: E402
from infer import load_ckpt  # noqa: E402
from models import to_deploy  # noqa: E402

OUT = B.RESULTS / "public" / "acc_int8_r4b.json"


def main() -> None:
    B.OUT_DIR.mkdir(parents=True, exist_ok=True)
    cal, xte, yte = B.calib_and_test()
    treino = {r["run_id"]: r for r in T.baris(T.RUNS)}
    res = {"inicio": time.strftime("%Y-%m-%d %H:%M:%S"), "n_teste": int(len(yte)), "n_calibracao": int(len(cal)), "modelos": {}}
    for c in T.configuracoes():
        tag = c.tag.rsplit("_E50", 1)[0]
        r = treino.get(c.run_id)
        if r is None:
            res["modelos"][tag] = {"erro": "run de treino ausente em runs_R4BCK.jsonl"}
            print(f"{tag:14s} SEM checkpoint (run de treino ausente)", flush=True)
            continue
        try:
            m, _, _ = load_ckpt(T.ckpt_path(tag), torch.device("cpu"))
            mt = B.exportable(to_deploy(m).eval())          # v3.1 (README 30.192): o ECN precisa do invólucro estático (a 1a execução falhou só no ECN com onnxscript ausente)
            tp = B.OUT_DIR / f"{tag}_trained_fp32.onnx"
            try:
                torch.onnx.export(mt, torch.randn(1, 3, 32, 32), str(tp), opset_version=17, input_names=["x"], output_names=["y"], dynamo=False)
            except TypeError:
                torch.onnx.export(mt, torch.randn(1, 3, 32, 32), str(tp), opset_version=17, input_names=["x"], output_names=["y"])
            tq = B.quantize(tp, cal)
            a32, a8 = B.acc_onnx(tp, xte, yte), B.acc_onnx(tq, xte, yte)
            res["modelos"][tag] = {"acc_treino_registrada": r["test_acc"], "acc_onnx_fp32": a32, "acc_onnx_int8": a8, "perda_int8": a32 - a8, "dif_fp32_onnx_vs_treino": a32 - r["test_acc"],
                                   "params_deploy": r["params_deploy"]}
            print(f"{tag:14s} treino {r['test_acc']:.2f} | onnx fp32 {a32:.2f} | int8 {a8:.2f} | perda int8 {a32 - a8:+.2f}", flush=True)
        except Exception as e:                               # noqa: BLE001
            res["modelos"][tag] = {"erro": f"{type(e).__name__}: {e}"}
            print(f"{tag:14s} FALHA {type(e).__name__}: {str(e)[:200]}", flush=True)
    res["fim"] = time.strftime("%Y-%m-%d %H:%M:%S")
    OUT.write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    print("gravado", OUT)


if __name__ == "__main__":
    main()
