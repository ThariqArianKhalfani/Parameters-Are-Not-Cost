# -*- coding: utf-8 -*-
"""REVISAO R4b (README 30.173, Emenda 3; desenho em docs/11_RANCANGAN_MAJOR_REVISION.md secao 5): latencia de inferencia em CPU com ONNX Runtime, fp32 e int8 (quantizacao estatica QDQ), batch 1, 32x32 (CIFAR-10).
Modelos (11): ResNet-tiny, RepNet, ResNet-8, MobileNetV3-small, MobileNetV2, ShuffleNetV2, GhostNet, PLS-Net v2002, v2006, v2028 e ECN, nos tamanhos de CIFAR-10 do estudo (xt_size / tamanho fixo), apos to_deploy
(RepNet fundida; PLS-Net com as 3 iteracoes do bloco compartilhado desdobradas). Latencia: mediana e p95 de 300 repeticoes apos 50 de aquecimento, com 1 e 4 threads intra-op; pesos aleatorios (latencia nao depende dos pesos).
Acuracia int8: so para modelos com checkpoint treinado de CIFAR-10 (50 epocas, R0, seed 0) disponivel em results/ckpt; 500 imagens de calibracao do conjunto de TREINO (benih 20261209); acuracia no conjunto de teste (10.000)
em fp32 (onnx) e int8, e diferenca. Pacotes onnx e onnxruntime em ort_pkgs (isolado do ambiente de pesquisa).
[v3 = v2 + ECNStatic (exportacao do ECN; ver README 30.191); v2: OUT_DIR em pasta ASCII e rotulo real da CPU/versoes no JSON; ver README 30.190] Deve rodar com a fila de GPU PARADA e a CPU ociosa (executado manualmente depois do fim da fila). Saidas: results/onnx/*.onnx, results/public/bench_ort.json. Uso (em code/): python bench_ort.py [--smoke]"""
from __future__ import annotations

import json
import statistics as st
import sys
import time
from pathlib import Path

import numpy as np  # noqa: E402
import torch  # noqa: E402

import run_experiments as RE  # noqa: E402
from common import RESULTS  # noqa: E402
from models import build, to_deploy  # noqa: E402

OUT_DIR, OUT = Path("ort_work/onnx"), RESULTS / "public" / "bench_ort.json"   # v2: pasta ASCII (onnx.shape_inference falha silenciosamente com o caminho em japones)
TAGS = ("resnettiny", "repnet", "resnet8", "mbv3small", "mbv2", "shufflenetv2", "ghostnet", "pls2002", "pls2006", "pls2028", "ecn")
SEED_CAL = 20261209
SMOKE = "--smoke" in sys.argv


class ECNStatic(torch.nn.Module):
    """v3: ECN.forward calcula `size = x.shape[-1]` e round(size * s); no trace legado do TorchScript x.shape[-1] vira Tensor e round() falha (TypeError: type Tensor doesn't define __round__).
    Esta classe calcula UMA vez, com inteiros Python e execucao normal, o plano do forward original (canais de entrada e tamanho do mapa apos cada bloco) e depois executa as MESMAS camadas
    (stem, blocks, bn_f, fc) com formas estaticas. Sem camadas novas e sem pesos novos. exportable() confere a saida contra o forward original (max |dif| < 1e-4) e aborta se diferir."""

    def __init__(self, m, in_size: int = 32):
        super().__init__()
        self.m = m
        self.plan = []
        with torch.no_grad():
            x = m.stem(torch.zeros(1, m.stem.in_channels, in_size, in_size))
            size = x.shape[-1]
            for blk in m.blocks:
                cin = x.shape[1]
                o = blk(x)
                x = torch.cat([x + o[:, :cin], o[:, cin:]], 1)
                size = max(1, round(size * m.s))
                x = torch.nn.functional.interpolate(x, size=(size, size), mode="bilinear", align_corners=False)
                self.plan.append((int(cin), int(size)))

    def forward(self, x):
        m = self.m
        x = m.stem(x)
        for blk, (cin, size) in zip(m.blocks, self.plan):
            o = blk(x)
            x = torch.cat([x + o[:, :cin], o[:, cin:]], 1)
            x = torch.nn.functional.interpolate(x, size=(size, size), mode="bilinear", align_corners=False)
        x = torch.relu(m.bn_f(x))
        return m.fc(torch.flatten(torch.nn.functional.adaptive_avg_pool2d(x, 1), 1))


def exportable(m):
    """Devolve o modelo pronto para torch.onnx.export (legado); so o ECN precisa do invólucro estatico."""
    from models import ECN
    if not isinstance(m, ECN):
        return m
    w = ECNStatic(m).eval()
    x = torch.randn(2, 3, 32, 32)
    with torch.no_grad():
        dif = float((w(x) - m(x)).abs().max())
    assert dif < 1e-4, f"ECNStatic difere do ECN original: {dif}"
    return w


def model_for(tag: str):
    model, size, blocks = RE.RV_MODELS[tag]
    sz = size if size is not None else RE.xt_size(model, blocks)
    return model, sz, blocks


def export(tag: str) -> Path:
    model, sz, blocks = model_for(tag)
    m = exportable(to_deploy(build(model, 3, 10, sz, blocks)).eval())
    p = OUT_DIR / f"{tag}_fp32.onnx"
    x = torch.randn(1, 3, 32, 32)
    try:
        torch.onnx.export(m, x, str(p), opset_version=17, input_names=["x"], output_names=["y"], dynamo=False)
    except TypeError:
        torch.onnx.export(m, x, str(p), opset_version=17, input_names=["x"], output_names=["y"])
    return p


def ckpt_for(tag: str):
    """Checkpoint de CIFAR-10, 50 epocas, seed 0, resep R0 (se existir) para o modelo do tag."""
    model, sz, blocks = model_for(tag)
    for r in RE.read_runs():
        if (r.get("dataset") == "cifar10" and r.get("epochs") == 50 and r.get("seed") == 0 and r.get("model") == model and r.get("size") == sz
                and r.get("lr") == 0.4 and r.get("ckpt_path") and Path(r["ckpt_path"]).exists() and not r.get("trainval")):
            return r["ckpt_path"]
    return None


def latency(path: Path, threads: int, n: int, warm: int) -> dict:
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    s = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
    x = np.random.RandomState(0).randn(1, 3, 32, 32).astype(np.float32)
    for _ in range(warm):
        s.run(None, {"x": x})
    ts = []
    for _ in range(n):
        t0 = time.perf_counter()
        s.run(None, {"x": x})
        ts.append((time.perf_counter() - t0) * 1e3)
    ts.sort()
    return {"mediana_ms": st.median(ts), "p95_ms": ts[int(0.95 * (len(ts) - 1))]}


class Reader:
    def __init__(self, xs):
        self.xs, self.i = xs, 0

    def get_next(self):
        if self.i >= len(self.xs):
            return None
        x = self.xs[self.i:self.i + 1]
        self.i += 1
        return {"x": x}

    def rewind(self):
        self.i = 0


def quantize(fp32: Path, cal) -> Path:
    from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static

    class R(Reader, CalibrationDataReader):
        pass
    out = fp32.with_name(fp32.name.replace("_fp32", "_int8"))
    quantize_static(str(fp32), str(out), R(cal), quant_format=QuantFormat.QDQ, activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8, per_channel=True)
    return out


def calib_and_test():
    import common as C
    xtr, ytr, xte, yte = C._raw("cifar10")
    itr, _ = C.split_indices("cifar10", len(xtr))
    rs = np.random.RandomState(SEED_CAL)
    pick = rs.choice(itr, 500, replace=False)
    xf = xtr[itr].float() / 255.0
    mean, std = xf.mean((0, 2, 3)), xf.std((0, 2, 3))
    norm = lambda x: ((x.float() / 255.0 - mean.view(1, -1, 1, 1)) / std.view(1, -1, 1, 1)).numpy().astype(np.float32)      # noqa: E731
    return norm(xtr[torch.from_numpy(pick)]), norm(xte), yte.numpy()


def acc_onnx(path: Path, x, y) -> float:
    import onnxruntime as ort
    s = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    ok = 0
    for i in range(0, len(x), 1):
        ok += int(np.argmax(s.run(None, {"x": x[i:i + 1]})[0]) == y[i])
    return 100.0 * ok / len(x)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cal, xte, yte = calib_and_test()
    if SMOKE:
        xte, yte = xte[:200], yte[:200]
    n, warm = (30, 5) if SMOKE else (300, 50)
    import measure_mechanism as _mm   # v2: nome real da CPU (o rotulo fixo "Ryzen 7 5700G" do original e da outra maquina)
    res = {"inicio": time.strftime("%Y-%m-%d %H:%M:%S"), "cpu": _mm.cpu_name(), "versoes": {"onnxruntime": __import__("onnxruntime").__version__, "onnx": __import__("onnx").__version__, "torch": torch.__version__, "numpy": np.__version__}, "repeticoes": n, "modelos": {}}
    for tag in (TAGS[:2] if SMOKE else TAGS):
        fp = export(tag)
        q = quantize(fp, cal)
        rec = {"fp32": {f"{t}t": latency(fp, t, n, warm) for t in (1, 4)}, "int8": {f"{t}t": latency(q, t, n, warm) for t in (1, 4)},
               "tamanho_fp32_kb": fp.stat().st_size / 1024, "tamanho_int8_kb": q.stat().st_size / 1024}
        ck = ckpt_for(tag)
        if ck:
            # pesos treinados: reexporta o modelo carregado do checkpoint e mede a acuracia (fp32 e int8) no teste
            from infer import load_ckpt
            m, _, _ = load_ckpt(ck, torch.device("cpu"))
            mt = exportable(to_deploy(m).eval())
            tp = OUT_DIR / f"{tag}_trained_fp32.onnx"
            try:
                torch.onnx.export(mt, torch.randn(1, 3, 32, 32), str(tp), opset_version=17, input_names=["x"], output_names=["y"], dynamo=False)
            except TypeError:
                torch.onnx.export(mt, torch.randn(1, 3, 32, 32), str(tp), opset_version=17, input_names=["x"], output_names=["y"])
            tq = quantize(tp, cal)
            a32, a8 = acc_onnx(tp, xte, yte), acc_onnx(tq, xte, yte)
            rec["acuracia"] = {"ckpt": ck, "fp32": a32, "int8": a8, "perda_int8": a32 - a8, "n_teste": len(yte)}
        else:
            rec["acuracia"] = None
        res["modelos"][tag] = rec
        print(f"{tag:14s} fp32 1t {rec['fp32']['1t']['mediana_ms']:.2f} ms | int8 1t {rec['int8']['1t']['mediana_ms']:.2f} ms | acuracia {rec['acuracia'] and (round(rec['acuracia']['fp32'], 2), round(rec['acuracia']['int8'], 2))}", flush=True)
    res["fim"] = time.strftime("%Y-%m-%d %H:%M:%S")
    if not SMOKE:
        OUT.write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
        print("gravado", OUT)


if __name__ == "__main__":
    main()
