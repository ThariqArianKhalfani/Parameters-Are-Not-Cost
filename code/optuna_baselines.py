# -*- coding: utf-8 -*-
"""REVISAO R3 (README 30.173; protocolo, regra de selecao e previsoes gravados ANTES de qualquer run; desenho em docs/11_RANCANGAN_MAJOR_REVISION.md, secao 4).
Ajuste automatico (Optuna TPE) dos hiperparametros de treino de TODOS os modelos comparados, com o MESMO espaco, benih e regra de Studi B (optuna_pls.py, README 30.149 e 30.150):
  espaco: lr 0,05 a 1,0 (log), wd 1e-4 a 2e-3 (log), warmup 0 a 0,3, momentum 0,8 a 0,97, label smoothing 0 a 0,2; TPE, benih 20261118; tentativa 0 = R0 exato (enqueue_trial);
  cada tentativa = CIFAR-10, 50 epocas, seed 0, 45.000/5.000, bf16, CUDA graph, cropflip, SEM kd/cutmix/ema; objetivo = acuracia de VALIDACAO (o teste e lido uma vez por run, gravado e NUNCA usado para escolher).
Orcamento (numero de tentativas Optuna, alem de R0): 15 para os sete baselines nao-ECN e para PLS-Net v2002, v2006 e v2028; 10 para ECN (uma tentativa ~21 min). PLS-Net v2028 reaproveita as 15 primeiras tentativas
do estudo existente (OPT1, 30 tentativas; TPE e sequencial, entao as 15 primeiras sao as mesmas), sem rodar de novo.
Selecao (dois estagios, so validacao): (1) as 3 tentativas com maior validacao (R0 compete) sao reavaliadas com seeds 1 e 2 (mesma config, validacao); (2) vence a de maior media de validacao das 3 seeds (empate: menor indice,
isto e, R0 ganha empates). Se o vencedor for R0 o modelo nao e reavaliado (ajustado = R0).
Registros: results/runs_RVS_w0.jsonl (tentativas e reavaliacoes), results/public/rv_optuna.json (resumo), results/public/rv_selected_hp.json (hp escolhidos; lido por RVE1 e RVE2 em run_experiments.py).
Retomavel: tentativas ja gravadas sao reproduzidas no estudo (ask/tell com o mesmo benih) e nao sao refeitas.
Uso (laptop RTX 5060, na tomada, sem outro run_experiments.py): PYTHONPATH=<tinynn site-packages> python optuna_baselines.py run [modelo,modelo,...]   (padrao: todos menos ECN; ECN: python optuna_baselines.py run ecn)"""
from __future__ import annotations

import json
import math
import statistics as st
import subprocess
import sys
import time
import traceback
from pathlib import Path

import optuna  # noqa: E402
from optuna.distributions import FloatDistribution  # noqa: E402

import run_experiments as RE  # noqa: E402
from train import train_one  # noqa: E402

optuna.logging.set_verbosity(optuna.logging.WARNING)
RESULTS = RE.RESULTS
SEED_OPTUNA = 20261118
R0 = dict(lr=0.4, wd=5e-4, warmup_frac=0.15, momentum=0.9, ls=0.0)
DISTS = {"lr": FloatDistribution(0.05, 1.0, log=True), "wd": FloatDistribution(1e-4, 2e-3, log=True), "warmup_frac": FloatDistribution(0.0, 0.3),
         "momentum": FloatDistribution(0.8, 0.97), "ls": FloatDistribution(0.0, 0.2)}
EPOCHS, N_TOP, RESCORE_SEEDS = 50, 3, (1, 2)
BUDGET = {"resnettiny": 15, "repnet": 15, "resnet8": 15, "mbv3small": 15, "mbv2": 15, "shufflenetv2": 15, "ghostnet": 15, "pls2002": 15, "pls2006": 15, "pls2028": 15, "ecn": 10}
ORDER_NON_ECN = ("resnettiny", "repnet", "resnet8", "mbv3small", "mbv2", "shufflenetv2", "ghostnet", "pls2002", "pls2006", "pls2028")
F_RVS = RESULTS / "runs_RVS_w0.jsonl"
F_OPT1 = RESULTS / "runs_OPT1_w0.jsonl"
OUT_SUM, OUT_SEL = RESULTS / "public" / "rv_optuna.json", RE.RV_SELECTED


def log(m: str) -> None:
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {m}", flush=True)


def rows(path: Path) -> list:
    return [json.loads(x) for x in open(path, encoding="utf-8") if x.strip()] if path.exists() else []


def on_ac() -> bool:
    try:
        o = subprocess.run(["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Battery).BatteryStatus"], capture_output=True, text=True, timeout=60).stdout.strip()
        return (not o) or o.splitlines()[0].strip() in ("2", "6", "7", "8", "9", "11")
    except Exception:  # noqa: BLE001
        return False


def wait_ac() -> None:
    while not on_ac():
        log("laptop fora da tomada: aguardando AC (nenhum treino na bateria)")
        time.sleep(60)


def cfg_for(tag: str, trial: int, seed: int, hp: dict):
    model, size, blocks = RE.RV_MODELS[tag]
    return RE.rv_cfg("RVS", "cifar10", f"{tag}_t{trial}", model, size, blocks, seed, EPOCHS, hp)


def run_cfg(cfg) -> dict:
    wait_ac()
    t0 = time.time()
    try:
        rec = train_one(cfg)
    except Exception:  # noqa: BLE001
        tb = traceback.format_exc()
        if any(m in tb for m in RE.CUDA_MARKERS):
            with open(RESULTS / "cuda_incidents.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps({"waktu": time.strftime("%Y-%m-%d %H:%M:%S"), "worker": 0, "run_id": cfg.run_id, "error": tb[-900:]}, ensure_ascii=False) + "\n")
            log(f"GALAT CUDA em {cfg.run_id}; saindo com codigo {RE.CUDA_EXIT} (o lancador reinicia; tentativas ja gravadas sao reproduzidas)")
            sys.exit(RE.CUDA_EXIT)
        with open(RESULTS / "failures_RVS.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps({"run_id": cfg.run_id, "error": tb[-1500:]}, ensure_ascii=False) + "\n")
        log(f"FALHA {cfg.run_id}")
        raise
    rec["hp"] = {k: getattr(cfg, k) for k in R0}
    with open(F_RVS, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    log(f"{cfg.run_id}: val {rec['val_acc']:.2f} (teste {rec['test_acc']:.2f}; nao usado) {time.time() - t0:.0f}s | hp {rec['hp']}")
    return rec


def run_or_load(done: dict, tag: str, trial: int, seed: int, hp: dict) -> dict:
    cfg = cfg_for(tag, trial, seed, hp)
    if cfg.run_id in done:
        return done[cfg.run_id]
    rec = run_cfg(cfg)
    done[cfg.run_id] = rec
    return rec


def trials_search(tag: str, done: dict) -> dict:
    """{indice: {"hp", "val0"}} para as tentativas 0..N (0 = R0)."""
    n = BUDGET[tag]
    if tag == "pls2028":                       # reaproveita o estudo OPT1 (30 tentativas; as n primeiras sao identicas por serem sequenciais)
        r1 = {r["tag"]: r for r in rows(F_OPT1)}
        out = {}
        for i in range(n + 1):
            r = r1[f"trial{i}"]
            out[i] = {"hp": r["hp"], "val0": r["val_acc"], "origem": r["run_id"]}
        return out
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED_OPTUNA))
    study.enqueue_trial(dict(R0))
    out = {}
    for i in range(n + 1):
        tr = study.ask(DISTS)
        rid = cfg_for(tag, i, 0, R0).run_id
        if rid in done:
            rec = done[rid]
            if not all(math.isclose(tr.params[k], rec["hp"][k], rel_tol=1e-9, abs_tol=1e-12) for k in R0):
                log(f"AVISO: tentativa {i} de {tag} reproduzida com parametros diferentes dos gravados; usando o gravado")
                study.tell(tr, state=optuna.trial.TrialState.FAIL)
                study.add_trial(optuna.trial.create_trial(params=rec["hp"], distributions=DISTS, value=rec["val_acc"]))
            else:
                study.tell(tr, rec["val_acc"])
        else:
            hp = {k: float(tr.params[k]) for k in R0}
            rec = run_or_load(done, tag, i, 0, hp)
            study.tell(tr, rec["val_acc"])
        out[i] = {"hp": rec["hp"], "val0": rec["val_acc"], "origem": rec["run_id"]}
    return out


def select(tag: str, done: dict) -> dict:
    trials = trials_search(tag, done)
    ranked = sorted(trials.items(), key=lambda kv: (-kv[1]["val0"], kv[0]))[:N_TOP]
    top = []
    for i, t in ranked:
        vals = [t["val0"]] + [run_or_load(done, tag, i, s, t["hp"])["val_acc"] for s in RESCORE_SEEDS]
        top.append({"trial": i, "val_seeds": vals, "val3": sum(vals) / len(vals), "hp": t["hp"]})
    best = max(top, key=lambda x: (round(x["val3"], 9), -x["trial"]))
    res = {"n_trials": BUDGET[tag], "r0_val0": trials[0]["val0"], "top3": top, "chosen_trial": best["trial"], "hp": best["hp"], "val3": best["val3"], "is_r0": best["trial"] == 0,
           "todas_val0": {str(i): t["val0"] for i, t in trials.items()}}
    log(f"{tag}: vencedor = tentativa {best['trial']} (val3 {best['val3']:.2f}; R0 {'VENCEU' if res['is_r0'] else 'perdeu'}) | hp {best['hp']}")
    return res


def save(tag: str, res: dict) -> None:
    (RESULTS / "public").mkdir(parents=True, exist_ok=True)
    summ = json.loads(OUT_SUM.read_text(encoding="utf-8")) if OUT_SUM.exists() else {}
    sel = json.loads(OUT_SEL.read_text(encoding="utf-8")) if OUT_SEL.exists() else {}
    summ[tag] = res
    sel[tag] = {"hp": res["hp"], "is_r0": res["is_r0"], "trial": res["chosen_trial"], "val3": res["val3"], "n_trials": res["n_trials"]}
    OUT_SUM.write_text(json.dumps(summ, indent=1, ensure_ascii=False), encoding="utf-8")
    OUT_SEL.write_text(json.dumps(sel, indent=1, ensure_ascii=False), encoding="utf-8")


def main(argv) -> None:
    if len(argv) < 2 or argv[1] != "run":
        raise SystemExit(__doc__)
    tags = argv[2].split(",") if len(argv) > 2 else list(ORDER_NON_ECN)
    for t in tags:
        assert t in BUDGET, t
    done = {r["run_id"]: r for r in rows(F_RVS)}
    for tag in tags:
        log(f"=== {tag}: orcamento {BUDGET[tag]} tentativas + R0 ===")
        save(tag, select(tag, done))
    log("concluido: " + ", ".join(tags))


if __name__ == "__main__":
    main(sys.argv)
