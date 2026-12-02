# -*- coding: utf-8 -*-
"""STUDI B (README 30.149 e 30.150): Optuna (TPE) para os hiperparametros de treino do PLS-Net v2028 em CIFAR-10. Protocolo, espaco, regra de selecao e previsoes gravados ANTES de qualquer run.
Fase "search": 1 tentativa de base (R0 exato, enqueue_trial) + 30 tentativas do Optuna, cada uma 50 epocas, seed 0, 45.000/5.000, bf16, CUDA graph, cropflip, SEM kd/cutmix/ema.
  Objetivo = acuracia de VALIDACAO (o teste e lido uma vez por run, gravado, nunca usado para escolher). Registro: results/runs_OPT1_w0.jsonl.
Fase "confirm": melhores hiperparametros (entre as 30 do Optuna, so validacao) em 200 epocas, seeds NOVAS 3, 4, 5 (results/runs_OPT2_w0.jsonl); comparacao com R0 XZ2 (mesmas seeds) feita por analyze_optuna_pls.py.
Retomavel: as tentativas ja registradas sao reproduzidas no estudo (ask/tell com o mesmo benih) e nao sao refeitas.
Uso (laptop RTX 5060, na tomada, sem outro run_experiments.py): PYTHONPATH=<tinynn site-packages> python optuna_pls.py search|confirm"""
from __future__ import annotations

import json
import math
import subprocess
import sys
import time
import traceback
from pathlib import Path

import optuna  # noqa: E402
from optuna.distributions import FloatDistribution  # noqa: E402

import run_experiments as RE  # noqa: E402  (mesmo harness; HARNESS_GPU padrao = 5060, resep Q_RECIPE)
from train import train_one  # noqa: E402

optuna.logging.set_verbosity(optuna.logging.WARNING)
RESULTS = RE.RESULTS
SEED_OPTUNA = 20261118
N_TRIALS = 30
R0 = dict(lr=0.4, wd=5e-4, warmup_frac=0.15, momentum=0.9, ls=0.0)
DISTS = {"lr": FloatDistribution(0.05, 1.0, log=True), "wd": FloatDistribution(1e-4, 2e-3, log=True), "warmup_frac": FloatDistribution(0.0, 0.3),
         "momentum": FloatDistribution(0.8, 0.97), "ls": FloatDistribution(0.0, 0.2)}
SEARCH_EPOCHS, CONF_EPOCHS, CONF_SEEDS = 50, 200, (3, 4, 5)
F1, F2 = RESULTS / "runs_OPT1_w0.jsonl", RESULTS / "runs_OPT2_w0.jsonl"
OUTJ = RESULTS / "public" / "optuna_pls.json"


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


def cfg_for(stage: str, tag: str, seed: int, epochs: int, hp: dict):
    return RE._xz_cfg(stage, tag, "cifar10", "pls", 2028, None, seed, epochs, save_ckpt=False, **hp)


def run_cfg(cfg, outfile: Path) -> dict:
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
        with open(RESULTS / "failures_OPT.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps({"run_id": cfg.run_id, "error": tb[-1500:]}, ensure_ascii=False) + "\n")
        log(f"FALHA {cfg.run_id}")
        raise
    rec["hp"] = {k: getattr(cfg, k) for k in R0}
    with open(outfile, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    log(f"{cfg.run_id}: val {rec['val_acc']:.2f} (teste {rec['test_acc']:.2f}; nao usado) {time.time() - t0:.0f}s | hp {rec['hp']}")
    return rec


def search() -> None:
    done = {r["run_id"]: r for r in rows(F1)}
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED_OPTUNA))
    study.enqueue_trial(dict(R0))
    for i in range(N_TRIALS + 1):
        tr = study.ask(DISTS)
        tag = f"trial{i}"
        rid = f"OPT1|{tag}|cifar10|pls2028|e{SEARCH_EPOCHS}|s0"
        if rid in done:
            rec = done[rid]
            if not all(math.isclose(tr.params[k], rec["hp"][k], rel_tol=1e-9, abs_tol=1e-12) for k in R0):
                log(f"AVISO: tentativa {i} reproduzida com parametros diferentes dos gravados (sampler nao reproduziu); usando o gravado")
                study.tell(tr, state=optuna.trial.TrialState.FAIL)
                study.add_trial(optuna.trial.create_trial(params=rec["hp"], distributions=DISTS, value=rec["val_acc"]))
            else:
                study.tell(tr, rec["val_acc"])
            continue
        hp = {k: float(tr.params[k]) for k in R0}
        rec = run_cfg(cfg_for("OPT1", tag, 0, SEARCH_EPOCHS, hp), F1)
        study.tell(tr, rec["val_acc"])
    summarize_search(study)


def summarize_search(study=None) -> dict:
    rs = sorted(rows(F1), key=lambda r: int(r["tag"].replace("trial", "")))
    base = next(r for r in rs if r["tag"] == "trial0")
    opt = [r for r in rs if r["tag"] != "trial0"]
    best = max(opt, key=lambda r: (r["val_acc"], -int(r["tag"].replace("trial", ""))))
    res = {"n_trials_optuna": len(opt), "base": {"val": base["val_acc"], "test": base["test_acc"], "hp": base["hp"], "tempo_s": base["train_time_s"]},
           "melhor": {"tag": best["tag"], "val": best["val_acc"], "test": best["test_acc"], "hp": best["hp"], "tempo_s": best["train_time_s"]},
           "ganho_val_sobre_base": best["val_acc"] - base["val_acc"], "layak": best["val_acc"] >= base["val_acc"] + 0.30,
           "val_min": min(r["val_acc"] for r in opt), "n_val_abaixo_80": sum(1 for r in opt if r["val_acc"] < 80.0),
           "tentativas": [{"tag": r["tag"], "val": r["val_acc"], "test": r["test_acc"], "hp": r["hp"], "tempo_s": r["train_time_s"]} for r in rs]}
    try:
        st = optuna.create_study(direction="maximize")
        for r in opt:
            st.add_trial(optuna.trial.create_trial(params=r["hp"], distributions=DISTS, value=r["val_acc"]))
        res["importancia"] = dict(optuna.importance.get_param_importances(st))      # descritiva; exige scikit-learn
    except Exception as e:  # noqa: BLE001
        res["importancia"] = None
        res["importancia_erro"] = repr(e)[:300]
    OUTJ.parent.mkdir(parents=True, exist_ok=True)
    OUTJ.write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    log(f"busca: base val {base['val_acc']:.2f}; melhor {best['tag']} val {best['val_acc']:.2f} (ganho {res['ganho_val_sobre_base']:+.2f}; layak={res['layak']}); hp {best['hp']}")
    return res


def confirm() -> None:
    res = json.loads(OUTJ.read_text(encoding="utf-8")) if OUTJ.exists() else summarize_search()
    hp = res["melhor"]["hp"]
    done = {r["run_id"] for r in rows(F2)}
    for seed in CONF_SEEDS:
        cfg = cfg_for("OPT2", "pls2028_optbest_E200", seed, CONF_EPOCHS, hp)
        if cfg.run_id in done:
            continue
        run_cfg(cfg, F2)
    log("confirmacao concluida (analise: analyze_optuna_pls.py)")


if __name__ == "__main__":
    {"search": search, "confirm": confirm, "summary": summarize_search}[sys.argv[1]]()
