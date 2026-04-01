"""
Dashboard de monitoramento — FL com Privacidade Diferencial
Uso: streamlit run dashboard.py
"""

import streamlit as st
import subprocess
import json
import os
import glob
import re
import time
from datetime import datetime

import numpy as np
import pandas as pd
import h5py

st.set_page_config(
    page_title="FL-DP Dashboard",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded",
)

RESULTS_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "results")
)
OPT_RESULTS_DIR = os.path.join(RESULTS_DIR, "optimization")
LOG_GLOB = "/tmp/fl_opt_run.log"
LIVE_PROGRESS_FILE  = "/tmp/fl_live_progress.json"
CURVES_HISTORY_FILE = "/tmp/fl_curves_history.json"
CAMPAIGN_START_FILE = "/tmp/fl_campaign_start.json"


# ─── Utilitários de dados ────────────────────────────────────────────────────

def get_gpu_info():
    try:
        out = subprocess.check_output([
            "nvidia-smi",
            "--query-gpu=index,name,utilization.gpu,utilization.memory,"
            "memory.used,memory.total,temperature.gpu,power.draw,power.limit",
            "--format=csv,noheader,nounits",
        ], text=True)
        gpus = []
        for line in out.strip().split("\n"):
            p = [x.strip() for x in line.split(",")]
            if len(p) >= 9:
                gpus.append(dict(
                    id=p[0], name=p[1],
                    gpu_util=float(p[2]), mem_util=float(p[3]),
                    mem_used=float(p[4]), mem_total=float(p[5]),
                    temp=float(p[6]), power=float(p[7]), power_limit=float(p[8]),
                ))
        return gpus
    except Exception:
        return []


def latest_file(pattern, ext=""):
    files = glob.glob(pattern + ext, recursive=True)
    return max(files, key=os.path.getmtime) if files else None


def read_h5_training(path):
    """Lê acc, loss de um arquivo HDF5 de treinamento."""
    try:
        with h5py.File(path, "r") as h:
            acc   = list(h["rs_test_acc"][()])  if "rs_test_acc"   in h else []
            loss  = list(h["rs_train_loss"][()]) if "rs_train_loss" in h else []
            return acc, loss
    except Exception:
        return [], []


def read_h5_epsilon(path):
    """Lê epsilon/round de um arquivo HDF5 de epsilon."""
    try:
        with h5py.File(path, "r") as h:
            eps    = list(h["rs_epsilon"][()])  if "rs_epsilon" in h else []
            rounds = list(h["rounds"][()])       if "rounds"    in h else list(range(len(eps)))
            sigma  = float(h["dp_sigma"][()])    if "dp_sigma"  in h else None
            return rounds, eps, sigma
    except Exception:
        return [], [], None


def load_curves_history(only_goal=None):
    """Lê o histórico de curvas de todas as runs."""
    try:
        if not os.path.exists(CURVES_HISTORY_FILE):
            return {}
        with open(CURVES_HISTORY_FILE) as f:
            history = json.load(f)
        if only_goal:
            history = {k: v for k, v in history.items() if v.get("goal") == only_goal}
        return history
    except Exception:
        return {}


def load_campaign_start():
    """Lê o timestamp de início da campanha de otimização atual."""
    try:
        if not os.path.exists(CAMPAIGN_START_FILE):
            return None
        with open(CAMPAIGN_START_FILE) as f:
            return json.load(f).get("started")
    except Exception:
        return None


def load_live_progress():
    """Lê o arquivo de progresso em tempo real gravado a cada round."""
    try:
        if not os.path.exists(LIVE_PROGRESS_FILE):
            return None
        with open(LIVE_PROGRESS_FILE) as f:
            return json.load(f)
    except Exception:
        return None


def load_latest_training():
    """Carrega progresso ao vivo ou o HDF5 mais recente."""
    live = load_live_progress()
    if live and live.get("rs_test_acc"):
        is_opt_eval = live.get("goal") == "optimization"
        prefix = "🔴 AO VIVO (otimização)" if is_opt_eval else "🔴 AO VIVO"
        label = f"{prefix} — {live['dataset']} {live['algorithm']} " \
                f"(round {live['round']}/{live['total_rounds']})"
        return label, live["rs_test_acc"], live.get("rs_train_loss", [])

    files = glob.glob(os.path.join(RESULTS_DIR, "*.h5"))
    files = [f for f in files if "_epsilon" not in f and "_optimization_" not in f]
    if not files:
        return None, [], []
    latest = max(files, key=os.path.getmtime)
    acc, loss = read_h5_training(latest)
    return os.path.basename(latest), acc, loss


def load_latest_epsilon():
    """Carrega epsilon ao vivo (só runs finais) ou o HDF5 mais recente sem otimização."""
    live = load_live_progress()
    is_opt_eval = live and live.get("goal") == "optimization"
    if live and live.get("rs_epsilon") and not is_opt_eval:
        eps = live["rs_epsilon"]
        rounds = list(range(len(eps)))
        label = f"🔴 AO VIVO — {live['dataset']} {live['algorithm']}"
        return label, rounds, eps, None

    files = glob.glob(os.path.join(RESULTS_DIR, "*_epsilon.h5"))
    files = [f for f in files if "_optimization_" not in f]
    if not files:
        return None, [], [], None
    latest = max(files, key=os.path.getmtime)
    rounds, eps, sigma = read_h5_epsilon(latest)
    return os.path.basename(latest), rounds, eps, sigma


def load_all_epsilon_files(exclude_optimization=True):
    """Carrega todos os arquivos epsilon para comparação."""
    files = sorted(glob.glob(os.path.join(RESULTS_DIR, "*_epsilon.h5")))
    if exclude_optimization:
        files = [f for f in files if "_optimization_" not in os.path.basename(f)]
    data = {}
    for f in files:
        rounds, eps, sigma = read_h5_epsilon(f)
        if eps:
            label = os.path.basename(f).replace("_epsilon.h5", "")
            data[label] = {"rounds": rounds, "epsilon": eps, "sigma": sigma}
    return data


def load_all_training_files(exclude_optimization=True):
    """Carrega todos HDF5 de treinamento para comparação."""
    files = sorted(glob.glob(os.path.join(RESULTS_DIR, "*.h5")))
    files = [f for f in files if "_epsilon" not in f]
    if exclude_optimization:
        files = [f for f in files if "_optimization_" not in os.path.basename(f)]
    data = {}
    for f in files:
        acc, loss = read_h5_training(f)
        if acc:
            label = os.path.basename(f).replace(".h5", "")
            data[label] = {"acc": acc, "loss": loss}
    return data


def load_opt_result():
    """Carrega o JSON de resultado de otimização mais recente."""
    files = glob.glob(os.path.join(OPT_RESULTS_DIR, "*.json"))
    if not files:
        return None
    latest = max(files, key=os.path.getmtime)
    try:
        with open(latest) as f:
            data = json.load(f)
        data["_file"] = os.path.basename(latest)
        return data
    except Exception:
        return None


def parse_live_log(log_path):
    """Extrai progresso da otimização do log em tempo real."""
    if not log_path or not os.path.exists(log_path):
        return {}

    with open(log_path, "r", errors="ignore") as f:
        content = f.read()

    info = {
        "is_running": True,
        "error": None,
        "current_generation": None,
        "total_generations": None,
        "current_eval": None,
        "live_generations": [],
    }

    # Verifica se o processo ainda está rodando (independente do conteúdo do log)
    import subprocess
    try:
        result = subprocess.run(["pgrep", "-f", "optimize_sigma.py"], capture_output=True, text=True)
        process_alive = result.returncode == 0
    except Exception:
        process_alive = False

    # Erro — só marca como parado se o processo não está mais vivo
    if "Traceback" in content and not process_alive:
        for line in content.split("\n"):
            if "Error" in line:
                info["error"] = line.strip()
                break
        info["is_running"] = False
    elif not process_alive:
        info["is_running"] = False

    # Geração atual
    gen_matches = re.findall(r"--- Generation (\d+)/(\d+) ---", content)
    if gen_matches:
        info["current_generation"] = int(gen_matches[-1][0])
        info["total_generations"] = int(gen_matches[-1][1])

    # Dados por geração (do log ao vivo)
    gen_blocks = re.split(r"--- Generation \d+/\d+ ---", content)
    for block in gen_blocks[1:]:
        fit_m  = re.search(r"Fitness=([-\d.]+)", block)
        acc_m  = re.search(r"Acc=([\d.]+)", block)
        eps_m  = re.search(r"ε=([\d.]+)", block)
        avg_m  = re.search(r"Avg Fitness:\s*([-\d.]+)", block)
        sigma_m= re.search(r"σ=\[([\d., ]+)\]", block)
        if fit_m and acc_m and eps_m:
            entry = {
                "fitness": float(fit_m.group(1)),
                "accuracy": float(acc_m.group(1)),
                "epsilon": float(eps_m.group(1)),
                "avg_fitness": float(avg_m.group(1)) if avg_m else None,
            }
            if sigma_m:
                vals = [float(x) for x in sigma_m.group(1).split(",")]
                entry["sigma_min"] = min(vals)
                entry["sigma_mean"] = float(np.mean(vals))
                entry["sigma_max_val"] = max(vals)
                # Legacy 3-group support
                if len(vals) == 3:
                    entry["sigma_low"] = vals[0]
                    entry["sigma_mid"] = vals[1]
                    entry["sigma_high"] = vals[2]
            info["live_generations"].append(entry)

    # Eval atual
    evals = re.findall(r"\[Eval #(\d+)\]", content)
    if evals:
        info["current_eval"] = int(evals[-1])

    if "OPTIMIZATION COMPLETE" in content:
        info["is_running"] = False

    return info


# ─── Sidebar ─────────────────────────────────────────────────────────────────

with st.sidebar:
    st.header("⚙️ Configurações")
    refresh = st.slider("Auto-refresh (s)", 2, 30, 5)
    show_all = st.checkbox("Comparar todos os experimentos", value=False)
    show_log = st.checkbox("Mostrar log ao vivo", value=False)
    st.divider()

    # Pop size: lê do JSON salvo se disponível, senão usa o input
    _opt_cfg = load_opt_result()
    _cfg_pop = (_opt_cfg or {}).get("config", {}).get("population_size")
    _live_cfg_pop = None
    try:
        with open("/tmp/fl_opt_config.json") as _f:
            _live_cfg_pop = json.load(_f).get("population_size")
    except Exception:
        pass
    _default_pop = _live_cfg_pop or _cfg_pop or 10
    pop_size_sidebar = st.number_input(
        "Tamanho da população (pop_size)",
        min_value=1, max_value=100,
        value=int(_default_pop),
        help="Deve bater com --population usado no optimize_sigma.py",
    )

    st.divider()
    log_path = latest_file(LOG_GLOB, "")
    if log_path:
        st.caption(f"Log: `{os.path.basename(log_path)}`")


st.title("🧬 FL-DP Optimization Dashboard")
st.caption("Monitoramento em tempo real — Federated Learning com Privacidade Diferencial")

# Banner com config da campanha atual
try:
    with open("/tmp/fl_opt_config.json") as _f:
        _cfg = json.load(_f)
    st.info(
        f"**Campanha atual:** "
        f"pop={_cfg.get('population_size')}  |  "
        f"gens={_cfg.get('ga_generations')}  |  "
        f"σ∈[{_cfg.get('sigma_min')}, {_cfg.get('sigma_max')}]  |  "
        f"λ={_cfg.get('lambda_weight')}  |  "
        f"rounds={_cfg.get('global_rounds')}  |  "
        f"mutation_rate={_cfg.get('mutation_rate')}  |  "
        f"mutation_σ={_cfg.get('mutation_sigma')}"
    )
except Exception:
    pass

# ─── GPUs ────────────────────────────────────────────────────────────────────

st.subheader("🖥️ GPUs")
gpus = get_gpu_info()
if gpus:
    gpu_cols = st.columns(len(gpus))
    for col, gpu in zip(gpu_cols, gpus):
        with col:
            st.markdown(f"**GPU {gpu['id']} — {gpu['name']}**")
            c1, c2 = st.columns(2)
            c1.metric("Compute", f"{gpu['gpu_util']:.0f}%")
            c2.metric("VRAM", f"{gpu['mem_used']:.0f}/{gpu['mem_total']:.0f} MiB")
            st.progress(gpu["gpu_util"] / 100, text=f"GPU {gpu['id']}")
            st.progress(gpu["mem_used"] / gpu["mem_total"], text="VRAM")
            c3, c4 = st.columns(2)
            c3.metric("Temp", f"{gpu['temp']:.0f}°C")
            c4.metric("Potência", f"{gpu['power']:.0f} / {gpu['power_limit']:.0f} W")
else:
    st.warning("nvidia-smi não disponível")

st.divider()

# ─── Status da otimização ────────────────────────────────────────────────────

log_info = parse_live_log(log_path)

s1, s2, s3 = st.columns(3)
with s1:
    if log_info.get("error"):
        st.error(f"❌ {log_info['error'][:80]}")
    elif log_info.get("is_running") and log_path:
        st.success("🟢 Otimização em andamento")
    elif log_path:
        st.info("✅ Otimização concluída")
    else:
        st.warning("⏳ Aguardando início")

with s2:
    cur = log_info.get("current_generation")
    tot = log_info.get("total_generations")
    if cur and tot:
        st.metric("Geração AG", f"{cur} / {tot}")
        st.progress(cur / tot)
    else:
        st.metric("Geração AG", "—")

with s3:
    ev = log_info.get("current_eval")
    if ev:
        st.metric("Avaliações realizadas", ev)
    else:
        st.metric("Avaliações realizadas", "—")

st.divider()

# Carrega marker de campanha ativa (usado para bloquear fallback de dados antigos)
_campaign_start = load_campaign_start()

# ─── 1. Convergência do Algoritmo Genético ───────────────────────────────────

st.subheader("📈 Convergência do Algoritmo Genético")

# Prioriza dados ao vivo; fallback para CSV (campanha ativa) ou JSON salvo
gen_data = log_info.get("live_generations", [])
opt_result = load_opt_result()

# Fallback: sempre tenta ler optimization_generations.csv quando não há dados de log
if not gen_data:
    _csv_gen = os.path.join(RESULTS_DIR, "csv", "optimization_generations.csv")
    if os.path.exists(_csv_gen) and os.path.getsize(_csv_gen) > 0:
        try:
            import csv as _csv
            with open(_csv_gen) as _f:
                for _row in _csv.DictReader(_f):
                    gen_data.append({
                        "generation":   int(_row["generation"]),
                        "fitness":      float(_row["best_fitness"]),
                        "accuracy":     float(_row["best_accuracy"]),
                        "epsilon":      float(_row["best_epsilon"]),
                        "avg_fitness":  float(_row["avg_fitness"]),
                        "avg_accuracy": float(_row["avg_accuracy"]),
                        "avg_epsilon":  float(_row["avg_epsilon"]),
                    })
        except Exception:
            pass

if not gen_data and opt_result and not _campaign_start:
    conv = opt_result.get("convergence", {})
    gens = conv.get("generations", [])
    for i, g in enumerate(gens):
        entry = {
            "generation": g,
            "fitness":     conv["best_fitness"][i]  if i < len(conv.get("best_fitness", []))  else None,
            "accuracy":    conv["best_accuracy"][i]  if i < len(conv.get("best_accuracy", [])) else None,
            "epsilon":     conv["best_epsilon"][i]   if i < len(conv.get("best_epsilon", []))  else None,
            "avg_fitness": conv["avg_fitness"][i]    if i < len(conv.get("avg_fitness", []))   else None,
            "avg_accuracy":conv["avg_accuracy"][i]   if i < len(conv.get("avg_accuracy", []))  else None,
            "avg_epsilon": conv["avg_epsilon"][i]    if i < len(conv.get("avg_epsilon", []))   else None,
        }
        gen_data.append(entry)

if gen_data:
    df_ga = pd.DataFrame(gen_data)
    if "generation" not in df_ga.columns:
        df_ga.insert(0, "generation", range(1, len(df_ga) + 1))

    c1, c2, c3 = st.columns(3)

    with c1:
        st.markdown("**Fitness (melhor × média)**")
        d = pd.DataFrame({"Geração": df_ga["generation"]})
        if "fitness"     in df_ga: d["Melhor"] = df_ga["fitness"].values
        if "avg_fitness" in df_ga: d["Média"]  = df_ga["avg_fitness"].values
        st.line_chart(d.set_index("Geração"))

    with c2:
        st.markdown("**Acurácia por geração**")
        d = pd.DataFrame({"Geração": df_ga["generation"]})
        if "accuracy"     in df_ga: d["Melhor"] = df_ga["accuracy"].values
        if "avg_accuracy" in df_ga: d["Média"]  = df_ga["avg_accuracy"].values
        st.line_chart(d.set_index("Geração"))

    with c3:
        st.markdown("**Epsilon (ε) por geração**")
        d = pd.DataFrame({"Geração": df_ga["generation"]})
        if "epsilon"     in df_ga: d["Melhor"] = df_ga["epsilon"].values
        if "avg_epsilon" in df_ga: d["Média"]  = df_ga["avg_epsilon"].values
        st.line_chart(d.set_index("Geração"))

    # Evolução dos sigmas
    if "sigma_mean" in df_ga.columns:
        st.markdown("**Evolução de σ por geração (min/mean/max entre clientes)**")
        ds = pd.DataFrame({
            "Geração":  df_ga["generation"],
            "σ_min":    df_ga["sigma_min"],
            "σ_mean":   df_ga["sigma_mean"],
            "σ_max":    df_ga["sigma_max_val"],
        }).set_index("Geração")
        st.line_chart(ds)
    elif "sigma_low" in df_ga.columns:
        st.markdown("**Evolução de σ por geração**")
        ds = pd.DataFrame({
            "Geração":  df_ga["generation"],
            "σ_low":    df_ga["sigma_low"],
            "σ_mid":    df_ga["sigma_mid"],
            "σ_high":   df_ga["sigma_high"],
        }).set_index("Geração")
        st.line_chart(ds)
else:
    st.info("Aguardando dados da otimização...")

st.divider()

# ─── 2. Curva de aprendizado ─────────────────────────────────────────────────

st.subheader("📉 Curva de Aprendizado (por round)")

if show_all:
    all_train = load_all_training_files()
    if all_train:
        # Acurácia
        st.markdown("**Acurácia × Round — todos os experimentos**")
        acc_df = pd.DataFrame()
        for label, d in all_train.items():
            s = pd.Series(d["acc"], name=label)
            acc_df = pd.concat([acc_df, s], axis=1)
        acc_df.index.name = "Round"
        st.line_chart(acc_df)

        # Loss
        st.markdown("**Loss × Round — todos os experimentos**")
        loss_df = pd.DataFrame()
        for label, d in all_train.items():
            s = pd.Series(d["loss"], name=label)
            loss_df = pd.concat([loss_df, s], axis=1)
        loss_df.index.name = "Round"
        st.line_chart(loss_df)
    else:
        st.info("Nenhum arquivo de treinamento encontrado.")
else:
    fname, acc, loss = load_latest_training()
    if acc or loss:
        st.caption(f"Arquivo: `{fname}`")
        lc1, lc2 = st.columns(2)
        with lc1:
            st.markdown("**Acurácia × Round**")
            df_acc = pd.DataFrame({"Acurácia": acc})
            df_acc.index.name = "Round"
            st.line_chart(df_acc)
        with lc2:
            st.markdown("**Loss × Round**")
            df_loss = pd.DataFrame({"Loss": loss})
            df_loss.index.name = "Round"
            st.line_chart(df_loss)
    else:
        st.info("Nenhum arquivo de treinamento encontrado.")

st.divider()

# ─── 3. Acurácia por época local — uma curva por round ───────────────────────

st.subheader("📊 Acurácia por Round (uma curva por avaliação do AG)")
st.caption("X = round do FL · Y = acurácia de teste · Cada linha = uma avaliação do AG")

history = load_curves_history(only_goal="optimization")
if _campaign_start and history:
    history = {k: v for k, v in history.items() if v.get("started", "") >= _campaign_start}
live_progress = load_live_progress()

# Indivíduo em andamento (live)
live_acc_series = None
if live_progress and live_progress.get("goal") == "optimization" and live_progress.get("rs_test_acc"):
    live_rid = live_progress.get("run_id", "live")
    live_acc_series = pd.Series(live_progress["rs_test_acc"], name=f"🔄 Em andamento [{live_rid[:6]}]")

if history or live_acc_series is not None:
    runs_sorted = sorted(history.items(), key=lambda x: x[1].get("started", "")) if history else []
    # Mostra todos os runs com ao menos 1 ponto (completos e em progresso)
    runs_with_acc = [(rid, r) for rid, r in runs_sorted if len(r.get("acc", [])) >= 1]

    pop_size = pop_size_sidebar

    # Agrupa por geração inferida pelo índice de chegada
    gens = {}
    for i, (rid, r) in enumerate(runs_with_acc):
        gen_num = i // pop_size + 1
        gens.setdefault(gen_num, []).append((i, rid, r))

    live_gen = len(runs_with_acc) // pop_size + 1
    all_gens = sorted(set(list(gens.keys()) + ([live_gen] if live_acc_series is not None else [])))

    # Dropdown para selecionar geração
    total_rounds = live_progress.get("total_rounds", 20) if live_progress else 20
    gen_labels = []
    for g in all_gens:
        is_cur = live_acc_series is not None and g == live_gen
        n_done = sum(1 for _, _, r in gens.get(g, []) if len(r.get("acc", [])) >= total_rounds)
        n_total = len(gens.get(g, []))
        suffix = " 🔄" if is_cur else " ✅"
        gen_labels.append(f"Geração {g}{suffix} ({n_done}/{pop_size} completos, {n_total} avaliando)")

    selected_label = st.selectbox("Selecionar geração", gen_labels, index=len(gen_labels) - 1)
    selected_gen = all_gens[gen_labels.index(selected_label)]

    # Gráfico da geração selecionada
    live_rid = live_progress.get("run_id", "") if live_progress else ""
    rids_in_chart = {rid for _, rid, _ in gens.get(selected_gen, [])}
    is_current = live_acc_series is not None and selected_gen == live_gen

    df_gen = pd.DataFrame()
    for i, rid, r in gens.get(selected_gen, []):
        idx_in_gen = i % pop_size + 1
        is_done = len(r.get("acc", [])) >= total_rounds
        tag = "✅" if is_done else "🔄"
        s = pd.Series(r.get("acc", []), name=f"Ind {idx_in_gen} {tag} [{rid[:6]}]")
        df_gen = pd.concat([df_gen, s], axis=1)

    # Adiciona live series apenas se o run atual não está já no gráfico
    if is_current and live_rid not in rids_in_chart:
        df_gen = pd.concat([df_gen, live_acc_series], axis=1)

    if not df_gen.empty:
        df_gen.index.name = "Round"
        st.line_chart(df_gen)
    else:
        st.info("Aguardando avaliações desta geração...")

    # Métricas globais
    runs_complete = [(rid, r) for rid, r in runs_with_acc if len(r.get("acc", [])) >= total_rounds]
    if runs_complete:
        df_all = pd.DataFrame()
        for i, (rid, r) in enumerate(runs_complete):
            gen_num = i // pop_size + 1
            idx_in_gen = i % pop_size + 1
            s = pd.Series(r.get("acc", []), name=f"G{gen_num}-Ind{idx_in_gen}")
            df_all = pd.concat([df_all, s], axis=1)
        best_col = df_all.max().idxmax()
        best_val = df_all[best_col].max()
        m1, m2, m3 = st.columns(3)
        m1.metric("Melhor acurácia", f"{best_val:.4f}", best_col)
        m2.metric("Indivíduos completos", len(runs_complete))
        m3.metric("Gerações iniciadas", len(all_gens))
else:
    st.info("Aguardando avaliações do Algoritmo Genético...")

st.divider()

# ─── 5. Epsilon por round ────────────────────────────────────────────────────

st.subheader("🔒 Privacidade: Epsilon (ε) × Round")

# Lê epsilon das avaliações do AG (curves_history)
opt_history = load_curves_history(only_goal="optimization")
if _campaign_start and opt_history:
    opt_history = {k: v for k, v in opt_history.items() if v.get("started", "") >= _campaign_start}
opt_runs_eps = sorted(
    # Mostra todos os runs com ao menos 1 ponto (completos e em progresso)
    [(rid, r) for rid, r in opt_history.items() if len(r.get("epsilon", [])) >= 1],
    key=lambda x: x[1].get("started", "")
)

# Epsilon do indivíduo em andamento
live_eps_series = None
live_eps_rid = ""
if live_progress and live_progress.get("goal") == "optimization" and live_progress.get("rs_epsilon"):
    live_eps_rid = live_progress.get("run_id", "live")
    live_eps_series = pd.Series(live_progress["rs_epsilon"], name=f"🔄 Em andamento [{live_eps_rid[:6]}]")

if opt_runs_eps or live_eps_series is not None:
    pop_size_eps = pop_size_sidebar
    total_rounds_eps = live_progress.get("total_rounds", 20) if live_progress else 20

    # Agrupa por geração
    gens_eps = {}
    for i, (rid, r) in enumerate(opt_runs_eps):
        gen_num = i // pop_size_eps + 1
        gens_eps.setdefault(gen_num, []).append((i, rid, r))

    live_gen_eps = len(opt_runs_eps) // pop_size_eps + 1
    all_gens_eps = sorted(set(list(gens_eps.keys()) + ([live_gen_eps] if live_eps_series is not None else [])))

    # Dropdown
    eps_gen_labels = []
    for g in all_gens_eps:
        is_cur = live_eps_series is not None and g == live_gen_eps
        n_done = sum(1 for _, _, r in gens_eps.get(g, []) if len(r.get("epsilon", [])) >= total_rounds_eps)
        n_total = len(gens_eps.get(g, []))
        suffix = " 🔄" if is_cur else " ✅"
        eps_gen_labels.append(f"Geração {g}{suffix} ({n_done}/{pop_size_eps} completos, {n_total} avaliando)")

    selected_eps_label = st.selectbox("Selecionar geração ", eps_gen_labels, index=len(eps_gen_labels) - 1)
    selected_eps_gen = all_gens_eps[eps_gen_labels.index(selected_eps_label)]

    rids_in_eps_chart = {rid for _, rid, _ in gens_eps.get(selected_eps_gen, [])}
    is_cur_eps = live_eps_series is not None and selected_eps_gen == live_gen_eps

    eps_df = pd.DataFrame()
    summary = []
    for i, rid, r in gens_eps.get(selected_eps_gen, []):
        idx_in_gen = i % pop_size_eps + 1
        eps_list = r.get("epsilon", [])
        is_done = len(eps_list) >= total_rounds_eps
        tag = "✅" if is_done else "🔄"
        s = pd.Series(eps_list, name=f"Ind {idx_in_gen} {tag} [{rid[:6]}]")
        eps_df = pd.concat([eps_df, s], axis=1)
        summary.append({
            "Indivíduo": f"{idx_in_gen} {tag}",
            "ε inicial": round(eps_list[0], 4) if eps_list else None,
            "ε final":   round(eps_list[-1], 4) if eps_list else None,
            "Rounds":    len(eps_list),
        })

    # Adiciona live series apenas se o run atual não está já no gráfico
    if is_cur_eps and live_eps_rid not in rids_in_eps_chart:
        eps_df = pd.concat([eps_df, live_eps_series], axis=1)

    if not eps_df.empty:
        eps_df.index.name = "Round"
        st.line_chart(eps_df)

    if summary:
        st.dataframe(pd.DataFrame(summary), use_container_width=True, hide_index=True)
else:
    # Fallback: arquivos HDF5 ou live progress
    if show_all:
        all_eps = load_all_epsilon_files()
        if all_eps:
            eps_df = pd.DataFrame()
            for label, d in all_eps.items():
                s = pd.Series(d["epsilon"], index=d["rounds"], name=label)
                eps_df = pd.concat([eps_df, s], axis=1)
            eps_df.index.name = "Round"
            st.line_chart(eps_df)
        else:
            st.info("Nenhum dado de epsilon encontrado.")
    else:
        fname_eps, rounds, eps, sigma = load_latest_epsilon()
        if eps:
            st.caption(f"Arquivo: `{fname_eps}` | σ = {sigma}")
            ec1, ec2 = st.columns([3, 1])
            with ec1:
                df_eps = pd.DataFrame({"ε": eps}, index=rounds)
                df_eps.index.name = "Round"
                st.line_chart(df_eps)
            with ec2:
                st.metric("ε inicial", f"{eps[0]:.4f}")
                st.metric("ε final",   f"{eps[-1]:.4f}")
                st.metric("Δε",        f"+{eps[-1] - eps[0]:.4f}")
                if sigma:
                    st.metric("σ usado", f"{sigma:.2f}")
        else:
            st.info("Nenhum arquivo de epsilon encontrado.")

st.divider()

# ─── 4. Melhor resultado da otimização ──────────────────────────────────────

st.subheader("🏆 Melhor Configuração Encontrada")

# Painel: indivíduo sendo avaliado agora
_live_now = load_live_progress()
if _live_now and _live_now.get("goal") == "optimization":
    _cur_round = _live_now.get("round", 0)
    _tot_round = _live_now.get("total_rounds", 0)
    _cur_acc   = _live_now["rs_test_acc"][-1]  if _live_now.get("rs_test_acc")  else None
    _cur_eps   = _live_now["rs_epsilon"][-1]   if _live_now.get("rs_epsilon")   else None
    _cur_rid   = _live_now.get("run_id", "")
    _cur_ts    = _live_now.get("timestamp", "")
    with st.container(border=True):
        st.caption(
            f"🔄 Avaliando agora — run `{_cur_rid[:8]}` · "
            f"round {_cur_round}/{_tot_round} · `{_cur_ts[:19]}`"
        )
        _pc1, _pc2, _pc3 = st.columns(3)
        if _cur_acc is not None:
            _pc1.metric("Acurácia atual",  f"{_cur_acc:.4f}")
        if _cur_eps is not None:
            _pc2.metric("ε acumulado",     f"{_cur_eps:.4f}")
        if _cur_acc is not None and _cur_eps is not None:
            _pc3.metric("Fitness parcial", f"{_cur_acc - 0.1 * _cur_eps:.4f}")
        if _tot_round > 0:
            st.progress(_cur_round / _tot_round,
                        text=f"Round {_cur_round}/{_tot_round}")

# Deriva o melhor indivíduo em tempo real do histórico de curvas
_live_history = load_curves_history(only_goal="optimization")
# Filtra apenas as entradas da campanha atual (ignora runs históricas antigas)
if _campaign_start and _live_history:
    _live_history = {
        k: v for k, v in _live_history.items()
        if v.get("started", "") >= _campaign_start
    }
live_best = None
if _live_history:
    _candidates = [(rid, r) for rid, r in _live_history.items() if r.get("acc")]
    if _candidates:
        def _fitness(r):
            acc = max(r["acc"]) if r.get("acc") else 0
            eps = r["epsilon"][-1] if r.get("epsilon") else 0
            return acc - 0.1 * eps
        best_rid, best_r = max(_candidates, key=lambda x: _fitness(x[1]))
        live_best = {
            "best_accuracy":    max(best_r["acc"]),
            "best_epsilon":     best_r["epsilon"][-1] if best_r.get("epsilon") else None,
            "best_fitness":     _fitness(best_r),
            "run_id":           best_rid,
            "updated":          best_r.get("updated", ""),
            "sigma_per_client": best_r.get("sigma_per_client"),
        }

if live_best:
    st.caption(f"🔴 Ao vivo — melhor run `{live_best['run_id'][:8]}` · `{live_best['updated'][:19]}`")
    r1, r2, r3 = st.columns(3)
    r1.metric("Acurácia",  f"{live_best['best_accuracy']:.4f}")
    r2.metric("ε final",   f"{live_best['best_epsilon']:.4f}" if live_best['best_epsilon'] is not None else "—")
    r3.metric("Fitness",   f"{live_best['best_fitness']:.4f}")

    spc = live_best.get("sigma_per_client")
    if spc:
        st.markdown("**σ por cliente (melhor indivíduo)**")
        df_spc = pd.DataFrame([
            {"Cliente": i, "σ": round(float(v), 4)}
            for i, v in enumerate(spc)
        ])
        s1, s2, s3 = st.columns(3)
        s1.metric("σ mín", f"{float(np.min(spc)):.4f}")
        s2.metric("σ médio", f"{float(np.mean(spc)):.4f}")
        s3.metric("σ máx", f"{float(np.max(spc)):.4f}")
        st.markdown("**σ por cliente:**")
        st.dataframe(df_spc, use_container_width=True, hide_index=True)
    else:
        st.caption("σ por cliente disponível a partir da próxima execução")

elif opt_result and not _campaign_start:
    st.caption(f"Último resultado salvo: `{opt_result['_file']}`")
    r1, r2, r3 = st.columns(3)
    r1.metric("Acurácia",    f"{opt_result['best_accuracy']:.4f}")
    r2.metric("ε final",     f"{opt_result['best_epsilon']:.4f}")
    r3.metric("Fitness",     f"{opt_result['best_fitness']:.4f}")

    s1, s2, s3 = st.columns(3)
    sigma_map = opt_result.get('sigma_mapping')
    best_sigmas = opt_result.get('best_sigma', [])
    if sigma_map:
        s1.metric("σ low  (datasets pequenos)", f"{sigma_map['low']:.4f}")
        s2.metric("σ mid  (datasets médios)",   f"{sigma_map['mid']:.4f}")
        s3.metric("σ high (datasets grandes)",  f"{sigma_map['high']:.4f}")
    elif best_sigmas:
        s1.metric("σ mín", f"{float(np.min(best_sigmas)):.4f}")
        s2.metric("σ médio", f"{float(np.mean(best_sigmas)):.4f}")
        s3.metric("σ máx", f"{float(np.max(best_sigmas)):.4f}")

    with st.expander("👥 Sigma por cliente" if not sigma_map else "👥 Grupos de clientes"):
        cg = opt_result.get("client_groups", {})
        if cg:
            g1, g2, g3 = st.columns(3)
            g1.markdown(f"**Low ({len(cg.get('low',[]))} clientes)**\n\n`{cg.get('low','')}`")
            g2.markdown(f"**Mid ({len(cg.get('mid',[]))} clientes)**\n\n`{cg.get('mid','')}`")
            g3.markdown(f"**High ({len(cg.get('high',[]))} clientes)**\n\n`{cg.get('high','')}`")
        elif best_sigmas:
            spc = opt_result.get('sigma_per_client', {})
            df_sigma = pd.DataFrame([
                {"Cliente": int(k), "σ": round(v, 4)}
                for k, v in sorted(spc.items(), key=lambda x: int(x[0]))
            ])
            st.dataframe(df_sigma, use_container_width=True, hide_index=True)

    with st.expander("⚙️ Config do experimento"):
        st.json(opt_result.get("config", {}))

else:
    st.info("Aguardando conclusão da primeira avaliação...")

st.divider()

# ─── 5. Log ao vivo ──────────────────────────────────────────────────────────

if show_log and log_path:
    st.subheader("📋 Log ao vivo")
    with open(log_path, "r", errors="ignore") as f:
        lines = f.readlines()
    skip = {"tensorflow", "oneDNN", "libcudart", "cudart_stub", "cuda_blas",
            "I tensorflow", "W tensorflow", "E tensorflow", "DeprecationWarning"}
    filtered = [l for l in lines if not any(s in l for s in skip)]
    st.text_area("", "".join(filtered[-300:]), height=400)

# ─── Auto-refresh ─────────────────────────────────────────────────────────────

st.caption(
    f"🔄 Última atualização: {datetime.now().strftime('%H:%M:%S')} "
    f"— próximo refresh em {refresh}s"
)
time.sleep(refresh)
st.rerun()
