"""
Monitora /tmp/fl_curves_history.json e repara corrupção automática.
Uso: python watch_history.py
     python watch_history.py --interval 10   # checar a cada 10s (padrão: 5s)
"""

import json
import os
import sys
import time
import argparse
from datetime import datetime


HISTORY_FILE = "/tmp/fl_curves_history.json"
BACKUP_FILE  = "/tmp/fl_curves_history.json.bak"


def ts():
    return datetime.now().strftime("%H:%M:%S")


def is_valid(path):
    """Retorna (ok: bool, error: str|None)."""
    if not os.path.exists(path):
        return False, "arquivo não existe"
    if os.path.getsize(path) == 0:
        return False, "arquivo vazio"
    try:
        with open(path, "r", errors="ignore") as f:
            json.load(f)
        return True, None
    except json.JSONDecodeError as e:
        return False, str(e)


def repair(path):
    """
    Tenta reparar o JSON encontrando o fim do primeiro objeto JSON válido
    e truncando o restante.
    Retorna (ok: bool, n_entries: int, message: str).
    """
    with open(path, "r", errors="ignore") as f:
        content = f.read()

    # Encontrar fim do primeiro JSON completo
    brace_count = 0
    valid_end = -1
    for i, c in enumerate(content):
        if c == "{":
            brace_count += 1
        elif c == "}":
            brace_count -= 1
            if brace_count == 0:
                valid_end = i
                break

    if valid_end == -1:
        return False, 0, "não foi possível encontrar um JSON válido no arquivo"

    valid_content = content[:valid_end + 1]

    # Validar antes de salvar
    try:
        data = json.loads(valid_content)
    except json.JSONDecodeError as e:
        return False, 0, f"conteúdo truncado ainda inválido: {e}"

    # Backup do arquivo corrompido
    with open(BACKUP_FILE, "w") as f:
        f.write(content)

    # Salvar versão corrigida
    with open(path, "w") as f:
        f.write(valid_content)

    return True, len(data), f"removidos {len(content) - len(valid_content)} chars extras"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--interval", type=float, default=5.0,
                        help="Intervalo de verificação em segundos (padrão: 5)")
    args = parser.parse_args()

    print(f"[{ts()}] Monitorando {HISTORY_FILE} (intervalo: {args.interval}s)")
    print(f"[{ts()}] Pressione Ctrl+C para parar.\n")

    repairs = 0
    last_size = -1
    last_entries = -1

    while True:
        try:
            ok, err = is_valid(HISTORY_FILE)

            if not ok:
                print(f"[{ts()}] ⚠️  CORRUPÇÃO DETECTADA: {err}")
                repaired, n_entries, msg = repair(HISTORY_FILE)
                if repaired:
                    repairs += 1
                    print(f"[{ts()}] ✅ Reparado ({n_entries} entradas preservadas) — {msg}")
                    print(f"[{ts()}]    Backup salvo em {BACKUP_FILE}")
                else:
                    print(f"[{ts()}] ❌ Reparo falhou: {msg}")
            else:
                size = os.path.getsize(HISTORY_FILE)
                with open(HISTORY_FILE, "r") as f:
                    data = json.load(f)
                n_entries = len(data)

                if n_entries != last_entries or size != last_size:
                    print(f"[{ts()}] ✓  OK — {n_entries} entradas, {size/1024:.1f} KB"
                          f"  (reparos até agora: {repairs})")
                    last_entries = n_entries
                    last_size = size

        except KeyboardInterrupt:
            print(f"\n[{ts()}] Encerrado. Total de reparos: {repairs}")
            sys.exit(0)
        except Exception as e:
            print(f"[{ts()}] Erro inesperado: {e}")

        time.sleep(args.interval)


if __name__ == "__main__":
    main()
