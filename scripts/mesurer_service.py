"""Fait passer des reçus dans llama-server sur cette machine : réponses, latence et mémoire.

Le serveur reçoit les mêmes tokens qu'à l'entraînement, en greedy, avec la grammaire.
"""

import argparse
import json
import platform
import subprocess
import time
import urllib.request
from pathlib import Path
from statistics import quantiles

from transformers import AutoTokenizer

from receipt_distill.contrainte import conforme, schema_reponse
from receipt_distill.eleve import CONSIGNE
from receipt_distill.evaluation.rapport import lire_jsonl
from receipt_distill.sequences import FIN, prompt

MODELE = "Qwen/Qwen2.5-1.5B-Instruct"
REVISION_MODELE = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
PORT = 8089

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--gguf", type=Path, required=True)
parser.add_argument("--recus", type=Path, default=Path("data/cord/validation.jsonl"))
parser.add_argument(
    "--nombre", type=int, help="nombre de reçus, en tête de fichier (défaut : tous)"
)
parser.add_argument("--threads", type=int, default=4, help="un par cœur physique")
parser.add_argument("--cache", action="store_true", help="réutilise la consigne déjà calculée")
parser.add_argument("--reprendre", action="store_true", help="garde les reçus déjà mesurés")
parser.add_argument("--nom", required=True, help="nom des fichiers de sortie")
parser.add_argument(
    "--serveur", type=Path, default=Path("data/outils/llama-b12977/llama-server.exe")
)
parser.add_argument("--sortie", type=Path, default=Path("data/service"))
args = parser.parse_args()


def completer(ids: list[int]) -> dict:
    """Génération greedy contrainte, à partir des tokens du prompt."""
    corps = {
        "prompt": ids,
        "n_predict": 768,
        "temperature": 0,
        "top_k": 1,
        "repeat_penalty": 1.0,
        "stop": [FIN],
        "cache_prompt": args.cache,
        "json_schema": schema_reponse(),
    }
    requete = urllib.request.Request(
        f"http://127.0.0.1:{PORT}/completion",
        data=json.dumps(corps).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(requete, timeout=600) as r:
        return json.load(r)


def attendre(processus: subprocess.Popen) -> None:
    """Attend que le modèle soit chargé ; échoue si le serveur s'est arrêté."""
    for _ in range(180):
        if processus.poll() is not None:
            break
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health"):
                return
        except OSError:
            time.sleep(1)
    raise RuntimeError(f"llama-server ne répond pas : voir {journal.name}")


def centiles(valeurs: list[float]) -> dict[str, float]:
    """Médiane, 95e centile et maximum."""
    c = quantiles(valeurs, n=100, method="inclusive")
    return {"p50": round(c[49], 2), "p95": round(c[94], 2), "max": round(max(valeurs), 2)}


tok = AutoTokenizer.from_pretrained(MODELE, revision=REVISION_MODELE)
recus = lire_jsonl(args.recus)[: args.nombre]
args.sortie.mkdir(parents=True, exist_ok=True)
reponses = args.sortie / f"{args.nom}.jsonl"
suivi = args.sortie / f"{args.nom}-mesures.jsonl"  # une ligne par reçu, pour reprendre
mesures: list[dict] = lire_jsonl(suivi) if args.reprendre else []
faits = {m["id"] for m in mesures}
mode = "a" if args.reprendre else "w"
journal = (args.sortie / f"{args.nom}.log").open("w", encoding="utf-8")
serveur = subprocess.Popen(
    [str(args.serveur), "-m", str(args.gguf), "-c", "4096", "-np", "1", "-t", str(args.threads)]
    + ["--host", "127.0.0.1", "--port", str(PORT)],
    stdout=journal,
    stderr=subprocess.STDOUT,
)
try:
    attendre(serveur)
    completer(prompt(tok, CONSIGNE, recus[0]["texte"]))  # première requête, non mesurée
    with reponses.open(mode, encoding="utf-8") as f, suivi.open(mode, encoding="utf-8") as g:
        for i, r in enumerate(recus, 1):
            if r["id"] in faits:
                continue
            debut = time.perf_counter()
            reponse = completer(prompt(tok, CONSIGNE, r["texte"]))
            duree = time.perf_counter() - debut
            t = reponse["timings"]
            mesure = {
                "id": r["id"],
                "latence_s": duree,
                "tokens_prompt": t["prompt_n"],
                "tokens_generes": t["predicted_n"],
                "tokens_s_prompt": t["prompt_per_second"],
                "tokens_s_generation": t["predicted_per_second"],
                "conforme": conforme(reponse["content"]),
            }
            mesures.append(mesure)
            ligne = {"id": r["id"], "reponse": reponse["content"]}
            f.write(json.dumps(ligne, ensure_ascii=False) + "\n")
            g.write(json.dumps(mesure) + "\n")
            f.flush()
            g.flush()
            print(f"{i}/{len(recus)} {duree:.1f} s", flush=True)
finally:
    serveur.terminate()
    serveur.wait()
    journal.close()

bilan = {
    "gguf": args.gguf.name,
    "machine": platform.processor(),
    "threads": args.threads,
    "cache": args.cache,
    "recus": len(mesures),
    "taille_mo": round(args.gguf.stat().st_size / 1e6, 1),
    "latence_s": centiles([m["latence_s"] for m in mesures]),
    "tokens_s_prompt": centiles([m["tokens_s_prompt"] for m in mesures]),
    "tokens_s_generation": centiles([m["tokens_s_generation"] for m in mesures]),
    "tokens_generes": centiles([m["tokens_generes"] for m in mesures]),
    "conformes": sum(m["conforme"] for m in mesures),
    "mesures": mesures,
}
(args.sortie / f"{args.nom}.json").write_text(
    json.dumps(bilan, ensure_ascii=False, indent=1), encoding="utf-8"
)
print({k: v for k, v in bilan.items() if k != "mesures"})
