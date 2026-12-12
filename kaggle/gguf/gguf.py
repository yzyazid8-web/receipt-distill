"""Fusion de l'adapter, conversion GGUF, quantification et matrice de qualité (Kaggle, GPU T4).

Phase matrice : {F16, Q8_0, Q4_K_M} x {sans contrainte, avec grammaire} sur la validation.
Phase controle : la configuration retenue, une seule fois sur le test.
Avant l'envoi : choisir PHASE, commiter et pousser (le code est installé depuis GitHub).
Envoi : uvx --with six --from "kaggle>=2.2.5" kaggle kernels push -p kaggle/gguf
"""

import json
import os
import random
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

DEPOT = "https://github.com/yzyazid8-web/receipt-distill"
REVISION = "entrainement"  # branche du dépôt installée sur Kaggle
LLAMA_CPP = "https://github.com/ggml-org/llama.cpp"
TAG_LLAMA = "b12977"  # commit de la release v1.1.1 ; même tag que les binaires Windows

PHASE = "matrice"  # matrice | controle
QUANT_RETENU = "Q8_0"  # Q4_K_M écarté : il ajoute des sous-totaux (voir docs/decisions.md)
CONTRAINTE_RETENUE = True

if Path("/kaggle").exists():
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", f"receipt-distill @ git+{DEPOT}@{REVISION}"],
        check=True,
    )

import torch  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig  # noqa: E402

from receipt_distill.contrainte import conforme, schema_reponse  # noqa: E402
from receipt_distill.donnees.cord import lire_hub  # noqa: E402
from receipt_distill.eleve import CONSIGNE  # noqa: E402
from receipt_distill.evaluation.metriques import agreger  # noqa: E402
from receipt_distill.evaluation.rapport import evaluer_systeme  # noqa: E402
from receipt_distill.generation import predire  # noqa: E402
from receipt_distill.lora import charger, fusionner  # noqa: E402
from receipt_distill.sequences import FIN, prompt, sequence  # noqa: E402

MODELE = "Qwen/Qwen2.5-1.5B-Instruct"
REVISION_MODELE = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
ADAPTER = "adapter-distillation-lr2e-04.pt"
SORTIE = Path("/kaggle/working")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
TRAVAIL = Path("/tmp/gguf")  # gros fichiers intermédiaires, hors des sorties
LLAMA = Path("/tmp/llama.cpp")
QUANTS = ("F16", "Q8_0", "Q4_K_M")
CONFIG = {
    "tokens_max": 768,
    "contexte": 4096,
    "imatrix_exemples": 200,
    "imatrix_contexte": 1024,
    "graine": 0,
    "port": 8080,
}


# outils


def lancer(commande: list[str], **options) -> None:
    """Exécute une commande en affichant sa ligne ; échoue si elle échoue."""
    print("$", " ".join(map(str, commande)), flush=True)
    subprocess.run(commande, check=True, **options)


def dossier(fichier: str) -> Path:
    """Dossier d'un Dataset Kaggle, trouvé par l'un de ses fichiers."""
    return next(Path("/kaggle/input").rglob(fichier)).parent


def lire_jsonl(chemin: Path) -> list[dict]:
    """Un objet JSON par ligne."""
    return [json.loads(ligne) for ligne in chemin.read_text(encoding="utf-8").splitlines()]


def ecrire_jsonl(chemin: Path, lignes: list[dict]) -> None:
    """Un objet JSON par ligne."""
    chemin.write_text(
        "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in lignes), encoding="utf-8"
    )


# llama.cpp


def compiler_llama() -> str:
    """Clone llama.cpp au tag fixé, compile serveur, quantification et imatrix avec CUDA."""
    lancer(["git", "clone", "-q", "--depth", "1", "--branch", TAG_LLAMA, LLAMA_CPP, str(LLAMA)])
    # CMake ne trouve pas libcuda.so sur l'image Kaggle : sans VMM, llama.cpp n'en a pas besoin
    lancer(
        ["cmake", "-S", str(LLAMA), "-B", str(LLAMA / "build"), "-DGGML_CUDA=ON"]
        + ["-DCMAKE_CUDA_ARCHITECTURES=75", "-DLLAMA_CURL=OFF", "-DCMAKE_BUILD_TYPE=Release"]
        + ["-DGGML_CUDA_NO_VMM=ON"]
    )
    lancer(
        ["cmake", "--build", str(LLAMA / "build"), "--config", "Release", "-j", "4"]
        + ["--target", "llama-server", "llama-quantize", "llama-imatrix"]
    )
    # paquet gguf du même tag, pour le script de conversion (sans le fichier de dépendances de
    # llama.cpp, qui réinstallerait torch en version CPU)
    lancer([sys.executable, "-m", "pip", "install", "-q", str(LLAMA / "gguf-py")])
    lancer([sys.executable, "-m", "pip", "install", "-q", "sentencepiece", "protobuf"])
    return TAG_LLAMA


def binaire(nom: str) -> str:
    """Chemin d'un exécutable compilé."""
    return str(LLAMA / "build" / "bin" / nom)


class Serveur:
    """llama-server sur un GGUF, tout sur GPU ; arrêté à la sortie du bloc with."""

    def __init__(self, gguf: Path) -> None:
        self.gguf = gguf
        self.url = f"http://127.0.0.1:{CONFIG['port']}"

    def __enter__(self) -> "Serveur":
        self.journal = (SORTIE / f"serveur-{self.gguf.stem}.log").open("w")
        self.processus = subprocess.Popen(
            [binaire("llama-server"), "-m", str(self.gguf), "-ngl", "99"]
            + ["-c", str(CONFIG["contexte"]), "--host", "127.0.0.1", "--port", str(CONFIG["port"])]
            + ["-np", "1"],
            stdout=self.journal,
            stderr=subprocess.STDOUT,
        )
        for _ in range(300):
            if self.processus.poll() is not None:
                break
            try:
                with urllib.request.urlopen(f"{self.url}/health") as r:
                    if r.status == 200:
                        return self
            except OSError:
                pass
            time.sleep(1)
        raise RuntimeError(f"llama-server ne répond pas : voir {self.journal.name}")

    def __exit__(self, *_) -> None:
        self.processus.terminate()
        self.processus.wait()
        self.journal.close()

    def completer(self, ids: list[int], schema: dict | None) -> dict:
        """Génération greedy à partir des tokens du prompt (aucun chat template côté serveur)."""
        corps = {
            "prompt": ids,
            "n_predict": CONFIG["tokens_max"],
            "temperature": 0,
            "top_k": 1,
            "repeat_penalty": 1.0,
            "stop": [FIN],
            "cache_prompt": False,
        }
        if schema is not None:
            corps["json_schema"] = schema
        requete = urllib.request.Request(
            f"{self.url}/completion",
            data=json.dumps(corps).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(requete, timeout=600) as r:
            return json.load(r)


# fusion, conversion, quantification


def fusionner_adapter(tok, adapter: Path, recus: list[dict], sortie: Path) -> dict:
    """Fusionne W + (alpha/r) B A en fp16 ; contrôle logits et réponses avant et après."""
    modele = AutoModelForCausalLM.from_pretrained(
        MODELE, revision=REVISION_MODELE, dtype=torch.float16
    ).to(DEVICE)
    meta = charger(modele, adapter)
    modele.to(DEVICE).eval()
    fin_id = tok.convert_tokens_to_ids(FIN)
    temoins = recus[:3]
    prompts = [torch.tensor([prompt(tok, CONSIGNE, r["texte"])], device=DEVICE) for r in temoins]

    avant, reponses_avant = (
        dernier_logits(modele, prompts),
        predire(modele, tok, CONSIGNE, temoins, fin_id, 3),
    )
    fusionner(modele)
    apres, reponses_apres = (
        dernier_logits(modele, prompts),
        predire(modele, tok, CONSIGNE, temoins, fin_id, 3),
    )
    controle = {
        "adapter": meta,
        "ecart_logits_max": max(
            (a - b).abs().max().item() for a, b in zip(avant, apres, strict=True)
        ),
        "reponses_identiques": sum(
            a["reponse"] == b["reponse"]
            for a, b in zip(reponses_avant, reponses_apres, strict=True)
        ),
        "temoins": len(temoins),
    }
    print("fusion :", controle, flush=True)
    if PHASE == "matrice":
        # point de comparaison du GGUF F16 : mêmes poids, mêmes prompts, sans llama.cpp
        predictions = predire(modele, tok, CONSIGNE, recus, fin_id)
        ecrire_jsonl(SORTIE / "predictions-hf-validation.jsonl", predictions)
        controle["hf_validation"] = mesurer(predictions, recus)
        print("modèle fusionné, Hugging Face :", controle["hf_validation"], flush=True)
    # sans cela, la conversion copie dans le GGUF la pénalité 1.1 et le sampling de Qwen
    modele.generation_config = GenerationConfig(
        eos_token_id=fin_id, pad_token_id=tok.pad_token_id, do_sample=False
    )
    modele.save_pretrained(sortie)
    tok.save_pretrained(sortie)
    del modele
    if DEVICE == "cuda":
        torch.cuda.empty_cache()
    return controle


@torch.inference_mode()
def dernier_logits(modele, prompts: list[torch.Tensor]) -> list[torch.Tensor]:
    """Logits du dernier token de chaque prompt (prédiction du premier token de la réponse)."""
    return [modele(p).logits[0, -1].float() for p in prompts]


def calibration(tok, chemin: Path) -> int:
    """Texte de l'imatrix : exemples d'entraînement (prompt et réponse), jamais validation ni test."""
    exemples = lire_jsonl(dossier("distillation.jsonl") / "distillation.jsonl")
    tires = random.Random(CONFIG["graine"]).sample(exemples, CONFIG["imatrix_exemples"])
    textes = [
        tok.decode(sequence(tok, CONSIGNE, e["texte"], e["cible"])["input_ids"]) for e in tires
    ]
    chemin.write_text("\n".join(textes), encoding="utf-8")
    return len(tires)


def produire_ggufs(tok, recus_validation: list[dict]) -> dict:
    """Modèle fusionné, puis GGUF F16, imatrix, Q8_0 et Q4_K_M ; tailles notées."""
    TRAVAIL.mkdir(parents=True, exist_ok=True)
    fusionne = TRAVAIL / "fusionne"
    bilan: dict = {
        "fusion": fusionner_adapter(tok, dossier(ADAPTER) / ADAPTER, recus_validation, fusionne)
    }
    f16 = TRAVAIL / "eleve-F16.gguf"
    lancer(
        [sys.executable, str(LLAMA / "convert_hf_to_gguf.py"), str(fusionne)]
        + ["--outtype", "f16", "--outfile", str(f16)]
    )
    texte = TRAVAIL / "calibration.txt"
    bilan["imatrix_exemples"] = calibration(tok, texte)
    imatrix = SORTIE / "imatrix.gguf"
    lancer(
        [binaire("llama-imatrix"), "-m", str(f16), "-f", str(texte), "-o", str(imatrix)]
        + ["-ngl", "99", "-c", str(CONFIG["imatrix_contexte"]), "--parse-special"]
    )
    ggufs = {"F16": f16}
    for quant in ("Q8_0", "Q4_K_M"):
        ggufs[quant] = SORTIE / f"eleve-{quant}.gguf"
        options = ["--imatrix", str(imatrix)] if quant == "Q4_K_M" else []
        lancer([binaire("llama-quantize"), *options, str(f16), str(ggufs[quant]), quant])
    bilan["tailles_mo"] = {q: round(p.stat().st_size / 1e6, 1) for q, p in ggufs.items()}
    bilan["ggufs"] = {q: str(p) for q, p in ggufs.items()}
    return bilan


def exporter_grammaire(reponse: dict) -> None:
    """Schéma JSON et grammaire GBNF que le serveur en a tirée, versionnés ensuite dans le dépôt."""
    schema = json.dumps(schema_reponse(), ensure_ascii=False, indent=1)
    (SORTIE / "schema_reponse.json").write_text(schema, encoding="utf-8")
    grammaire = reponse["generation_settings"]["grammar"]
    (SORTIE / "reponse.gbnf").write_text(grammaire, encoding="utf-8")


# génération et métriques


def generer(serveur: Serveur, tok, recus: list[dict], contraint: bool) -> tuple[list[dict], dict]:
    """Réponses d'une configuration, avec débits moyens (GPU : indicatifs seulement)."""
    schema = schema_reponse() if contraint else None
    predictions, debits = [], {"prompt": [], "generation": []}
    debut = time.perf_counter()
    for r in recus:
        reponse = serveur.completer(prompt(tok, CONSIGNE, r["texte"]), schema)
        predictions.append({"id": r["id"], "reponse": reponse["content"]})
        debits["prompt"].append(reponse["timings"]["prompt_per_second"])
        debits["generation"].append(reponse["timings"]["predicted_per_second"])
    if contraint:
        exporter_grammaire(reponse)
    mesures = {
        "duree_s": round(time.perf_counter() - debut, 1),
        "tokens_s_prompt": round(sum(debits["prompt"]) / len(recus), 1),
        "tokens_s_generation": round(sum(debits["generation"]) / len(recus), 1),
    }
    return predictions, mesures


def mesurer(predictions: list[dict], recus: list[dict]) -> dict:
    """Métriques de la tâche (mêmes fonctions que l'évaluation), plus la conformité au schéma."""
    bilans, _ = evaluer_systeme({p["id"]: p["reponse"] for p in predictions}, recus)
    agregat = agreger(bilans)
    cles = (
        "f1_donut",
        "f1_donut_quantites",
        "ted_acc",
        "f1_champs",
        "f1_articles",
        "total_correct",
        "recu_correct",
        "json_valide",
        "json_sans_nettoyage",
    )
    metriques = {c: round(float(agregat[c]), 4) for c in cles}
    metriques["conforme_schema"] = sum(conforme(p["reponse"]) for p in predictions) / len(
        predictions
    )
    return metriques


# programme


def main() -> None:
    """Phase matrice (validation) ou controle (test, configuration retenue)."""
    commit = subprocess.run(
        ["git", "ls-remote", DEPOT, REVISION], capture_output=True, text=True, check=True
    ).stdout.split()[0]
    tag = compiler_llama()
    print(f"phase {PHASE}, code {commit[:7]}, llama.cpp {tag}", flush=True)
    tok = AutoTokenizer.from_pretrained(MODELE, revision=REVISION_MODELE)
    recus_validation = list(lire_hub("validation"))
    bilan = {"phase": PHASE, "code": commit, "llama_cpp": tag, "config": CONFIG}
    bilan |= produire_ggufs(tok, recus_validation)

    if PHASE == "matrice":
        jeux = {"validation": recus_validation}
        configurations = [(q, c) for q in QUANTS for c in (False, True)]
    else:
        jeux = {"test": lire_jsonl(dossier("test.jsonl") / "test.jsonl")}
        configurations = [(QUANT_RETENU, CONTRAINTE_RETENUE)]

    bilan["resultats"] = []
    for quant in dict.fromkeys(q for q, _ in configurations):
        with Serveur(Path(bilan["ggufs"][quant])) as serveur:
            for q, contraint in configurations:
                if q != quant:
                    continue
                for jeu, recus in jeux.items():
                    nom = f"{quant}-{'contraint' if contraint else 'libre'}-{jeu}"
                    predictions, mesures = generer(serveur, tok, recus, contraint)
                    ecrire_jsonl(SORTIE / f"predictions-{nom}.jsonl", predictions)
                    ligne = {"quant": quant, "contraint": contraint, "jeu": jeu}
                    ligne |= mesures | mesurer(predictions, recus)
                    bilan["resultats"].append(ligne)
                    print(ligne, flush=True)
                    (SORTIE / "bilan.json").write_text(
                        json.dumps(bilan, ensure_ascii=False, indent=1), encoding="utf-8"
                    )
    (SORTIE / "bilan.json").write_text(
        json.dumps(bilan, ensure_ascii=False, indent=1), encoding="utf-8"
    )


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    main()
