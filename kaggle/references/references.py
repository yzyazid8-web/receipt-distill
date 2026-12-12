"""Références avant entraînement (Kaggle, GPU T4) : élèves de base et test de mémorisation.

Envoi : uvx --with six --from "kaggle>=2.2.5" kaggle kernels push -p kaggle/references
Sorties : prédictions au format unique {id, reponse}, mémorisation, métadonnées.
"""

import json
import subprocess
import sys
import time
from pathlib import Path

DEPOT = "https://github.com/yzyazid8-web/receipt-distill"
REVISION = "main"  # branche du dépôt installée sur Kaggle

# installation du paquet du projet, depuis GitHub : le code évalué est celui du dépôt
subprocess.run(
    [sys.executable, "-m", "pip", "install", "-q", f"receipt-distill @ git+{DEPOT}@{REVISION}"],
    check=True,
)

import torch  # noqa: E402
import transformers  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

from receipt_distill.conversation import messages  # noqa: E402
from receipt_distill.donnees.cord import lire_hub  # noqa: E402
from receipt_distill.donnees.synthetique import generer_lot  # noqa: E402
from receipt_distill.donnees.vocabulaire import construire  # noqa: E402
from receipt_distill.evaluation.memorisation import couper, part_reproduite, resumer  # noqa: E402
from receipt_distill.professeur import consigne_depuis  # noqa: E402

MODELES = {"0.5b": "Qwen/Qwen2.5-0.5B-Instruct", "1.5b": "Qwen/Qwen2.5-1.5B-Instruct"}
PARTIES = ("validation", "test")
LOT = 8  # reçus générés ensemble
JETONS_MAX = 1536  # les cibles dépassent parfois 1 000 tokens : ne pas couper le JSON
SORTIE = Path("/kaggle/working")


# génération


def charger_modele(nom: str) -> tuple[AutoTokenizer, AutoModelForCausalLM]:
    """Tokenizer (remplissage à gauche, nécessaire en génération par lots) et modèle en fp16."""
    tok = AutoTokenizer.from_pretrained(nom, padding_side="left")
    modele = AutoModelForCausalLM.from_pretrained(nom, torch_dtype=torch.float16, device_map="cuda")
    modele.eval()
    return tok, modele


@torch.inference_mode()
def generer(tok, modele, entrees: list[list[int]], jetons_max: int) -> tuple[list[list[int]], int]:
    """Décodage glouton par lots de tokens ; renvoie les tokens générés de chaque entrée et leur total."""
    # tri par longueur : des lots homogènes gaspillent moins de remplissage
    ordre = sorted(range(len(entrees)), key=lambda i: len(entrees[i]))
    sorties: dict[int, list[int]] = {}
    total = 0
    for debut in range(0, len(ordre), LOT):
        indices = ordre[debut : debut + LOT]
        lot = [{"input_ids": entrees[i]} for i in indices]
        entree = tok.pad(lot, padding=True, return_tensors="pt").to("cuda")
        genere = modele.generate(
            **entree,
            max_new_tokens=jetons_max,
            do_sample=False,
            # sinon generate() reprend la pénalité 1.1 du generation_config de Qwen, même en greedy
            repetition_penalty=1.0,
            pad_token_id=tok.pad_token_id,
        )
        for i, ligne in zip(indices, genere[:, entree["input_ids"].shape[1] :], strict=True):
            ids = [t for t in ligne.tolist() if t != tok.pad_token_id]
            sorties[i] = ids
            total += len(ids)
    return [sorties[i] for i in range(len(entrees))], total


def predire(tok, modele, systeme: str, recus: list[dict]) -> tuple[list[dict], dict]:
    """Prédictions au format unique, avec la même consigne et les mêmes messages que le professeur."""
    # chat template de Qwen en texte, puis tokens (ses balises spéciales sont reconnues)
    invites = [
        tok(
            tok.apply_chat_template(
                messages(systeme, r["texte"]), tokenize=False, add_generation_prompt=True
            ),
            add_special_tokens=False,
        )["input_ids"]
        for r in recus
    ]
    debut = time.perf_counter()
    ids, jetons = generer(tok, modele, invites, JETONS_MAX)
    duree = time.perf_counter() - debut
    predictions = [
        {"id": r["id"], "reponse": tok.decode(x, skip_special_tokens=True)}
        for r, x in zip(recus, ids, strict=True)
    ]
    return predictions, {
        "duree_s": round(duree, 1),
        "jetons": jetons,
        "jetons_par_s": round(jetons / duree, 1),
    }


def memorisation(tok, modele, recus: list[dict]) -> tuple[dict, list[float]]:
    """Début du texte brut donné sans consigne ; part de la suite reproduite mot pour mot."""
    # le début est passé en tokens : re-tokeniser un texte coupé changerait les tokens à la coupure
    coupes = [couper(tok(r["texte"])["input_ids"]) for r in recus]
    generes, _ = generer(tok, modele, [d for d, _ in coupes], max(len(s) for _, s in coupes))
    parts = [part_reproduite(s, g) for (_, s), g in zip(coupes, generes, strict=True)]
    return resumer(parts), parts


def ecrire_jsonl(chemin: Path, lignes: list[dict]) -> None:
    """Un objet JSON par ligne."""
    chemin.parent.mkdir(parents=True, exist_ok=True)
    chemin.write_text(
        "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in lignes), encoding="utf-8"
    )


# programme


def main() -> None:
    """Prédictions des deux élèves de base, puis mémorisation sur CORD test et sur le synthétique."""
    train = list(lire_hub("train"))
    systeme = consigne_depuis(train)
    recus = {p: list(lire_hub(p)) for p in PARTIES}
    temoins = generer_lot(construire(train), 100, graine=0)  # jamais vus par le modèle

    commit = subprocess.run(
        ["git", "ls-remote", DEPOT, REVISION], capture_output=True, text=True, check=True
    ).stdout.split()[0]
    meta: dict = {
        "commit": commit,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "gpu": torch.cuda.get_device_name(0),
        "jetons_max": JETONS_MAX,
        "predictions": {},
    }

    for taille, nom in MODELES.items():
        tok, modele = charger_modele(nom)
        for partie, liste in recus.items():
            predictions, mesure = predire(tok, modele, systeme, liste)
            ecrire_jsonl(
                SORTIE / "predictions" / f"eleve-base-{taille}-{partie}.jsonl", predictions
            )
            meta["predictions"][f"{taille}-{partie}"] = mesure
            print(taille, partie, mesure, flush=True)
        if taille == "1.5b":
            # contamination : CORD (public depuis 2019) contre des reçus jamais vus
            cord, parts_cord = memorisation(tok, modele, recus["test"])
            synth, parts_synth = memorisation(tok, modele, temoins)
            meta["memorisation"] = {"cord_test": cord, "synthetique": synth}
            meta["memorisation_par_recu"] = {"cord_test": parts_cord, "synthetique": parts_synth}
            print("mémorisation", cord, synth, flush=True)
        del modele
        torch.cuda.empty_cache()

    (SORTIE / "meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
