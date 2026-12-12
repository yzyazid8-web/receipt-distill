"""Fine-tuning LoRA de l'élève (Kaggle, GPU T4) : boucle codée à la main, journal, meilleur adapter.

Avant l'envoi : choisir PHASE ci-dessous, commiter et pousser (le code est installé depuis GitHub).
Envoi : uvx --with six --from "kaggle>=2.2.5" kaggle kernels push -p kaggle/entrainement
Sorties, par run : journal.jsonl, adapter.pt (meilleure F1 Donut), prédictions de validation.
Phase evaluation : pas d'entraînement ; les meilleurs adapters (Dataset receipt-distill-evaluation)
génèrent les prédictions du test et du test bruité, évaluées ensuite en local.
"""

import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path

DEPOT = "https://github.com/yzyazid8-web/receipt-distill"
REVISION = "entrainement"  # branche du dépôt installée sur Kaggle

PHASE = "evaluation"  # essai | sweep | ablation | evaluation
LR_RETENU = 2e-4  # retenu après le sweep (meilleure F1 Donut sur la validation)

# installation du paquet du projet, depuis GitHub : le code entraîné est celui du dépôt
# (en local, le paquet est déjà installé : essai de la boucle sur CPU)
if Path("/kaggle").exists():
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", f"receipt-distill @ git+{DEPOT}@{REVISION}"],
        check=True,
    )

# moins de fragmentation de la mémoire GPU (à fixer avant le premier import de torch)
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch  # noqa: E402
import transformers  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

from receipt_distill.donnees.cord import lire_hub  # noqa: E402
from receipt_distill.eleve import CONSIGNE  # noqa: E402
from receipt_distill.evaluation.metriques import agreger  # noqa: E402
from receipt_distill.evaluation.rapport import evaluer_systeme  # noqa: E402
from receipt_distill.generation import predire  # noqa: E402
from receipt_distill.journal import Debut, Epoque, Eval, Fin, Journal, Pas  # noqa: E402
from receipt_distill.lora import charger, compter, injecter, sauvegarder  # noqa: E402
from receipt_distill.optimisation import facteur_lr, steps_par_epoch  # noqa: E402
from receipt_distill.sequences import FIN, assembler, construire, lots, perte  # noqa: E402

MODELE = "Qwen/Qwen2.5-1.5B-Instruct"
REVISION_MODELE = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"  # commit du Hub, fixé
SORTIE = Path("/kaggle/working")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

CONFIG = {
    "r": 16,
    "alpha": 32,
    "dropout": 0.05,
    "lr": 2e-4,
    "warmup": 0.05,
    "epochs": 3,
    "micro_batch": 2,  # 4 dépassait la mémoire du T4 (activations des séquences longues)
    "accumulation": 8,  # batch effectif de 16, inchangé
    "clip": 1.0,
    "weight_decay": 0.0,
    "longueur_max": 1024,
    "seed": 0,
    "journal_tous": 10,
    "eval_tous": 25,
    "lot_generation": 16,
    "tokens_max_generation": 768,
    "gradient_checkpointing": True,  # sans lui, 2 séquences de 1 024 tokens dépassent le T4
    "morceau_logits": 1024,  # logits de la loss par morceaux de positions, recalculés au backward
    "pas_max": None,  # arrêt anticipé (run d'essai)
    "recus_generation": None,  # sous-ensemble de la validation pour la génération (run d'essai)
}

PHASES = {
    # quelques steps : mémoire, débit, journal et génération vérifiés de bout en bout
    "essai": [
        {
            "run": "essai",
            "variante": "distillation",
            "pas_max": 20,
            "eval_tous": 10,
            "recus_generation": 16,
        }
    ],
    "sweep": [
        {"run": f"distillation-lr{lr:.0e}", "variante": "distillation", "lr": lr}
        for lr in (1e-4, 2e-4, 4e-4)
    ],
    "ablation": [{"run": f"reference-lr{LR_RETENU:.0e}", "variante": "reference", "lr": LR_RETENU}],
    # test évalué une seule fois, avec les choix figés sur la validation
    "evaluation": [
        {
            "run": f"{variante}-lr{LR_RETENU:.0e}",
            "adapter": f"adapter-{variante}-lr{LR_RETENU:.0e}.pt",  # Dataset sans sous-dossier
        }
        for variante in ("distillation", "reference")
    ],
}
JEUX_TEST = ("test", "cord_test_bruite")


# données


def dossier_donnees() -> Path:
    """Dossier du Dataset Kaggle, trouvé par son manifeste (le point de montage varie)."""
    return next(Path("/kaggle/input").rglob("manifeste.json")).parent


def dossier_evaluation() -> Path:
    """Dossier du Dataset d'évaluation (adapters, test, test bruité), trouvé par le test bruité."""
    return next(Path("/kaggle/input").rglob("cord_test_bruite.jsonl")).parent


def lire_jsonl(chemin: Path) -> list[dict]:
    """Un objet JSON par ligne."""
    return [json.loads(ligne) for ligne in chemin.read_text(encoding="utf-8").splitlines()]


def ecrire_jsonl(chemin: Path, lignes: list[dict]) -> None:
    """Un objet JSON par ligne."""
    chemin.write_text(
        "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in lignes), encoding="utf-8"
    )


# mémoire


def sonder_memoire(modele, sequences: list[dict], taille: int, pad_id: int, morceau: int) -> float:
    """Pic de mémoire (Go) d'un forward/backward sur les séquences les plus longues : le pire cas.

    Un manque de mémoire apparaît ainsi dès la première minute, pas au milieu d'un run.
    """
    longues = sorted(sequences, key=lambda s: len(s["input_ids"]), reverse=True)[:taille]
    lot = {k: v.to(DEVICE) for k, v in assembler(longues, pad_id).items()}
    with torch.autocast(DEVICE, dtype=torch.float16):
        s, n = perte(modele, lot, morceau)
    (s / n).backward()
    modele.zero_grad(set_to_none=True)
    if DEVICE != "cuda":
        return 0.0
    pic = torch.cuda.max_memory_allocated() / 1e9
    torch.cuda.reset_peak_memory_stats()
    return pic


# évaluation


@torch.no_grad()
def perte_validation(modele, sequences: list[dict], pad_id: int, morceau: int) -> float:
    """Loss moyenne par token de réponse sur la validation, sans génération."""
    modele.eval()
    somme, n = 0.0, 0
    for debut in range(0, len(sequences), 8):
        lot = {k: v.to(DEVICE) for k, v in assembler(sequences[debut : debut + 8], pad_id).items()}
        with torch.autocast(DEVICE, dtype=torch.float16):
            s, k = perte(modele, lot, morceau)
        somme, n = somme + s.item(), n + k
    modele.train()
    return somme / n


def evaluer_generation(
    modele, tok, recus: list[dict], config: dict, fin_id: int
) -> tuple[dict, list[dict]]:
    """Génération sur la validation, puis métriques de la tâche (mêmes fonctions que le harnais)."""
    modele.eval()
    predictions = predire(
        modele,
        tok,
        CONSIGNE,
        recus,
        fin_id,
        config["lot_generation"],
        config["tokens_max_generation"],
    )
    modele.train()
    bilans, _ = evaluer_systeme({p["id"]: p["reponse"] for p in predictions}, recus)
    agregat = agreger(bilans)
    cles = (
        "json_valide",
        "json_sans_nettoyage",
        "f1_donut",
        "f1_donut_quantites",
        "ted_acc",
        "f1_champs",
        "f1_articles",
        "total_correct",
        "recu_correct",
    )
    return {c: float(agregat[c]) for c in cles}, predictions


# un run


def entrainer(
    reglages: dict, donnees: Path, manifeste: dict, commit: str, recus_validation: list[dict]
) -> None:
    """Un run complet : modèle neuf, LoRA, boucle, évaluations, meilleur adapter, journal."""
    config = CONFIG | {k: v for k, v in reglages.items() if k not in ("run", "variante")}
    dossier = SORTIE / reglages["run"]
    dossier.mkdir(parents=True, exist_ok=True)
    journal = Journal(dossier / "journal.jsonl")
    random.seed(config["seed"])
    torch.manual_seed(config["seed"])

    # modèle de base gelé en fp16, adapters LoRA en fp32
    tok = AutoTokenizer.from_pretrained(MODELE, revision=REVISION_MODELE)
    modele = AutoModelForCausalLM.from_pretrained(
        MODELE, revision=REVISION_MODELE, dtype=torch.float16
    ).to(DEVICE)
    if config["gradient_checkpointing"]:
        modele.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    injecter(modele, config["r"], config["alpha"], config["dropout"])
    modele.train()
    parametres = [p for p in modele.parameters() if p.requires_grad]
    fin_id = tok.convert_tokens_to_ids(FIN)

    # séquences : entraînement (variante choisie) et validation (cible de référence)
    exemples = lire_jsonl(donnees / f"{reglages['variante']}.jsonl")
    sequences, exclues = construire(tok, CONSIGNE, exemples, config["longueur_max"])
    validation, _ = construire(
        tok, CONSIGNE, lire_jsonl(donnees / "validation.jsonl"), config["longueur_max"]
    )
    recus_gen = (
        recus_validation[: config["recus_generation"]]
        if config["recus_generation"]
        else recus_validation
    )

    par_epoch = steps_par_epoch(len(sequences), config["micro_batch"], config["accumulation"])
    total = par_epoch * config["epochs"]
    if config["pas_max"]:
        total = min(total, config["pas_max"])
    entrainables, tous = compter(modele)
    memoire_pire_cas = sonder_memoire(
        modele, sequences, config["micro_batch"], tok.pad_token_id, config["morceau_logits"]
    )
    print(f"sonde mémoire : {memoire_pire_cas:.2f} Go au pire cas", flush=True)
    journal.ecrire(
        Debut(
            run=reglages["run"],
            config={
                **config,
                "variante": reglages["variante"],
                "steps": total,
                "steps_par_epoch": par_epoch,
                "entrainables": entrainables,
                "parametres": tous,
                "memoire_pire_cas": memoire_pire_cas,
            },
            modele=MODELE,
            revision=REVISION_MODELE,
            donnees={nom: f["sha256"] for nom, f in manifeste["fichiers"].items()},
            code=commit,
            exemples=len(sequences),
            exclues=exclues,
            gpu=torch.cuda.get_device_name(0) if DEVICE == "cuda" else None,
        )
    )
    print(
        reglages["run"],
        f"{len(sequences)} séquences, {total} steps, {entrainables:,} paramètres entraînables",
        flush=True,
    )

    optimiseur = torch.optim.AdamW(parametres, lr=config["lr"], weight_decay=config["weight_decay"])
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimiseur, lambda p: facteur_lr(p, total, config["warmup"])
    )
    scaler = torch.amp.GradScaler(DEVICE)
    rng = random.Random(config["seed"])

    debut_run = time.perf_counter()
    pas, meilleure_f1, meilleure_epoque = 0, -1.0, None
    fenetre = {"somme": 0.0, "cibles": 0, "tokens": 0, "debut": time.perf_counter()}
    for epoque in range(1, config["epochs"] + 1):
        debut_epoque = time.perf_counter()
        micro = list(lots(sequences, config["micro_batch"], rng))
        groupes = [
            micro[i : i + config["accumulation"]]
            for i in range(0, len(micro), config["accumulation"])
        ]
        for rang, groupe in enumerate(groupes, 1):
            # loss normalisée par le nombre total de tokens de réponse du batch effectif
            cibles = sum(sum(t != -100 for t in s["labels"][1:]) for lot in groupe for s in lot)
            somme_step = 0.0
            for lot in groupe:
                tenseurs = {k: v.to(DEVICE) for k, v in assembler(lot, tok.pad_token_id).items()}
                with torch.autocast(DEVICE, dtype=torch.float16):
                    s, _ = perte(modele, tenseurs, config["morceau_logits"])
                scaler.scale(s / cibles).backward()
                somme_step += s.item()
                fenetre["tokens"] += int(tenseurs["attention_mask"].sum())
            # clipping sur les vrais gradients (dé-scalés) ; un gradient infini fait sauter le step
            scaler.unscale_(optimiseur)
            norme = float(torch.nn.utils.clip_grad_norm_(parametres, config["clip"]))
            echelle = scaler.get_scale()
            scaler.step(optimiseur)
            scaler.update()
            saute = scaler.get_scale() < echelle
            lr = schedule.get_last_lr()[0]
            schedule.step()
            optimiseur.zero_grad(set_to_none=True)
            pas += 1
            fenetre["somme"] += somme_step
            fenetre["cibles"] += cibles

            if pas % config["journal_tous"] == 0 or pas == total:
                duree = time.perf_counter() - fenetre["debut"]
                perte_fenetre = fenetre["somme"] / fenetre["cibles"]
                journal.ecrire(
                    Pas(
                        pas=pas,
                        epoque=epoque - 1 + rang / len(groupes),
                        perte=perte_fenetre,
                        lr=lr,
                        norme_grad=norme,
                        echelle=echelle,
                        saute=saute,
                        tokens_s=fenetre["tokens"] / duree,
                        memoire_max=torch.cuda.max_memory_allocated() / 1e9
                        if DEVICE == "cuda"
                        else 0.0,
                    )
                )
                print(
                    f"step {pas}/{total} loss {perte_fenetre:.4f} lr {lr:.2e} norme {norme:.3f}",
                    flush=True,
                )
                fenetre = {"somme": 0.0, "cibles": 0, "tokens": 0, "debut": time.perf_counter()}
            if pas % config["eval_tous"] == 0 or pas == total:
                pv = perte_validation(
                    modele, validation, tok.pad_token_id, config["morceau_logits"]
                )
                journal.ecrire(Eval(pas=pas, epoque=pas / par_epoch, perte_val=pv))
                print(f"step {pas} loss validation {pv:.4f}", flush=True)
            if pas >= total:
                break

        # fin d'epoch (ou du run d'essai) : génération, métriques, meilleur adapter
        metriques, predictions = evaluer_generation(modele, tok, recus_gen, config, fin_id)
        ecrire_jsonl(dossier / f"predictions-validation-e{epoque}.jsonl", predictions)
        meilleur = metriques["f1_donut"] > meilleure_f1
        if meilleur:
            meilleure_f1, meilleure_epoque = metriques["f1_donut"], epoque
            sauvegarder(
                modele,
                dossier / "adapter.pt",
                {"run": reglages["run"], "epoque": epoque, "pas": pas, "metriques": metriques},
            )
        journal.ecrire(
            Epoque(
                epoque=epoque,
                pas=pas,
                metriques=metriques,
                meilleur=meilleur,
                duree_s=time.perf_counter() - debut_epoque,
            )
        )
        print(f"epoch {epoque} {metriques}", flush=True)
        if pas >= total:
            break

    journal.ecrire(
        Fin(
            duree_s=time.perf_counter() - debut_run,
            meilleure_epoque=meilleure_epoque,
            meilleure_f1=meilleure_f1,
        )
    )
    del modele, optimiseur
    if DEVICE == "cuda":
        torch.cuda.empty_cache()


# évaluation finale


def evaluer_test(reglages: dict, dossier: Path, commit: str) -> None:
    """Charge un adapter sur le modèle de base, puis génère les réponses du test et du test bruité."""
    sortie = SORTIE / reglages["run"]
    sortie.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(MODELE, revision=REVISION_MODELE)
    modele = AutoModelForCausalLM.from_pretrained(
        MODELE, revision=REVISION_MODELE, dtype=torch.float16
    ).to(DEVICE)
    meta = charger(modele, dossier / reglages["adapter"])
    modele.to(DEVICE).eval()
    fin_id = tok.convert_tokens_to_ids(FIN)

    bilan = {"run": reglages["run"], "adapter": meta, "code": commit, "jeux": {}}
    for jeu in JEUX_TEST:
        recus = lire_jsonl(dossier / f"{jeu}.jsonl")
        debut = time.perf_counter()
        predictions = predire(
            modele,
            tok,
            CONSIGNE,
            recus,
            fin_id,
            CONFIG["lot_generation"],
            CONFIG["tokens_max_generation"],
        )
        ecrire_jsonl(sortie / f"predictions-{jeu}.jsonl", predictions)
        duree = time.perf_counter() - debut
        bilan["jeux"][jeu] = {"recus": len(recus), "duree_s": round(duree, 1)}
        print(f"{reglages['run']} : {jeu}, {len(recus)} reçus en {duree:.0f} s", flush=True)
    (sortie / "evaluation.json").write_text(
        json.dumps(bilan, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    del modele
    if DEVICE == "cuda":
        torch.cuda.empty_cache()


# programme


def main() -> None:
    """Lance les runs de la phase choisie, à la suite dans la même session."""
    commit = subprocess.run(
        ["git", "ls-remote", DEPOT, REVISION], capture_output=True, text=True, check=True
    ).stdout.split()[0]
    print(
        f"phase {PHASE}, code {commit[:7]}, torch {torch.__version__}, transformers {transformers.__version__}",
        flush=True,
    )
    if PHASE == "evaluation":
        dossier = dossier_evaluation()
        for reglages in PHASES[PHASE]:
            evaluer_test(reglages, dossier, commit)
        return

    donnees = dossier_donnees()
    manifeste = json.loads((donnees / "manifeste.json").read_text(encoding="utf-8"))
    recus_validation = list(lire_hub("validation"))  # texte et vérité CORD, pour les métriques
    for reglages in PHASES[PHASE]:
        entrainer(reglages, donnees, manifeste, commit, recus_validation)


if __name__ == "__main__":
    main()
