"""Jeu d'entraînement : reçus réels étiquetés, copies bruitées et reçus synthétiques."""

import random
from typing import Any

from receipt_distill.donnees.bruit import Reglages, etiquettes_bruitees, remplacer_noms
from receipt_distill.donnees.filtrage import filtrer, valeurs_absentes
from receipt_distill.donnees.normalisation import depuis_cord
from receipt_distill.eleve import cible
from receipt_distill.schema import ExtractionBrute

# exemples


def exemple(id_recu: str, source: str, texte: str, extraction: ExtractionBrute) -> dict[str, str]:
    """Exemple d'entraînement : texte du reçu et réponse attendue de l'élève."""
    return {"id": id_recu, "source": source, "texte": texte, "cible": cible(extraction)}


def verite(recu: dict[str, Any]) -> ExtractionBrute:
    """Extraction attendue d'après l'annotation de référence (CORD ou générateur)."""
    return depuis_cord(recu["gt_parse"])[0]


# réel : étiquettes du professeur, et la référence pour l'ablation


def copies_appariees(
    copies: list[dict[str, Any]], recus: dict[str, dict[str, Any]]
) -> tuple[list[tuple[dict[str, Any], ExtractionBrute]], int]:
    """Copies bruitées où la référence, renommée de la même façon, ne perd aucune valeur.

    Certaines annotations de CORD ne sont pas recopiables telles quelles (nom en morceaux
    non contigus) : on compare donc au texte d'origine plutôt que d'exiger zéro absence.
    """
    gardees, ecartees = [], 0
    for copie in copies:
        original = recus[copie["id"].removesuffix("-b")]
        avant = valeurs_absentes(verite(original), original["texte"])
        gt = remplacer_noms(original["gt_parse"], copie["bruit"]["mots"])
        reference = depuis_cord(gt)[0]
        if len(valeurs_absentes(reference, copie["texte"])) > len(avant):
            ecartees += 1
        else:
            gardees.append((copie, reference))
    return gardees, ecartees


def partie_reelle(
    recus: list[dict[str, Any]],
    etiquettes: list[dict[str, Any]],
    rng: random.Random,
    reglages: Reglages,
) -> tuple[list[dict[str, str]], list[dict[str, str]], dict[str, Any]]:
    """Exemples réels des deux variantes : mêmes textes, cibles du professeur ou de référence."""
    par_id = {r["id"]: r for r in recus}
    gardees, filtrage = filtrer(etiquettes, {i: r["texte"] for i, r in par_id.items()})
    copies, bruit = etiquettes_bruitees(gardees, par_id, rng, reglages)
    appariees, non_appariees = copies_appariees(copies, par_id)

    distillation, reference = [], []
    for etiquette in gardees:
        recu = par_id[etiquette["id"]]
        distillation.append(exemple(recu["id"], "reel", recu["texte"], etiquette["extraction"]))
        reference.append(exemple(recu["id"], "reel", recu["texte"], verite(recu)))
    for copie, cible_reference in appariees:
        distillation.append(
            exemple(copie["id"], "reel_bruite", copie["texte"], copie["extraction"])
        )
        reference.append(exemple(copie["id"], "reel_bruite", copie["texte"], cible_reference))
    bilan = {"filtrage": filtrage, "bruit": {**bruit, "non_appariees": non_appariees}}
    return distillation, reference, bilan


# synthétique


def partie_synthetique(
    synthetiques: list[dict[str, Any]],
    bruites: list[dict[str, Any]],
    nombre: int,
    rng: random.Random,
) -> list[dict[str, str]]:
    """Reçus propres tirés au hasard, et copies bruitées prises parmi les autres reçus."""
    ids = sorted(r["id"] for r in synthetiques)
    tires = set(rng.sample(ids, nombre))
    propres = [r for r in synthetiques if r["id"] in tires]
    copies = [r for r in bruites if r["id"].removesuffix("-b") not in tires]
    return [exemple(r["id"], "synthetique", r["texte"], verite(r)) for r in propres] + [
        exemple(r["id"], "synthetique_bruite", r["texte"], verite(r)) for r in copies
    ]


# assemblage


def construire_jeux(
    recus: list[dict[str, Any]],
    etiquettes: list[dict[str, Any]],
    synthetiques: list[dict[str, Any]],
    bruites: list[dict[str, Any]],
    nombre_synthetique: int,
    graine: int,
    reglages: Reglages,
) -> tuple[list[dict[str, str]], list[dict[str, str]], dict[str, Any]]:
    """Variantes distillation et référence ; la partie synthétique est commune aux deux."""
    distillation, reference, bilan = partie_reelle(
        recus, etiquettes, random.Random(graine), reglages
    )
    synthetique = partie_synthetique(
        synthetiques, bruites, nombre_synthetique, random.Random(graine + 1)
    )
    return distillation + synthetique, reference + synthetique, bilan


def effectifs(exemples: list[dict[str, str]]) -> dict[str, int]:
    """Nombre d'exemples par source."""
    compte: dict[str, int] = {}
    for e in exemples:
        compte[e["source"]] = compte.get(e["source"], 0) + 1
    return compte
