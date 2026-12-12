"""Évaluation d'un système à partir de son fichier de prédictions, et rapport lisible."""

import json
from pathlib import Path
from typing import Any

from receipt_distill.donnees.normalisation import CHAMPS_CORD
from receipt_distill.evaluation.metriques import agreger, evaluer_recu
from receipt_distill.evaluation.statistiques import bootstrap, comparer, mcnemar, scalaires

# opérations de bruit tracées dans les copies bruitées (champ « bruit »)
TYPES_DE_BRUIT = ("mots", "coupures", "fusions", "inversions")

# métriques principales, dans l'ordre du rapport
PRINCIPALES = (
    "recu_correct",
    "total_correct",
    "f1_champs",
    "f1_articles",
    "ted_acc",
    "f1_donut",
    "f1_donut_quantites",
    "json_valide",
    "json_sans_nettoyage",
    "coherence",
)


# fichiers


def lire_jsonl(chemin: Path) -> list[dict[str, Any]]:
    """Un objet JSON par ligne."""
    with chemin.open(encoding="utf-8") as f:
        return [json.loads(ligne) for ligne in f if ligne.strip()]


def lire_predictions(chemin: Path) -> dict[str, str]:
    """Prédictions {id: réponse brute} ; un identifiant en double est une erreur."""
    predictions: dict[str, str] = {}
    for ligne in lire_jsonl(chemin):
        if ligne["id"] in predictions:
            raise ValueError(f"prédiction en double pour {ligne['id']}")
        predictions[ligne["id"]] = ligne["reponse"]
    return predictions


# évaluation


def evaluer_systeme(
    predictions: dict[str, str], recus: list[dict[str, Any]], seulement_predits: bool = False
) -> tuple[list[dict[str, Any]], list[str]]:
    """Bilan de chaque reçu, dans l'ordre des reçus ; un reçu sans prédiction compte faux.

    Avec `seulement_predits`, les reçus sans prédiction sont laissés de côté (essais partiels
    seulement, jamais pour un résultat).
    """
    inconnus = set(predictions) - {r["id"] for r in recus}
    if inconnus:
        raise ValueError(f"prédictions pour des reçus absents : {sorted(inconnus)[:5]}")
    manquantes = [r["id"] for r in recus if r["id"] not in predictions]
    bilans = [
        {"id": r["id"], **evaluer_recu(predictions.get(r["id"], ""), r["gt_parse"])}
        for r in recus
        if not (seulement_predits and r["id"] in manquantes)
    ]
    return bilans, manquantes


def par_type_de_bruit(
    bilans: list[dict[str, Any]], recus: list[dict[str, Any]]
) -> dict[str, dict[str, Any]]:
    """Métriques sur les reçus touchés par chaque type de bruit (reçus bruités seulement)."""
    traces = {r["id"]: r["bruit"] for r in recus if "bruit" in r}
    sortie = {}
    for type_ in TYPES_DE_BRUIT:
        touches = [b for b in bilans if b["id"] in traces and traces[b["id"]][type_]]
        if touches:
            sortie[type_] = {"recus": len(touches), **scalaires(agreger(touches))}
    return sortie


def rapport(
    nom: str,
    predictions: dict[str, str],
    recus: list[dict[str, Any]],
    reference: dict[str, Any] | None = None,
    seulement_predits: bool = False,
    tirages: int = 10_000,
) -> dict[str, Any]:
    """Rapport complet d'un système, avec comparaison appariée à une référence si fournie."""
    bilans, manquantes = evaluer_systeme(predictions, recus, seulement_predits)
    sortie: dict[str, Any] = {
        "systeme": nom,
        "recus": len(bilans),
        "manquantes": len(manquantes),
        "partiel": seulement_predits and bool(manquantes),
        "agregat": agreger(bilans),
        "intervalles": bootstrap(bilans, tirages=tirages),
        "par_type_de_bruit": par_type_de_bruit(bilans, recus),
        "bilans": bilans,
    }
    if reference is not None:
        sortie["comparaison"] = comparaison(reference, bilans, tirages)
    return sortie


def comparaison(
    reference: dict[str, Any], bilans: list[dict[str, Any]], tirages: int = 10_000
) -> dict[str, Any]:
    """Écarts appariés (bootstrap) et McNemar par rapport à une référence, mêmes reçus."""
    ref = {b["id"]: b for b in reference["bilans"]}
    if set(ref) != {b["id"] for b in bilans}:
        raise ValueError("la référence n'a pas été évaluée sur les mêmes reçus")
    a = [ref[b["id"]] for b in bilans]  # même ordre que les bilans du système
    return {
        "reference": reference["systeme"],
        "ecarts": comparer(a, bilans, tirages=tirages),
        "mcnemar": {
            cle: mcnemar([x[cle] for x in a], [x[cle] for x in bilans])
            for cle in ("recu_correct", "total_correct")
        },
    }


# mise en forme


def pourcentage(x: float | None) -> str:
    """0.913 -> '91,3 %' ; None -> '—'."""
    return "—" if x is None else f"{100 * x:.1f} %".replace(".", ",")


def en_markdown(r: dict[str, Any]) -> str:
    """Rapport lisible : métriques principales avec IC, champs, sous-champs, comparaison."""
    lignes = [f"# Évaluation : {r['systeme']}", ""]
    if r["partiel"]:
        lignes.append(
            f"**Évaluation partielle** : {r['recus']} reçus prédits ; {r['manquantes']} reçus "
            "sans prédiction écartés (essai seulement, jamais un résultat)."
        )
    else:
        lignes.append(f"{r['recus']} reçus ; {r['manquantes']} sans prédiction (comptés faux).")
    lignes += ["", "| Métrique | Valeur | IC à 95 % |", "|---|---|---|"]
    for cle in PRINCIPALES:
        ic = r["intervalles"].get(cle)
        intervalle = f"[{pourcentage(ic['bas'])} ; {pourcentage(ic['haut'])}]" if ic else "—"
        lignes.append(f"| {cle} | {pourcentage(r['agregat'][cle])} | {intervalle} |")

    a = r["agregat"]
    lignes += ["", "| Champ | Exactitude | Chaîne brute |", "|---|---|---|"]
    for c in CHAMPS_CORD:
        lignes.append(
            f"| {c} | {pourcentage(a['exactitude_champs'][c])} | "
            f"{pourcentage(a['exactitude_champs_bruts'][c])} |"
        )
    lignes += ["", "| Sous-champ d'article | F1 |", "|---|---|"]
    lignes += [f"| {c} | {pourcentage(v)} |" for c, v in a["f1_sous_champs"].items()]

    if r["par_type_de_bruit"]:
        lignes += ["", "| Bruit | Reçus | Reçu correct | F1 champs |", "|---|---|---|---|"]
        for type_, m in r["par_type_de_bruit"].items():
            lignes.append(
                f"| {type_} | {m['recus']} | {pourcentage(m['recu_correct'])} | "
                f"{pourcentage(m['f1_champs'])} |"
            )

    if "comparaison" in r:
        c = r["comparaison"]
        lignes += [
            "",
            f"## Écart avec {c['reference']} (ce système moins la référence)",
            "",
            "| Métrique | Écart | IC à 95 % |",
            "|---|---|---|",
        ]
        for cle in PRINCIPALES:
            if e := c["ecarts"].get(cle):
                lignes.append(
                    f"| {cle} | {pourcentage(e['ecart'])} | "
                    f"[{pourcentage(e['bas'])} ; {pourcentage(e['haut'])}] |"
                )
        lignes += [
            "",
            "| McNemar | Seule la référence | Seul ce système | p-valeur |",
            "|---|---|---|---|",
        ]
        for cle, m in c["mcnemar"].items():
            lignes.append(f"| {cle} | {m['seul_a']} | {m['seul_b']} | {m['p_valeur']:.3g} |")
    return "\n".join(lignes) + "\n"
