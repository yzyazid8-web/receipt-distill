"""Métriques par reçu, puis agrégées sur un jeu de reçus."""

from collections import Counter
from typing import Any

from receipt_distill.donnees.normalisation import CHAMPS_CORD, normaliser, quantite
from receipt_distill.evaluation.comparaison import (
    CHAMPS_ARTICLE,
    apparier,
    lire_prediction,
    nom_souple,
    verite,
)
from receipt_distill.evaluation.donut import comptes_f1, ted_acc
from receipt_distill.schema import Article, Recu

# sous-champs d'article comptés en F1, plus le nom comparé souplement
SOUS_CHAMPS = (*CHAMPS_ARTICLE, "nom_souple")


# quantités


def quantites_canoniques(donnee: Any) -> Any:
    """Copie d'un JSON brut où chaque quantité devient son nombre : '1 x', 'x1' et '1X' donnent '1'.

    CORD recopie la quantité telle qu'imprimée, le professeur n'en garde que le nombre : la F1 de
    Donut compte cette différence de convention comme une erreur. Cette forme sert à une F1
    secondaire qui ne mesure que la valeur extraite ; une quantité sans nombre reste telle quelle.
    """
    if isinstance(donnee, dict):
        return {
            k: _quantite_canonique(v) if k == "quantite" else quantites_canoniques(v)
            for k, v in donnee.items()
        }
    if isinstance(donnee, list):
        return [quantites_canoniques(x) for x in donnee]
    return donnee


def _quantite_canonique(valeur: Any) -> Any:
    """Le nombre d'une quantité en chaîne ('2', '0.25'), ou la valeur d'origine sans nombre."""
    q = quantite(valeur) if isinstance(valeur, str) else None
    if q is None:
        return valeur
    return str(int(q)) if q.is_integer() else str(q)


# comptage


def compter(predit: Any, vrai: Any, compteur: Counter[str], cle: str) -> None:
    """Ajoute vrais positifs, faux positifs et faux négatifs d'une valeur (null = absent)."""
    if vrai is not None and predit == vrai:
        compteur[f"{cle}.vp"] += 1
        return
    if predit is not None:
        compteur[f"{cle}.fp"] += 1  # valeur prédite fausse ou en trop
    if vrai is not None:
        compteur[f"{cle}.fn"] += 1  # valeur attendue manquée


def valeur_article(article: Article | None, champ: str) -> Any:
    """Sous-champ d'un article ; 'nom_souple' compare le nom sans casse ni espaces multiples."""
    if article is None:
        return None
    return nom_souple(article.nom) if champ == "nom_souple" else getattr(article, champ)


def coherent(recu: Recu) -> bool | None:
    """Le reçu prédit est-il arithmétiquement cohérent ? None si les montants manquent."""
    if recu.total is None or recu.sous_total is None:
        return None
    ajouts = (recu.service or 0) + (recu.taxe or 0) + (recu.autres_frais or 0)
    return recu.sous_total - (recu.remise or 0) + ajouts == recu.total


# un reçu


def evaluer_recu(reponse: str, gt: dict[str, Any]) -> dict[str, Any]:
    """Compare la réponse d'un système à la vérité d'un reçu ; une réponse invalide est fausse."""
    vrai_brut, vrai = verite(gt)
    predit_brut, sans_nettoyage = lire_prediction(reponse)
    predit = normaliser(predit_brut)[0] if predit_brut else None
    compteur: Counter[str] = Counter()

    # champs de totaux
    champs = {}
    for c in CHAMPS_CORD:
        valeur = getattr(predit, c) if predit else None
        champs[c] = predit is not None and valeur == getattr(vrai, c)
        compter(valeur, getattr(vrai, c), compteur, "champs")
    champs_bruts = {
        c: predit_brut is not None and getattr(predit_brut, c) == getattr(vrai_brut, c)
        for c in CHAMPS_CORD
    }

    # articles : appariement, puis sous-champs et articles entièrement corrects
    predits = predit.articles if predit else []
    paires = apparier(predits, vrai.articles)
    vers_vrai = dict(paires)
    vers_predit = {j: i for i, j in paires}
    for i, p in enumerate(predits):
        v = vrai.articles[vers_vrai[i]] if i in vers_vrai else None
        for c in SOUS_CHAMPS:
            compter(valeur_article(p, c), valeur_article(v, c), compteur, c)
        compteur["articles.vp"] += v is not None and p == v
    for j, v in enumerate(vrai.articles):
        if j not in vers_predit:
            for c in SOUS_CHAMPS:
                compter(None, valeur_article(v, c), compteur, c)
    compteur["articles.fp"] += len(predits) - compteur["articles.vp"]
    compteur["articles.fn"] += len(vrai.articles) - compteur["articles.vp"]

    # métriques de Donut, sur l'extraction brute (réponse invalide : JSON vide)
    predit_json = predit_brut.model_dump() if predit_brut else {}
    compteur["donut.vp"], compteur["donut.fp_fn"] = comptes_f1(predit_json, vrai_brut.model_dump())
    compteur["donut_quantites.vp"], compteur["donut_quantites.fp_fn"] = comptes_f1(
        quantites_canoniques(predit_json), quantites_canoniques(vrai_brut.model_dump())
    )

    return {
        "json_valide": predit is not None,
        "json_sans_nettoyage": predit is not None and sans_nettoyage,
        "champs": champs,
        "champs_bruts": champs_bruts,
        "recu_correct": predit == vrai,
        "total_correct": predit is not None and predit.total == vrai.total,
        "coherent": coherent(predit) if predit else None,
        "ted_acc": ted_acc(predit_json, vrai_brut.model_dump()),
        "compteur": dict(compteur),
    }


# un jeu de reçus


def f1(vp: int, fp: int, fn: int) -> float:
    """F1 = 2 VP / (2 VP + FP + FN) ; 1 s'il n'y avait rien à trouver et rien n'a été prédit."""
    return 1.0 if vp + fp + fn == 0 else 2 * vp / (2 * vp + fp + fn)


def agreger(resultats: list[dict[str, Any]]) -> dict[str, Any]:
    """Moyennes et F1 (micro : comptes additionnés sur tous les reçus) d'un jeu de reçus."""
    n = len(resultats)
    total: Counter[str] = Counter()
    for r in resultats:
        total.update(r["compteur"])

    def taux(cle: str) -> float:
        return sum(r[cle] for r in resultats) / n

    def f1_de(cle: str) -> float:
        return f1(total[f"{cle}.vp"], total[f"{cle}.fp"], total[f"{cle}.fn"])

    coherences = [r["coherent"] for r in resultats if r["coherent"] is not None]
    return {
        "recus": n,
        "json_valide": taux("json_valide"),
        "json_sans_nettoyage": taux("json_sans_nettoyage"),
        "recu_correct": taux("recu_correct"),
        "total_correct": taux("total_correct"),
        "exactitude_champs": {c: sum(r["champs"][c] for r in resultats) / n for c in CHAMPS_CORD},
        "exactitude_champs_bruts": {
            c: sum(r["champs_bruts"][c] for r in resultats) / n for c in CHAMPS_CORD
        },
        "f1_champs": f1_de("champs"),
        "f1_articles": f1_de("articles"),
        "f1_sous_champs": {c: f1_de(c) for c in SOUS_CHAMPS},
        "coherence": sum(coherences) / len(coherences) if coherences else None,
        "ted_acc": sum(r["ted_acc"] for r in resultats) / n,
        # F1 de Donut : VP / (VP + (FP + FN) / 2) = f1() avec FP + FN regroupés
        "f1_donut": f1(total["donut.vp"], total["donut.fp_fn"], 0),
        # même F1, quantités ramenées à leur nombre des deux côtés (métrique secondaire)
        "f1_donut_quantites": f1(total["donut_quantites.vp"], total["donut_quantites.fp_fn"], 0),
    }
