"""Incertitude des métriques : bootstrap apparié par document et test de McNemar exact."""

import math
import random
from typing import Any

from scipy.stats import binomtest

from receipt_distill.evaluation.metriques import agreger

NIVEAU = 0.95
TIRAGES = 10_000


# outils


def scalaires(agregat: dict[str, Any]) -> dict[str, float]:
    """Métriques à une seule valeur d'un agrégat (les dictionnaires par champ sont laissés)."""
    return {
        cle: float(v)
        for cle, v in agregat.items()
        if isinstance(v, int | float) and not isinstance(v, bool) and cle != "recus"
    }


def quantile(valeurs: list[float], q: float) -> float:
    """Quantile par interpolation linéaire entre les deux valeurs voisines (méthode usuelle)."""
    tries = sorted(valeurs)
    position = q * (len(tries) - 1)
    bas = math.floor(position)
    haut = min(bas + 1, len(tries) - 1)
    return tries[bas] + (tries[haut] - tries[bas]) * (position - bas)


def intervalle(valeurs: list[float], niveau: float = NIVEAU) -> tuple[float, float]:
    """Intervalle percentile : on retire (1 - niveau) / 2 de chaque côté."""
    alpha = (1 - niveau) / 2
    return quantile(valeurs, alpha), quantile(valeurs, 1 - alpha)


# bootstrap


def bootstrap(
    resultats: list[dict[str, Any]], tirages: int = TIRAGES, graine: int = 0
) -> dict[str, dict[str, float]]:
    """Estimation et IC à 95 % de chaque métrique, en tirant des reçus avec remise."""
    rng = random.Random(graine)
    n = len(resultats)
    estimation = scalaires(agreger(resultats))
    echantillons: dict[str, list[float]] = {cle: [] for cle in estimation}
    for _ in range(tirages):
        tirage = scalaires(agreger([resultats[rng.randrange(n)] for _ in range(n)]))
        for cle, valeur in tirage.items():
            echantillons[cle].append(valeur)
    return {
        cle: {
            "valeur": estimation[cle],
            **dict(zip(("bas", "haut"), intervalle(vals), strict=True)),
        }
        for cle, vals in echantillons.items()
        if vals
    }


def comparer(
    a: list[dict[str, Any]], b: list[dict[str, Any]], tirages: int = TIRAGES, graine: int = 0
) -> dict[str, dict[str, float]]:
    """Écart b - a de chaque métrique et son IC à 95 %, avec les mêmes reçus tirés pour a et b."""
    if len(a) != len(b):
        raise ValueError(
            "les deux systèmes doivent être évalués sur les mêmes reçus, dans le même ordre"
        )
    rng = random.Random(graine)
    n = len(a)
    estimation_a, estimation_b = scalaires(agreger(a)), scalaires(agreger(b))
    ecarts: dict[str, list[float]] = {cle: [] for cle in estimation_a if cle in estimation_b}
    for _ in range(tirages):
        indices = [rng.randrange(n) for _ in range(n)]  # mêmes reçus pour les deux systèmes
        ta = scalaires(agreger([a[i] for i in indices]))
        tb = scalaires(agreger([b[i] for i in indices]))
        for cle in ecarts:
            if cle in ta and cle in tb:
                ecarts[cle].append(tb[cle] - ta[cle])
    return {
        cle: {
            "ecart": estimation_b[cle] - estimation_a[cle],
            **dict(zip(("bas", "haut"), intervalle(vals), strict=True)),
        }
        for cle, vals in ecarts.items()
        if vals
    }


# McNemar


def mcnemar(a: list[bool], b: list[bool]) -> dict[str, float]:
    """Test de McNemar exact : seuls comptent les reçus où les deux systèmes sont en désaccord.

    Sous l'hypothèse « aucun écart », chaque désaccord penche d'un côté ou de l'autre avec une
    chance sur deux : la p-valeur est celle d'un test binomial bilatéral.
    """
    if len(a) != len(b):
        raise ValueError("les deux systèmes doivent être évalués sur les mêmes reçus")
    seul_a = sum(x and not y for x, y in zip(a, b, strict=True))
    seul_b = sum(y and not x for x, y in zip(a, b, strict=True))
    desaccords = seul_a + seul_b
    p = 1.0 if desaccords == 0 else binomtest(seul_a, desaccords, 0.5).pvalue
    return {"seul_a": seul_a, "seul_b": seul_b, "p_valeur": float(p)}


def marge(p: float, n: int, niveau: float = NIVEAU) -> float:
    """Demi-largeur approchée de l'IC d'une proportion p mesurée sur n reçus (loi normale)."""
    z = {0.95: 1.959964, 0.99: 2.575829}[niveau]
    return z * math.sqrt(p * (1 - p) / n)
