"""Tests du bootstrap apparié et du test de McNemar."""

import random
from collections import Counter

import pytest
from fabriques import vocab

from receipt_distill.donnees.normalisation import depuis_cord
from receipt_distill.donnees.synthetique import generer_lot
from receipt_distill.evaluation.metriques import evaluer_recu
from receipt_distill.evaluation.statistiques import (
    bootstrap,
    comparer,
    intervalle,
    marge,
    mcnemar,
    quantile,
    scalaires,
)

# reçus d'un seul article : le TED-acc (distance d'arbres) reste rapide à calculer
RECUS = generer_lot(vocab(nombre_articles=Counter({1: 1})), 100)
# bilans calculés une seule fois : réponse parfaite, réponse invalide
PARFAITS = [
    evaluer_recu(depuis_cord(r["gt_parse"])[0].model_dump_json(), r["gt_parse"]) for r in RECUS
]
INVALIDES = [evaluer_recu("???", r["gt_parse"]) for r in RECUS]


def resultats(justes: set[int]) -> list[dict]:
    """Bilans de 100 reçus : parfait pour les rangs donnés, invalide pour les autres."""
    return [PARFAITS[i] if i in justes else INVALIDES[i] for i in range(len(RECUS))]


MOITIE = resultats(set(range(50)))


def test_quantile_et_intervalle() -> None:
    """Interpolation linéaire ; l'intervalle à 95 % retire 2,5 % de chaque côté."""
    valeurs = [float(x) for x in range(101)]  # 0 à 100
    assert quantile(valeurs, 0.5) == 50
    assert quantile([0.0, 10.0], 0.25) == 2.5
    assert intervalle(valeurs) == pytest.approx((2.5, 97.5))


def test_scalaires_ignore_dictionnaires_et_effectif() -> None:
    """Seules les métriques à une valeur sont gardées."""
    s = scalaires({"recus": 3, "f1": 0.5, "par_champ": {"a": 1.0}, "coherence": None})
    assert s == {"f1": 0.5}


def test_bootstrap_systeme_constant() -> None:
    """Tous les reçus justes : aucune incertitude, l'intervalle se réduit à la valeur."""
    ic = bootstrap(resultats(set(range(100))), tirages=200)
    assert ic["recu_correct"] == {"valeur": 1.0, "bas": 1.0, "haut": 1.0}


def test_bootstrap_largeur_attendue() -> None:
    """50 justes sur 100 : IC d'environ ± 10 points, proche de la formule binomiale."""
    ic = bootstrap(MOITIE, tirages=2_000)["recu_correct"]
    assert ic["valeur"] == 0.5
    assert ic["bas"] < 0.5 < ic["haut"]
    assert (ic["haut"] - ic["bas"]) / 2 == pytest.approx(marge(0.5, 100), abs=0.02)


def test_bootstrap_reproductible() -> None:
    """Même graine, même intervalle ; autre graine, intervalle (un peu) différent."""
    un = bootstrap(MOITIE, tirages=300, graine=1)
    assert un == bootstrap(MOITIE, tirages=300, graine=1)
    assert un != bootstrap(MOITIE, tirages=300, graine=2)


def test_comparer_systemes_identiques() -> None:
    """Deux fois le même système : écart nul, intervalle nul."""
    ic = comparer(MOITIE, MOITIE, tirages=200)["recu_correct"]
    assert ic == {"ecart": 0.0, "bas": 0.0, "haut": 0.0}


def test_comparer_est_apparie() -> None:
    """b réussit les mêmes reçus que a, plus 10 : sur un tirage apparié, b ne perd jamais.

    Les mêmes reçus étant tirés pour les deux, l'écart vaut la part des 10 reçus en plus dans
    le tirage : jamais négatif. Sans appariement (reçus tirés séparément), il pourrait l'être.
    """
    b = resultats(set(range(60)))
    ic = comparer(MOITIE, b, tirages=300)["recu_correct"]
    assert ic["ecart"] == pytest.approx(0.1)
    assert 0 <= ic["bas"] < 0.1 < ic["haut"] <= 0.25


def test_comparer_refuse_des_longueurs_differentes() -> None:
    """Les deux systèmes doivent porter sur les mêmes reçus."""
    with pytest.raises(ValueError, match="mêmes reçus"):
        comparer(MOITIE, MOITIE[:10])


@pytest.mark.parametrize(
    ("seul_a", "seul_b", "p"),
    [
        (0, 10, 2 * 0.5**10),  # 10 désaccords, tous en faveur de b
        (5, 5, 1.0),  # désaccords équilibrés
        (0, 0, 1.0),  # aucun désaccord
        (1, 9, 22 / 1024),  # 2 x P(X <= 1), X ~ B(10, 1/2) = 2 x 11 / 1024
    ],
)
def test_mcnemar(seul_a: int, seul_b: int, p: float) -> None:
    """p-valeurs exactes connues ; les reçus où les deux s'accordent ne comptent pas."""
    accords = [True] * 30 + [False] * 20
    a = [True] * seul_a + [False] * seul_b + accords
    b = [False] * seul_a + [True] * seul_b + accords
    resultat = mcnemar(a, b)
    assert (resultat["seul_a"], resultat["seul_b"]) == (seul_a, seul_b)
    assert resultat["p_valeur"] == pytest.approx(p)


def test_mcnemar_refuse_des_longueurs_differentes() -> None:
    """Mêmes reçus obligatoires."""
    with pytest.raises(ValueError):
        mcnemar([True], [True, False])


def test_marge() -> None:
    """90 % sur 100 reçus : environ ± 6 points ; 50 % sur 100 : environ ± 10 points."""
    assert marge(0.9, 100) == pytest.approx(0.0588, abs=1e-3)
    assert marge(0.5, 100) == pytest.approx(0.098, abs=1e-3)


def test_bootstrap_sur_un_systeme_au_hasard() -> None:
    """Un système qui réussit 70 reçus tirés au hasard : la valeur est dans son intervalle."""
    justes = set(random.Random(0).sample(range(100), 70))
    ic = bootstrap(resultats(justes), tirages=500)
    for cle in ("recu_correct", "f1_champs", "ted_acc", "f1_donut"):
        assert ic[cle]["bas"] <= ic[cle]["valeur"] <= ic[cle]["haut"], cle
