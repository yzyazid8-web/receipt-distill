"""Tests de l'évaluation d'un système et de son rapport."""

import json
import random
from collections import Counter
from pathlib import Path

import pytest
from fabriques import vocab

from receipt_distill.donnees.bruit import Reglages, bruiter
from receipt_distill.donnees.normalisation import depuis_cord
from receipt_distill.donnees.synthetique import generer_lot
from receipt_distill.evaluation.rapport import (
    en_markdown,
    evaluer_systeme,
    lire_predictions,
    par_type_de_bruit,
    pourcentage,
    rapport,
)

# reçus d'un seul article : évaluation rapide
RECUS = generer_lot(vocab(nombre_articles=Counter({1: 1})), 20)


def bonne(recu: dict) -> str:
    """Réponse parfaite pour un reçu."""
    return depuis_cord(recu["gt_parse"])[0].model_dump_json()


def systeme(justes: int) -> dict[str, str]:
    """Prédictions justes pour les premiers reçus, invalides pour les autres."""
    return {r["id"]: bonne(r) if i < justes else "???" for i, r in enumerate(RECUS)}


def test_lire_predictions(tmp_path: Path) -> None:
    """Un objet par ligne ; un identifiant en double est refusé."""
    chemin = tmp_path / "p.jsonl"
    chemin.write_text('{"id": "a", "reponse": "x"}\n\n{"id": "b", "reponse": "y"}\n')
    assert lire_predictions(chemin) == {"a": "x", "b": "y"}
    chemin.write_text('{"id": "a", "reponse": "x"}\n{"id": "a", "reponse": "y"}\n')
    with pytest.raises(ValueError, match="double"):
        lire_predictions(chemin)


def test_recu_sans_prediction_compte_faux() -> None:
    """Un reçu oublié par le système n'est pas écarté : il compte faux."""
    predictions = {r["id"]: bonne(r) for r in RECUS[:15]}
    bilans, manquantes = evaluer_systeme(predictions, RECUS)
    assert len(bilans) == 20 and len(manquantes) == 5
    assert sum(b["recu_correct"] for b in bilans) == 15
    assert [b["id"] for b in bilans] == [r["id"] for r in RECUS]  # ordre des reçus


def test_seulement_predits_ecarte_les_manquants() -> None:
    """Mode essai : les reçus sans prédiction sont écartés."""
    predictions = {r["id"]: bonne(r) for r in RECUS[:15]}
    bilans, manquantes = evaluer_systeme(predictions, RECUS, seulement_predits=True)
    assert len(bilans) == 15 and len(manquantes) == 5


def test_prediction_pour_un_recu_inconnu() -> None:
    """Une prédiction sans reçu correspondant trahit une erreur de fichier : refusée."""
    with pytest.raises(ValueError, match="absents"):
        evaluer_systeme({"inconnu": "{}"}, RECUS)


def test_rapport_et_comparaison() -> None:
    """Rapport d'un système ; comparaison appariée et McNemar contre une référence."""
    reference = rapport("faible", systeme(10), RECUS, tirages=100)
    fort = rapport("fort", systeme(18), RECUS, reference=reference, tirages=100)
    assert reference["agregat"]["recu_correct"] == 0.5
    assert fort["agregat"]["recu_correct"] == 0.9
    c = fort["comparaison"]
    assert c["reference"] == "faible"
    assert c["ecarts"]["recu_correct"]["ecart"] == pytest.approx(0.4)
    assert (c["mcnemar"]["recu_correct"]["seul_a"], c["mcnemar"]["recu_correct"]["seul_b"]) == (
        0,
        8,
    )
    json.dumps(fort)  # le rapport complet s'enregistre en JSON


def test_comparaison_refuse_d_autres_recus() -> None:
    """La référence doit porter sur exactement les mêmes reçus."""
    ref = rapport("ref", {r["id"]: "???" for r in RECUS[:10]}, RECUS[:10], tirages=50)
    with pytest.raises(ValueError, match="mêmes reçus"):
        rapport("x", systeme(10), RECUS, reference=ref, tirages=50)


def test_par_type_de_bruit() -> None:
    """Les reçus bruités sont regroupés par type de bruit subi, d'après leur trace."""
    rng = random.Random(0)
    bruites = [
        bruiter(r, rng, Reglages(mots=0.5, coupures=0.3, fusions=0.0, inversions=0.0))
        for r in RECUS
    ]
    predictions = {r["id"]: bonne(r) for r in bruites}
    bilans, _ = evaluer_systeme(predictions, bruites)
    groupes = par_type_de_bruit(bilans, bruites)
    attendus = sum(bool(r["bruit"]["mots"]) for r in bruites)
    assert groupes["mots"]["recus"] == attendus > 0
    assert groupes["mots"]["recu_correct"] == 1.0
    assert "fusions" not in groupes and "inversions" not in groupes  # taux nuls : pas de ligne vide
    assert par_type_de_bruit(bilans, RECUS) == {}  # reçus propres : rien à regrouper


def test_markdown() -> None:
    """Le rapport lisible contient les tableaux attendus, et la comparaison si elle existe."""
    reference = rapport("faible", systeme(10), RECUS, tirages=50)
    texte = en_markdown(rapport("fort", systeme(18), RECUS, reference=reference, tirages=50))
    assert texte.startswith("# Évaluation : fort")
    assert "| recu_correct | 90,0 % |" in texte
    assert "## Écart avec faible" in texte
    assert "| McNemar |" in texte
    partiel = rapport(
        "p", {RECUS[0]["id"]: bonne(RECUS[0])}, RECUS, seulement_predits=True, tirages=50
    )
    assert "Évaluation partielle" in en_markdown(partiel)


def test_pourcentage() -> None:
    """Virgule décimale française ; tiret pour une valeur absente."""
    assert pourcentage(0.913) == "91,3 %"
    assert pourcentage(None) == "—"
