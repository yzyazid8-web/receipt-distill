"""Tests du journal d'entraînement : écriture, relecture validée, regroupement."""

import math

import pytest
from pydantic import ValidationError

from receipt_distill.journal import Debut, Epoque, Eval, Fin, Journal, Pas, lire, par_type


def pas(numero: int, **changements: object) -> Pas:
    """Step d'entraînement ordinaire."""
    valeurs = {
        "pas": numero,
        "epoque": numero / 75,
        "perte": 0.8,
        "lr": 2e-4,
        "norme_grad": 0.5,
        "echelle": 65536.0,
        "saute": False,
        "tokens_s": 3100.0,
        "memoire_max": 7.2,
    }
    return Pas(**(valeurs | changements))


def test_ecrire_puis_lire_tous_les_types(tmp_path):
    evenements = [
        Debut(
            run="essai",
            config={"r": 16, "alpha": 32},
            modele="Qwen/Qwen2.5-1.5B-Instruct",
            revision="989aa79",
            donnees={"distillation": "ab12"},
            code="e822af4",
            exemples=1191,
            exclues=["synth-00001"],
        ),
        pas(10),
        Eval(pas=25, epoque=0.33, perte_val=0.61),
        Epoque(epoque=1, pas=75, metriques={"f1_donut": 0.71}, meilleur=True, duree_s=95.0),
        Fin(duree_s=1500.0, meilleure_epoque=1, meilleure_f1=0.71),
    ]
    journal = Journal(tmp_path / "runs" / "journal.jsonl")
    for e in evenements:
        journal.ecrire(e)
    assert lire(journal.chemin) == evenements


def test_journal_ecrit_a_la_suite(tmp_path):
    chemin = tmp_path / "journal.jsonl"
    Journal(chemin).ecrire(pas(1))
    Journal(chemin).ecrire(pas(2))  # un second ouvreur n'efface pas le premier
    assert [e.pas for e in lire(chemin)] == [1, 2]


def test_gradient_infini_et_loss_nan_conserves(tmp_path):
    chemin = tmp_path / "journal.jsonl"
    Journal(chemin).ecrire(pas(3, norme_grad=math.inf, perte=math.nan, saute=True))
    (relu,) = lire(chemin)
    assert math.isinf(relu.norme_grad) and math.isnan(relu.perte) and relu.saute


def test_champ_manquant_ou_inconnu_refuse():
    with pytest.raises(ValidationError):
        Eval(pas=25, epoque=0.3)  # type: ignore[call-arg]
    with pytest.raises(ValidationError):
        Eval(pas=25, epoque=0.3, perte_val=0.6, loss=0.6)  # type: ignore[call-arg]


def test_lire_signale_la_ligne_fautive(tmp_path):
    chemin = tmp_path / "journal.jsonl"
    Journal(chemin).ecrire(pas(1))
    with chemin.open("a", encoding="utf-8") as f:
        f.write('{"type": "inconnu"}\n')
    with pytest.raises(ValueError, match="ligne 2"):
        lire(chemin)


def test_par_type():
    groupes = par_type([pas(1), pas(2), Eval(pas=2, epoque=0.03, perte_val=0.7)])
    assert [g["pas"] for g in groupes["pas"]] == [1, 2]
    assert groupes["eval"] == [{"pas": 2, "epoque": 0.03, "perte_val": 0.7}]
