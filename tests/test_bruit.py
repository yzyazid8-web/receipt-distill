"""Tests du bruit de type OCR."""

import random

import pytest

from receipt_distill.donnees.bruit import (
    GROUPES,
    LETTRE_CHIFFRE,
    abimer_mot,
    admissible,
    mots_proteges,
    remplacer_mots,
    remplacer_noms,
    tirer_remplacements,
)
from receipt_distill.donnees.exploration import feuilles
from receipt_distill.donnees.normalisation import depuis_cord, normaliser

TEXTE = "2 x NASI PUTIH 10,000\nES TEH\nLess Ice\nTOTAL Rp 15,000\nCASH 20,000\nKembali 5,000"
GT = {
    "menu": [
        {"nm": "NASI PUTIH", "cnt": "2 x", "price": "10,000"},
        {"nm": ["ES TEH"], "price": "5,000", "sub": [{"nm": "Less Ice"}]},
    ],
    "total": {"total_price": "Rp 15,000", "cashprice": "20,000", "changeprice": "5,000"},
}


@pytest.mark.parametrize(
    ("mot", "attendu"),
    [
        ("NASI", True),
        ("TOTAL", True),
        ("x", False),
        ("10,000", False),
        ("A2", False),
        ("--", False),
    ],
)
def test_admissible(mot: str, attendu: bool) -> None:
    """Seuls les mots d'au moins deux caractères, avec une lettre et sans chiffre."""
    assert admissible(mot) is attendu


def test_abimer_mot_change_toujours_le_mot() -> None:
    """Sur 2 000 tirages, le mot abîmé diffère toujours de l'original et n'est jamais vide."""
    rng = random.Random(0)
    for mot in ["NASI", "Kembali", "TEH", "rnilk", "ES"] * 400:
        abime = abimer_mot(mot, rng)
        assert abime and abime != mot


def test_abimer_mot_produit_chaque_erreur() -> None:
    """Confusion lettre-chiffre, groupe de lettres, perte, doublement et espace finissent par sortir."""
    rng = random.Random(0)
    sorties = {abimer_mot("CLOSEcorn", rng) for _ in range(500)}
    assert "CL0SEcorn" in sorties  # O -> 0
    assert "CLOSEcom" in sorties  # rn -> m
    assert any(len(s) == len("CLOSEcorn") - 1 for s in sorties)  # perte
    assert any(len(s) == len("CLOSEcorn") + 1 and " " not in s for s in sorties)  # doublement
    assert any(" " in s for s in sorties)  # espace en trop


def test_tables_de_confusion() -> None:
    """Les confusions vont d'une lettre vers un chiffre, ou entre groupes de lettres."""
    assert all(c.isalpha() and v.isdigit() for c, v in LETTRE_CHIFFRE.items())
    assert all(g.isalpha() and v.isalpha() for g, v in GROUPES.items())


def test_mots_proteges() -> None:
    """Les mots des montants et quantités sont protégés, pas ceux des noms."""
    proteges = mots_proteges(GT)
    assert {"x", "Rp", "10,000", "15,000"} <= proteges
    assert not {"NASI", "TEH", "Less"} & proteges


def test_tirer_remplacements() -> None:
    """Taux 0 : rien ; taux 1 : tous les mots admissibles et non protégés, jamais 'Rp' ni 'x'."""
    assert tirer_remplacements(TEXTE, GT, random.Random(0), 0.0) == {}
    tous = tirer_remplacements(TEXTE, GT, random.Random(0), 1.0)
    assert set(tous) == {"NASI", "PUTIH", "ES", "TEH", "Less", "Ice", "TOTAL", "CASH", "Kembali"}


def test_meme_graine_memes_remplacements() -> None:
    """Déterminisme du tirage."""
    un = tirer_remplacements(TEXTE, GT, random.Random(5), 0.5)
    deux = tirer_remplacements(TEXTE, GT, random.Random(5), 0.5)
    assert un == deux


def test_remplacer_mots_entiers() -> None:
    """Seuls les mots entiers sont remplacés ; lignes et espaces sont conservées."""
    texte = remplacer_mots("NASI NASIONAL\nNASI", {"NASI": "NAS1"})
    assert texte == "NAS1 NASIONAL\nNAS1"


def test_la_verite_suit_le_texte() -> None:
    """Après bruit, chaque valeur figure dans le texte et les montants sont inchangés."""
    rem = tirer_remplacements(TEXTE, GT, random.Random(0), 1.0)
    texte, gt = remplacer_mots(TEXTE, rem), remplacer_noms(GT, rem)
    assert texte != TEXTE
    assert all(valeur in texte for _, valeur in feuilles(gt))
    assert gt["menu"][1]["nm"][0] == f"{rem['ES']} {rem['TEH']}"  # nom en liste (CORD)
    avant = normaliser(depuis_cord(GT)[0])[0]
    apres = normaliser(depuis_cord(gt)[0])[0]
    assert apres.total == avant.total
    assert [a.prix for a in apres.articles] == [a.prix for a in avant.articles]
    assert [a.quantite for a in apres.articles] == [a.quantite for a in avant.articles]


def test_remplacer_noms_ne_modifie_pas_l_original() -> None:
    """La vérité d'origine n'est pas modifiée (copie)."""
    remplacer_noms(GT, {"NASI": "NAS1"})
    assert GT["menu"][0]["nm"] == "NASI PUTIH"
