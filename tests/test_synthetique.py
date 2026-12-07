"""Tests du générateur de reçus synthétiques, sur un petit vocabulaire fabriqué à la main."""

import random
from collections import Counter

import pytest

from receipt_distill.donnees.exploration import feuilles
from receipt_distill.donnees.normalisation import CHAMPS_CORD, depuis_cord, montant, normaliser
from receipt_distill.donnees.synthetique import (
    ecrire_montant,
    ecrire_quantite,
    generer,
    generer_lot,
    tirer,
)
from receipt_distill.donnees.vocabulaire import STYLES, Vocabulaire, style_montant

DISPOSITIONS = ("Q N P", "N / Q U P", "N P", "N Q P", "N Q U P", "Q N U P")
GRAINES = 500


def vocab(**changements: object) -> Vocabulaire:
    """Vocabulaire où tout est possible : chaque champ, style et disposition peut sortir."""
    v = Vocabulaire(
        articles=[("NASI PUTIH", 5_000), ("ES TEH", 8_000), ("AYAM BAKAR", 27_273)],
        sous_articles=[("Less Ice", None), ("+Keju", 4_000)],
        libelles={champ: Counter({champ.upper(): 1}) for champ in CHAMPS_CORD},
        styles_montant=Counter(dict.fromkeys(STYLES, 1)),
        taux_rp=0.2,
        formes_quantite=Counter({"9": 1, "x9": 1, "9 X": 1}),
        nombre_articles=Counter({1: 1, 3: 1, 6: 1}),
        taux_champs=dict.fromkeys(CHAMPS_CORD, 0.5) | {"especes": 0.6, "rendu": 0.5},
        taux_prix_unitaire=0.3,
        taux_sous_articles=0.5,
        dispositions=Counter(dict.fromkeys(DISPOSITIONS, 1)),
        quantites=Counter({1: 3, 2: 1, 3: 1}),
        taux_arobase=0.3,
        taux_remise_negative=0.5,
        paiements=Counter({"especes": 2, "carte": 1, "paiement_electronique": 1, "aucun": 1}),
        gabarits_parasites=Counter({"Total Item: {n}": 1}),
        taux_parasites=0.3,
    )
    for cle, valeur in changements.items():
        setattr(v, cle, valeur)
    return v


LOT = generer_lot(vocab(), GRAINES)


@pytest.mark.parametrize(
    ("style", "attendu"),
    [
        ("9,999", "20,000"),
        ("9.999", "20.000"),
        ("9,999.99", "20,000.00"),
        ("9.999,99", "20.000,00"),
        ("9999", "20000"),
    ],
)
def test_ecrire_montant(style: str, attendu: str) -> None:
    """Chaque style s'écrit comme dans CORD et se relit à l'identique."""
    assert ecrire_montant(20_000, style) == attendu
    assert montant(attendu) == 20_000


def test_ecrire_montant_signe_et_rp() -> None:
    """Préfixe Rp, signe moins forcé ou porté par une valeur négative."""
    assert ecrire_montant(1_500, "9,999", rp=True) == "Rp 1,500"
    assert ecrire_montant(1_500, "9,999", negatif=True) == "-1,500"
    assert ecrire_montant(-27, "9.999") == "-27"


def test_ecrire_quantite() -> None:
    """La forme reçoit la quantité à la place du 9."""
    assert [ecrire_quantite(2, f) for f in ["9", "x9", "9 X"]] == ["2", "x2", "2 X"]


def test_tirer_suit_les_frequences() -> None:
    """Une clé trois fois plus fréquente sort environ trois fois plus souvent."""
    rng = random.Random(0)
    tirages = Counter(tirer(rng, Counter({"a": 3, "b": 1})) for _ in range(4_000))
    assert 2.6 < tirages["a"] / tirages["b"] < 3.4


def test_meme_graine_memes_recus() -> None:
    """Déterminisme : même graine, mêmes reçus ; autre graine, autres reçus."""
    assert generer_lot(vocab(), 20, graine=1) == generer_lot(vocab(), 20, graine=1)
    assert generer_lot(vocab(), 20, graine=1) != generer_lot(vocab(), 20, graine=2)


def test_identifiants() -> None:
    """Identifiants uniques et partie dédiée."""
    assert len({r["id"] for r in LOT}) == GRAINES
    assert LOT[7]["id"] == "synth-00007"
    assert {r["partie"] for r in LOT} == {"synthetique"}


def test_valeurs_recopiees_du_texte() -> None:
    """Chaque valeur de la vérité figure telle quelle dans le texte (règle « recopie »)."""
    for r in LOT:
        for chemin, valeur in feuilles(r["gt_parse"]):
            assert valeur in r["texte"], (r["id"], chemin, valeur)


def test_normalisation_sans_alerte() -> None:
    """depuis_cord puis normaliser lisent chaque reçu sans aucune alerte."""
    for r in LOT:
        brut, journal = depuis_cord(r["gt_parse"])
        _, journal_norm = normaliser(brut)
        assert journal == journal_norm == [], r["id"]


def test_arithmetique() -> None:
    """Quantité x prix unitaire, sous-total, total et rendu sont cohérents."""
    for r in LOT:
        recu, _ = normaliser(depuis_cord(r["gt_parse"])[0])
        for a in recu.articles:
            if a.quantite is not None and a.prix_unitaire is not None:
                assert a.quantite * a.prix_unitaire == a.prix
        lignes = sum(
            (a.prix or 0) + sum(s.prix or 0 for s in a.sous_articles) for a in recu.articles
        )
        if recu.sous_total is not None:
            assert recu.sous_total == lignes
        if recu.total is not None:
            ajouts = (recu.service or 0) + (recu.taxe or 0) + (recu.autres_frais or 0)
            assert recu.total == lignes - (recu.remise or 0) + ajouts
            if recu.especes is not None and recu.rendu is not None:
                assert recu.especes - recu.total == recu.rendu
            for moyen in (recu.carte, recu.paiement_electronique):
                assert moyen in (None, recu.total)


def test_un_seul_moyen_de_paiement() -> None:
    """Jamais deux moyens de paiement sur le même reçu ; pas de rendu sans espèces."""
    for r in LOT:
        brut, _ = depuis_cord(r["gt_parse"])
        assert (
            sum(getattr(brut, m) is not None for m in ("especes", "carte", "paiement_electronique"))
            <= 1
        )
        assert brut.rendu is None or brut.especes is not None


def test_tout_finit_par_sortir() -> None:
    """Sur 500 reçus, chaque champ du schéma et chaque style apparaissent au moins une fois."""
    vus = Counter[str]()
    for r in LOT:
        brut, _ = depuis_cord(r["gt_parse"])
        vus.update(champ for champ in CHAMPS_CORD if getattr(brut, champ) is not None)
        vus.update(["sous_articles"] if any(a.sous_articles for a in brut.articles) else [])
        vus.update(["parasite"] if "Total Item:" in r["texte"] else [])
        vus.update([f"style {s}"] if (s := style_montant(brut.total)) else [])
    styles = {f"style {s}" for s in STYLES}
    assert set(CHAMPS_CORD) | {"sous_articles", "parasite"} | styles <= set(vus)


@pytest.mark.parametrize("dispo", DISPOSITIONS)
def test_chaque_disposition(dispo: str) -> None:
    """La disposition imposée est respectée : quantité et prix unitaire dans la vérité si imprimés."""
    r = generer(vocab(dispositions=Counter({dispo: 1})), random.Random(3), 0)
    for a in r["gt_parse"]["menu"]:
        assert ("cnt" in a) == ("Q" in dispo)
        assert ("unitprice" in a) == ("U" in dispo)
    premiere = r["texte"].split("\n")[0]
    nom = r["gt_parse"]["menu"][0]["nm"]
    assert premiere.startswith(nom) == dispo.startswith("N")
