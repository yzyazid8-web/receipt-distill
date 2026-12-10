"""Tests du bruit appliqué aux reçus étiquetés par le professeur."""

import random

from receipt_distill.donnees.bruit import (
    Reglages,
    bruiter_etiquette,
    etiquettes_bruitees,
    remplacer_mots,
    renommer,
    vers_cord,
)
from receipt_distill.donnees.filtrage import valeurs, valeurs_absentes
from receipt_distill.schema import ExtractionBrute

TEXTE = "2 x NASI PUTIH 10,000\nES TEH\nLess Ice\nTOTAL Rp 15,000\nCASH 20,000\nKembali 5,000"
RECU = {"id": "train-001", "partie": "train", "texte": TEXTE, "gt_parse": {}, "lignes": []}
FORTS = Reglages(mots=0.3, coupures=0.3, fusions=0.3, inversions=0.3)


def etiquette(**changements: object) -> ExtractionBrute:
    """Étiquette du professeur cohérente avec TEXTE."""
    vide = {"prix_unitaire": None, "remise": None, "sous_articles": []}
    donnees = {
        "articles": [
            {**vide, "nom": "NASI PUTIH", "quantite": "2 x", "prix": "10,000"},
            {
                **vide,
                "nom": "ES TEH",
                "quantite": None,
                "prix": None,
                "sous_articles": [{"nom": "Less Ice", "quantite": None, "prix": None}],
            },
        ],
        "sous_total": None,
        "remise": None,
        "service": None,
        "taxe": None,
        "autres_frais": None,
        "total": "Rp 15,000",
        "especes": "20,000",
        "carte": None,
        "paiement_electronique": None,
        "rendu": "5,000",
    }
    donnees.update(changements)
    return ExtractionBrute.model_validate(donnees)


def hors_noms(extraction: ExtractionBrute) -> list[tuple[str, str]]:
    """Valeurs autres que les noms : montants et quantités."""
    return [(c, v) for c, v in valeurs(extraction) if not c.endswith("nom")]


# conversion et renommage


def test_vers_cord_sans_valeurs_nulles():
    assert vers_cord(etiquette()) == {
        "menu": [
            {"nm": "NASI PUTIH", "cnt": "2 x", "price": "10,000"},
            {"nm": "ES TEH", "sub": [{"nm": "Less Ice"}]},
        ],
        "total": {"total": "Rp 15,000", "especes": "20,000", "rendu": "5,000"},
    }


def test_renommer_touche_seulement_les_noms():
    original = etiquette()
    renomme = renommer(original, {"NASI": "NA5I", "Less": "Les"})
    assert [a.nom for a in renomme.articles] == ["NA5I PUTIH", "ES TEH"]
    assert renomme.articles[1].sous_articles[0].nom == "Les Ice"
    assert hors_noms(renomme) == hors_noms(original)
    assert original.articles[0].nom == "NASI PUTIH"


# copie bruitée


def test_bruiter_etiquette_noms_suivent_le_texte_montants_intacts():
    original = etiquette()
    for graine in range(300):
        copie = bruiter_etiquette(RECU, original, random.Random(graine), FORTS)
        assert copie["id"] == "train-001-b"
        assert hors_noms(copie["extraction"]) == hors_noms(original), graine
        mots = copie["bruit"]["mots"]
        attendus = [remplacer_mots(a.nom or "", mots) for a in original.articles]
        assert [a.nom for a in copie["extraction"].articles] == attendus, graine


def test_etiquettes_bruitees_sans_bruit_toutes_identiques():
    etiquettes = [{"id": "train-001", "extraction": etiquette()}]
    copies, bilan = etiquettes_bruitees(
        etiquettes, {"train-001": RECU}, random.Random(0), Reglages(0, 0, 0, 0)
    )
    assert copies == []
    assert bilan == {"gardees": 0, "identiques": 1, "perdues": 0}


def test_etiquettes_bruitees_ecarte_les_valeurs_perdues():
    # nom sur deux lignes : une inversion peut séparer ses morceaux
    texte = "ES TEH\nMANIS 5,000\nTOTAL 5,000"
    recu = {**RECU, "texte": texte}
    extraction = etiquette(
        articles=[
            {
                "nom": "ES TEH MANIS",
                "quantite": None,
                "prix_unitaire": None,
                "prix": "5,000",
                "remise": None,
                "sous_articles": [],
            }
        ],
        total="5,000",
        especes=None,
        rendu=None,
    )
    etiquettes = [{"id": f"train-{i:03d}", "extraction": extraction} for i in range(200)]
    recus = {e["id"]: {**recu, "id": e["id"]} for e in etiquettes}
    copies, bilan = etiquettes_bruitees(etiquettes, recus, random.Random(0), Reglages(0, 0, 0, 1))
    assert bilan["perdues"] > 0
    assert bilan["gardees"] + bilan["identiques"] + bilan["perdues"] == 200
    assert all(valeurs_absentes(c["extraction"], c["texte"]) == [] for c in copies)
