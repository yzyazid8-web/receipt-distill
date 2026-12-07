"""Tests du bruit de type OCR."""

import random

import pytest
from fabriques import vocab

from receipt_distill.donnees.bruit import (
    GROUPES,
    LETTRE_CHIFFRE,
    Reglages,
    abimer_mot,
    admissible,
    bruiter,
    copies_bruitees,
    couper,
    coupures_possibles,
    fusionner,
    inverser,
    mots_proteges,
    noms_du_menu,
    remplacer_mots,
    remplacer_noms,
    tirer_remplacements,
)
from receipt_distill.donnees.exploration import feuilles
from receipt_distill.donnees.normalisation import depuis_cord, normaliser
from receipt_distill.donnees.synthetique import generer_lot
from receipt_distill.donnees.vocabulaire import construire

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


# structure

LIGNES = TEXTE.split("\n")
VALEURS = [v for _, v in feuilles(GT)]
NOMS = noms_du_menu(GT)


def ordre_des_noms(texte: str) -> list[str]:
    """Noms d'articles présents dans le texte, triés par première apparition."""
    noms = ["NASI PUTIH", "ES TEH"]
    return sorted((n for n in noms if n in texte), key=texte.find)


def test_noms_du_menu() -> None:
    """Articles et sous-articles, nom en liste compris."""
    assert NOMS == ["NASI PUTIH", "ES TEH", "Less Ice"]


def test_coupures_possibles() -> None:
    """Jamais à l'intérieur d'une valeur : ni dans '2 x', ni dans 'NASI PUTIH', ni dans 'Rp 15,000'."""
    assert coupures_possibles("2 x NASI PUTIH 10,000", VALEURS) == [3, 14]
    assert coupures_possibles("TOTAL Rp 15,000", VALEURS) == [5]
    assert coupures_possibles("ES TEH", VALEURS) == []


def test_taux_nul_ne_change_rien() -> None:
    """À taux 0, les trois opérations rendent les lignes inchangées."""
    rng = random.Random(0)
    assert couper(LIGNES, VALEURS, rng, 0.0) == (LIGNES, 0)
    assert fusionner(LIGNES, rng, 0.0) == (LIGNES, 0)
    assert inverser(LIGNES, NOMS, rng, 0.0) == (LIGNES, 0)


def test_couper() -> None:
    """À taux 1, chaque ligne coupable l'est une fois ; les valeurs restent entières."""
    lignes, n = couper(LIGNES, VALEURS, random.Random(0), 1.0)
    assert n == 4  # 'ES TEH' et 'Less Ice' ne peuvent pas être coupées
    assert len(lignes) == len(LIGNES) + n
    texte = "\n".join(lignes)
    assert all(v in texte for v in VALEURS)


def test_fusionner() -> None:
    """À taux 1, les lignes sont fusionnées deux à deux ; les mots ne changent pas."""
    lignes, n = fusionner(LIGNES, random.Random(0), 1.0)
    assert n == 3 and len(lignes) == 3
    assert lignes[0] == "2 x NASI PUTIH 10,000 ES TEH"
    assert " ".join(lignes).split() == TEXTE.split()


def test_inverser_garde_l_ordre_du_menu() -> None:
    """Jamais deux lignes du menu inversées entre elles ; une ligne du menu et une autre, oui."""
    lignes, n = inverser(LIGNES, NOMS, random.Random(0), 1.0)
    assert n == 2
    assert lignes == [
        "2 x NASI PUTIH 10,000",
        "ES TEH",
        "TOTAL Rp 15,000",  # inversée avec la ligne de sous-article
        "Less Ice",
        "Kembali 5,000",  # inversée avec la ligne des espèces
        "CASH 20,000",
    ]


def test_structure_garde_valeurs_et_ordre() -> None:
    """Sur 300 graines et des taux forts, valeurs entières et ordre des articles conservés."""
    for graine in range(300):
        rng = random.Random(graine)
        lignes, _ = couper(LIGNES, VALEURS, rng, 0.3)
        lignes, _ = fusionner(lignes, rng, 0.3)
        lignes, _ = inverser(lignes, NOMS, rng, 0.3)
        texte = "\n".join(lignes)
        assert all(v in texte for v in VALEURS), graine
        assert ordre_des_noms(texte) == ["NASI PUTIH", "ES TEH"], graine


# assemblage

RECU = {"id": "train-001", "partie": "train", "texte": TEXTE, "gt_parse": GT, "lignes": []}
FORTS = Reglages(mots=0.3, coupures=0.3, fusions=0.3, inversions=0.3)


def test_bruiter_sans_bruit() -> None:
    """Réglages à 0 : même texte, même vérité ; seuls l'identifiant et la trace changent."""
    copie = bruiter(RECU, random.Random(0), Reglages(0, 0, 0, 0))
    assert copie["id"] == "train-001-b"
    assert copie["partie"] == "train"
    assert (copie["texte"], copie["gt_parse"]) == (TEXTE, GT)
    assert copie["bruit"] == {
        "mots": {},
        "coupures": 0,
        "fusions": 0,
        "inversions": 0,
        "reglages": {"mots": 0, "coupures": 0, "fusions": 0, "inversions": 0},
    }


def test_bruiter_deterministe_et_sans_effet_sur_l_original() -> None:
    """Même graine, même copie ; le reçu d'origine n'est pas modifié."""
    avant = repr(RECU)
    assert bruiter(RECU, random.Random(3), FORTS) == bruiter(RECU, random.Random(3), FORTS)
    assert repr(RECU) == avant


def test_bruiter_trace_coherente() -> None:
    """La trace dit ce qui a changé : mots abîmés présents, nombre de lignes cohérent."""
    for graine in range(200):
        copie = bruiter(RECU, random.Random(graine), FORTS)
        trace = copie["bruit"]
        # un mot abîmé avec une espace en trop peut ensuite être coupé, voire ses morceaux
        # éloignés par une inversion : chaque morceau doit rester un mot du texte
        mots_du_texte = set(copie["texte"].split())
        for abime in trace["mots"].values():
            assert set(abime.split()) <= mots_du_texte
        lignes = len(TEXTE.split("\n")) + trace["coupures"] - trace["fusions"]
        assert len(copie["texte"].split("\n")) == lignes


def test_bruiter_garde_valeurs_montants_et_ordre() -> None:
    """Sur 300 graines : recopie, montants et quantités intacts, ordre des articles conservé."""
    reference = normaliser(depuis_cord(GT)[0])[0]
    for graine in range(300):
        copie = bruiter(RECU, random.Random(graine), FORTS)
        assert all(v in copie["texte"] for _, v in feuilles(copie["gt_parse"])), graine
        recu = normaliser(depuis_cord(copie["gt_parse"])[0])[0]
        assert recu.total == reference.total
        assert [(a.quantite, a.prix) for a in recu.articles] == [
            (a.quantite, a.prix) for a in reference.articles
        ]
        noms = [a.nom or "" for a in recu.articles]
        assert sorted(noms, key=copie["texte"].find) == noms, graine


def test_bruiter_lot_synthetique() -> None:
    """Sur 300 reçus synthétiques bruités : recopie et normalisation sans alerte."""
    for recu in generer_lot(vocab(), 300):
        copie = bruiter(recu, random.Random(recu["id"]), FORTS)
        assert all(v in copie["texte"] for _, v in feuilles(copie["gt_parse"])), recu["id"]
        brut, journal = depuis_cord(copie["gt_parse"])
        assert journal == normaliser(brut)[1] == [], recu["id"]


def test_vocabulaire_refuse_les_copies_bruitees() -> None:
    """Le vocabulaire ne se construit que sur des reçus propres."""
    with pytest.raises(ValueError, match="sans bruit"):
        construire([bruiter(RECU, random.Random(0))])


def test_copies_bruitees_ecarte_les_identiques() -> None:
    """Seules les copies réellement modifiées sont gardées ; les écartées sont comptées."""
    recus = [{**RECU, "id": f"train-{i:03d}"} for i in range(50)]
    gardees, ecartees = copies_bruitees(recus, random.Random(0), Reglages(0.05, 0.02, 0.02, 0.02))
    assert len(gardees) + ecartees == 50
    assert 0 < len(gardees) < 50
    assert all(c["texte"] != TEXTE for c in gardees)
    assert copies_bruitees(recus, random.Random(0), Reglages(0, 0, 0, 0)) == ([], 50)
