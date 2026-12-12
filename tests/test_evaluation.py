"""Tests du harnais d'évaluation, sur des cas calculés à la main."""

import json

import pytest

from receipt_distill.evaluation.comparaison import (
    apparier,
    extraire_json,
    lire_prediction,
    nom_souple,
    score,
)
from receipt_distill.evaluation.metriques import (
    agreger,
    coherent,
    evaluer_recu,
    f1,
    quantites_canoniques,
)
from receipt_distill.schema import Article, Recu

GT = {
    "menu": [
        {"nm": "NASI PUTIH", "cnt": "2", "price": "10,000"},
        {"nm": "ES TEH", "cnt": "1", "price": "5,000"},
    ],
    "sub_total": {"subtotal_price": "15,000", "tax_price": "1,500"},
    "total": {"total_price": "16,500", "cashprice": "20,000", "changeprice": "3,500"},
}
VIDE = dict.fromkeys(
    ["sous_total", "remise", "service", "taxe", "autres_frais", "total", "especes", "carte"]
    + ["paiement_electronique", "rendu"]
)


def article_brut(nom: str, quantite: str | None, prix: str) -> dict:
    """Article au format de la réponse attendue."""
    return {
        "nom": nom,
        "quantite": quantite,
        "prix_unitaire": None,
        "prix": prix,
        "remise": None,
        "sous_articles": [],
    }


def reponse(**changements: object) -> str:
    """Réponse JSON correcte pour GT, avec des changements éventuels."""
    corps = {
        "articles": [
            article_brut("NASI PUTIH", "2", "10,000"),
            article_brut("ES TEH", "1", "5,000"),
        ],
        **VIDE,
        "sous_total": "15,000",
        "taxe": "1,500",
        "total": "16,500",
        "especes": "20,000",
        "rendu": "3,500",
    }
    return json.dumps(corps | changements)


def article(nom: str, quantite: float | None, prix: int) -> Article:
    """Article normalisé."""
    return Article(
        nom=nom, quantite=quantite, prix_unitaire=None, prix=prix, remise=None, sous_articles=[]
    )


# lecture


def test_extraire_json_d_un_bloc_markdown() -> None:
    """Le JSON est isolé du texte et du bloc ```json qui l'entourent."""
    assert extraire_json('Voici :\n```json\n{"a": 1}\n```') == '{"a": 1}'
    assert extraire_json("pas de JSON") == "pas de JSON"


def test_lire_prediction() -> None:
    """Lecture directe, lecture après nettoyage, ou échec."""
    assert lire_prediction(reponse())[1] is True
    brut, direct = lire_prediction(f"```json\n{reponse()}\n```")
    assert brut is not None and direct is False
    assert lire_prediction('{"total": "1"}') == (None, False)  # articles manquant
    assert lire_prediction('{"articles": []}')[0] is not None  # clé absente = null
    assert lire_prediction("{cassé") == (None, False)


def test_nom_souple() -> None:
    """Casse et espaces multiples ignorés."""
    assert nom_souple("  Nasi   PUTIH ") == "nasi putih"
    assert nom_souple(None) is None


# appariement


def test_score_ignore_les_nuls_des_deux_cotes() -> None:
    """nom, quantité et prix identiques : 3 ; prix_unitaire et remise nuls des deux côtés : 0."""
    a = article("NASI", 2, 10_000)
    assert score(a, a) == 3
    assert score(a, article("TEH", 1, 5_000)) == 0


def test_apparier_retrouve_l_ordre() -> None:
    """Articles prédits dans le désordre : chacun retrouve son article vrai."""
    vrais = [article("NASI", 2, 10_000), article("TEH", 1, 5_000), article("AYAM", 1, 25_000)]
    predits = [vrais[2], vrais[0], vrais[1]]
    assert sorted(apparier(predits, vrais)) == [(0, 2), (1, 0), (2, 1)]


def test_apparier_laisse_les_articles_sans_rien_en_commun() -> None:
    """Un article inventé n'est apparié à rien ; listes vides : aucune paire."""
    vrais = [article("NASI", 2, 10_000)]
    predits = [article("INVENTE", 3, 99_000), article("NASI", 2, 10_000)]
    assert apparier(predits, vrais) == [(1, 0)]
    assert apparier([], vrais) == []


# métriques d'un reçu


def test_reponse_parfaite() -> None:
    """Tout est juste : reçu correct, F1 de 1."""
    r = evaluer_recu(reponse(), GT)
    assert r["recu_correct"] and r["total_correct"] and r["json_valide"]
    assert all(r["champs"].values()) and all(r["champs_bruts"].values())
    assert r["coherent"] is True
    a = agreger([r])
    assert a["f1_champs"] == a["f1_articles"] == a["f1_donut"] == a["ted_acc"] == 1.0
    assert a["f1_donut_quantites"] == 1.0


def test_quantites_canoniques() -> None:
    """Le nombre seul est gardé, à toute profondeur ; une quantité sans nombre reste telle quelle."""
    brut = {
        "articles": [
            {"quantite": "1 x", "prix": "5,000", "sous_articles": [{"quantite": "x2"}]},
            {"quantite": "0,5KG"},
            {"quantite": "X"},
            {"quantite": None},
        ],
        "total": "16,500",
    }
    assert quantites_canoniques(brut) == {
        "articles": [
            {"quantite": "1", "prix": "5,000", "sous_articles": [{"quantite": "2"}]},
            {"quantite": "0.5"},
            {"quantite": "X"},
            {"quantite": None},
        ],
        "total": "16,500",
    }


def test_f1_donut_quantites_ignore_la_convention() -> None:
    """'2 x' au lieu de '2' : faute pour la F1 de Donut, pas pour sa variante sur les quantités."""
    gt = {**GT, "menu": [{**GT["menu"][0], "cnt": "2 x"}, GT["menu"][1]]}
    a = agreger([evaluer_recu(reponse(), gt)])
    assert a["f1_donut"] < 1.0
    assert a["f1_donut_quantites"] == 1.0


def test_meme_montant_autre_ecriture() -> None:
    """'16.500' vaut 16 500 : juste en normalisé, faux en chaîne brute."""
    r = evaluer_recu(reponse(total="16.500"), GT)
    assert r["champs"]["total"] and not r["champs_bruts"]["total"]
    assert r["recu_correct"]


def test_reponse_invalide_tout_faux() -> None:
    """Une réponse illisible compte faux partout, champs nuls compris."""
    r = evaluer_recu("je ne sais pas", GT)
    assert not r["json_valide"] and not r["recu_correct"] and not r["total_correct"]
    assert not any(r["champs"].values())
    assert r["coherent"] is None
    assert r["ted_acc"] == 0.0
    # 5 champs non nuls manqués, 2 articles manqués
    assert r["compteur"]["champs.fn"] == 5 and r["compteur"]["articles.fn"] == 2


def test_un_total_faux_compte_fp_et_fn() -> None:
    """Valeur fausse : un faux positif (prédit faux) et un faux négatif (vrai manqué)."""
    r = evaluer_recu(reponse(total="16,000"), GT)
    c = r["compteur"]
    assert (c["champs.vp"], c["champs.fp"], c["champs.fn"]) == (4, 1, 1)
    assert not r["total_correct"] and not r["recu_correct"]
    assert r["coherent"] is False  # 15 000 + 1 500 != 16 000


def test_piege_des_nuls() -> None:
    """Tout à null : 50 % d'exactitude sur les champs (les nuls sont justes), mais F1 nul."""
    r = evaluer_recu(reponse(**dict.fromkeys(VIDE), articles=[]), GT)
    assert sum(r["champs"].values()) / len(r["champs"]) == 0.5
    assert agreger([r])["f1_champs"] == 0.0


def test_article_oublie_et_article_invente() -> None:
    """Un article oublié (FN) et un inventé (FP) ; l'autre reste juste grâce à l'appariement."""
    articles = [article_brut("AYAM", "1", "25,000"), article_brut("ES TEH", "1", "5,000")]
    r = evaluer_recu(reponse(articles=articles), GT)
    c = r["compteur"]
    assert (c["articles.vp"], c["articles.fp"], c["articles.fn"]) == (1, 1, 1)
    assert (c["prix.vp"], c["prix.fp"], c["prix.fn"]) == (1, 1, 1)


def test_nom_souple_rattrape_la_casse() -> None:
    """'nasi putih' : faux en strict, juste en souple."""
    articles = [article_brut("nasi putih", "2", "10,000"), article_brut("ES TEH", "1", "5,000")]
    c = evaluer_recu(reponse(articles=articles), GT)["compteur"]
    assert c["nom.vp"] == 1 and c["nom.fn"] == 1
    assert c["nom_souple.vp"] == 2


# agrégation


def test_f1() -> None:
    """Valeurs connues, et 1 quand il n'y avait rien à trouver."""
    assert f1(1, 1, 1) == 0.5
    assert f1(0, 0, 0) == 1.0
    assert f1(0, 2, 3) == 0.0


def test_agreger_moyennes_et_micro_f1() -> None:
    """Deux reçus : un parfait, un invalide."""
    a = agreger([evaluer_recu(reponse(), GT), evaluer_recu("???", GT)])
    assert a["recus"] == 2
    assert a["recu_correct"] == a["json_valide"] == a["total_correct"] == 0.5
    assert a["exactitude_champs"]["total"] == 0.5
    # micro : 5 VP pour le parfait, 5 FN pour l'invalide
    assert a["f1_champs"] == pytest.approx(2 * 5 / (2 * 5 + 0 + 5))
    assert a["coherence"] == 1.0  # seul le reçu valide compte


def test_coherent() -> None:
    """Cohérent, incohérent, ou impossible à dire."""
    base = dict.fromkeys(
        ["remise", "service", "taxe", "autres_frais", "especes", "carte"]
        + ["paiement_electronique", "rendu"]
    )
    ok = Recu(articles=[], sous_total=10_000, total=11_000, **base | {"taxe": 1_000})
    assert coherent(ok) is True
    assert coherent(ok.model_copy(update={"total": 12_000})) is False
    assert coherent(ok.model_copy(update={"sous_total": None})) is None
