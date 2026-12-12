"""Tests de la décontamination entraînement / évaluation."""

from receipt_distill.donnees.decontamination import (
    chiffres,
    decontaminer,
    jumeaux,
    origine,
    signature,
)
from receipt_distill.eleve import cible
from receipt_distill.schema import ExtractionBrute


def extraction(*articles: tuple[str, str], total: str | None = None) -> ExtractionBrute:
    """Extraction minimale : articles (nom, prix) et total."""
    return ExtractionBrute.model_validate(
        {"articles": [{"nom": n, "prix": p} for n, p in articles], "total": total}
    )


def exemple(id_exemple: str, x: ExtractionBrute, source: str = "reel") -> dict[str, str]:
    """Exemple d'entraînement au format du jeu."""
    return {"id": id_exemple, "source": source, "texte": f"texte {id_exemple}", "cible": cible(x)}


COMMANDE = extraction(("REDBEAN BREAD", "9,000"), ("SAUSAGE ROLL", "12,000"), total="21,000")


# comparaison


def test_chiffres_et_signature_ignorent_le_format_des_montants():
    assert chiffres("Rp 30.000") == chiffres("30,000") == "30000"
    assert chiffres(None) == ""
    relu = extraction(("SAUSAGE ROLL", "12.000"), ("REDBEAN BRE/D", "9.000"), total="Rp 21.000")
    assert signature(relu) == signature(COMMANDE)


def test_origine_d_une_copie_bruitee():
    assert origine("train-012-b") == "train-012"
    assert origine("synth-00001") == "synth-00001"


# jumeaux


def test_jumeaux_meme_commande_relue_avec_erreurs_d_ocr():
    relu = extraction(("REDBEAN BRE/D", "9.000"), ("SAUSAGE ROLL", "12.000"), total="21.000")
    paires = jumeaux({"test-001": ("a", relu)}, {"train-001": ("a", COMMANDE)})
    assert [(p["evaluation"], p["entrainement"]) for p in paires] == [("test-001", "train-001")]
    assert paires[0]["texte"] == 1.0


def test_jumeaux_meme_prix_autre_article_n_est_pas_un_jumeau():
    autre = extraction(("CINNAMON SUGAR", "17,000"), total="17,000")
    meme_prix = extraction(("TRIPPLE CHEESE", "17,000"), total="17,000")
    assert jumeaux({"test-001": ("a", autre)}, {"train-001": ("b", meme_prix)}) == []


def test_jumeaux_montants_differents_ne_sont_pas_compares():
    plus_cher = extraction(("REDBEAN BREAD", "9,000"), ("SAUSAGE ROLL", "12,000"), total="22,000")
    assert jumeaux({"test-001": ("a", plus_cher)}, {"train-001": ("a", COMMANDE)}) == []


def test_jumeaux_ignore_les_recus_sans_nom_d_article():
    sans_nom = ExtractionBrute.model_validate({"articles": [{"prix": "5,000"}], "total": "5,000"})
    assert jumeaux({"test-001": ("a", sans_nom)}, {"train-001": ("a", sans_nom)}) == []


# retrait


def test_decontaminer_retire_l_original_et_sa_copie_dans_les_deux_variantes():
    autre = extraction(("ES TEH", "5,000"), total="5,000")
    reference = [
        exemple("train-001", COMMANDE),
        exemple("train-001-b", COMMANDE, "reel_bruite"),
        exemple("train-002", autre),
    ]
    # le professeur s'est trompé sur le total : la variante distillation diffère, pas les textes
    distillation = [*reference[:2], exemple("train-002", extraction(("ES TEH", "5,000")))]
    evaluation = {"test-001": ("texte", COMMANDE)}

    garde_d, garde_r, bilan = decontaminer(distillation, reference, evaluation)

    assert [e["id"] for e in garde_d] == [e["id"] for e in garde_r] == ["train-002"]
    assert garde_d[0] is distillation[2]
    assert bilan["origines_retirees"] == ["train-001"]
    assert bilan["exemples_retires"] == {"reel": 1, "reel_bruite": 1}
    assert bilan["evaluation_touches"] == 1
    # une fois retirés, il ne reste plus aucun jumeau
    assert decontaminer(garde_d, garde_r, evaluation)[2]["paires"] == []
