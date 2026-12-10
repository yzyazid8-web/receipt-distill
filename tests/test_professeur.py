"""Tests du professeur, avec un faux client Groq (aucun appel réseau)."""

import json
from types import SimpleNamespace

import groq
import httpx
import pytest

from receipt_distill.professeur import (
    ID_EXEMPLE,
    REGLES,
    a_faire,
    consigne,
    consigne_depuis,
    empreinte,
    enregistrer,
    etiqueter,
    format_reponse,
    messages,
    pause_apres,
    schema_strict,
    sous_ensemble,
    valider,
)
from receipt_distill.schema import ExtractionBrute

VIDE = dict.fromkeys(
    [
        "sous_total",
        "remise",
        "service",
        "taxe",
        "autres_frais",
        "total",
        "especes",
        "carte",
        "paiement_electronique",
        "rendu",
    ]
)
VALIDE = json.dumps({"articles": [], **VIDE, "total": "18,000"})


class FauxClient:
    """Imite `client.chat.completions.create` en renvoyant un contenu fixé."""

    def __init__(self, contenu: str) -> None:
        self.appels: list[dict] = []
        usage = SimpleNamespace(model_dump=lambda: {"total_tokens": 500})
        self.reponse = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=contenu))], usage=usage
        )
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.appels.append(kwargs)
        return self.reponse


def test_consigne_contient_regles_et_exemple() -> None:
    """La consigne définit `prix` et contient la réponse d'exemple en JSON."""
    reponse = ExtractionBrute.model_validate({"articles": [], **VIDE, "total": "8,000"})
    texte = consigne("TOTAL 8,000", reponse)
    assert "montant total de la ligne" in texte
    assert "TOTAL 8,000" in texte
    assert reponse.model_dump_json() in texte


def test_empreinte_change_avec_la_consigne() -> None:
    """Deux consignes différentes ont deux empreintes différentes."""
    assert empreinte("a") != empreinte("b")
    assert len(empreinte("a")) == 12


def test_formats_de_reponse() -> None:
    """Le format utilisé est le JSON simple ; le format strict porte notre schéma."""
    assert format_reponse() == {"type": "json_object"}
    strict = schema_strict()
    assert strict["json_schema"]["strict"] is True
    assert "articles" in strict["json_schema"]["schema"]["properties"]


def test_consigne_liste_toutes_les_cles() -> None:
    """Sans schéma envoyé, la consigne doit nommer chaque clé attendue."""
    for cle in ["articles", "sous_articles", "prix_unitaire", *VIDE]:
        assert f"`{cle}`" in REGLES


def test_valider() -> None:
    """Une réponse conforme est acceptée ; une réponse sans articles est rejetée avec son erreur."""
    extraction, erreur = valider(VALIDE)
    assert extraction is not None and erreur is None
    extraction, erreur = valider('{"total": "40.000"}')
    assert extraction is None and "articles" in erreur


def test_etiqueter_enregistre_tout() -> None:
    """L'enregistrement garde la réponse brute, l'usage, la validité et la consigne utilisée."""
    client = FauxClient(VALIDE)
    rec = etiqueter(client, "consigne", {"id": "train-001", "texte": "TOTAL 18,000"})
    assert rec["valide"] and rec["extraction"]["total"] == "18,000"
    assert rec["usage"] == {"total_tokens": 500}
    assert rec["empreinte_consigne"] == empreinte("consigne")
    assert client.appels[0]["messages"][1]["content"] == "TOTAL 18,000"


def test_reponse_invalide_gardee() -> None:
    """Une réponse invalide n'est pas jetée : elle est enregistrée avec son erreur."""
    rec = etiqueter(FauxClient("pas du json"), "c", {"id": "train-002", "texte": "x"})
    assert not rec["valide"] and rec["reponse"] == "pas du json" and rec["erreur"]


def test_a_faire_saute_cache_et_exemple(tmp_path) -> None:
    """Le cache à jour et l'exemple sont sautés ; un cache d'une ancienne consigne est refait."""
    recus = [{"id": "train-001"}, {"id": "train-002"}, {"id": "train-003"}, {"id": ID_EXEMPLE}]
    enregistrer(tmp_path, {"id": "train-001", "empreinte_consigne": "v2"})
    enregistrer(tmp_path, {"id": "train-003", "empreinte_consigne": "v1"})
    assert [r["id"] for r in a_faire(recus, tmp_path, "v2")] == ["train-002", "train-003"]


def test_sous_ensemble_reproductible() -> None:
    """Même graine, même tirage ; l'exemple n'est jamais tiré ; l'ordre d'origine est gardé."""
    recus = [{"id": f"train-{i:03d}"} for i in range(800)]
    a = sous_ensemble(recus, 400)
    assert a == sous_ensemble(recus, 400)
    assert len(a) == 400 and all(r["id"] != ID_EXEMPLE for r in a)
    assert a == sorted(a, key=lambda r: r["id"])


def test_pause_apres() -> None:
    """800 tokens en 1 s imposent 5 s de pause pour rester sous 8 000 tokens par minute."""
    assert pause_apres(800, 1.0) == 5.0
    assert pause_apres(100, 5.0) == 0.0


class ClientQuiRefuse:
    """Imite Groq qui refuse une génération (erreur 400) avec le code donné."""

    def __init__(self, code: str) -> None:
        self.code = code
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        reponse = httpx.Response(400, request=httpx.Request("POST", "https://groq.test"))
        corps = {"error": {"code": self.code, "failed_generation": '{"articles":[}'}}
        raise groq.BadRequestError("refus", response=reponse, body=corps)


def test_json_mal_forme_garde_comme_invalide() -> None:
    """Un JSON refusé par Groq devient un enregistrement invalide, sans arrêter le script."""
    rec = etiqueter(
        ClientQuiRefuse("json_validate_failed"), "consigne", {"id": "t-1", "texte": "x"}
    )
    assert rec["valide"] is False
    assert rec["reponse"] == '{"articles":[}'
    assert rec["usage"] is None
    assert "json_validate_failed" in rec["erreur"]


def test_autre_erreur_400_remontee() -> None:
    """Une autre erreur 400 (requête mal construite) n'est pas masquée."""
    with pytest.raises(groq.BadRequestError):
        etiqueter(ClientQuiRefuse("autre"), "consigne", {"id": "t-1", "texte": "x"})


def test_consigne_depuis_et_messages() -> None:
    """Consigne standard prise sur le reçu d'exemple ; messages identiques pour tous les modèles."""
    exemple = {
        "id": ID_EXEMPLE,
        "texte": "TOTAL 8,000",
        "gt_parse": {"total": {"total_price": "8,000"}},
    }
    autre = {"id": "train-000", "texte": "AUTRE", "gt_parse": {}}
    systeme = consigne_depuis([autre, exemple])
    assert "TOTAL 8,000" in systeme and "AUTRE" not in systeme
    assert '"total":"8,000"' in systeme
    assert messages(systeme, "texte du reçu") == [
        {"role": "system", "content": systeme},
        {"role": "user", "content": "texte du reçu"},
    ]
