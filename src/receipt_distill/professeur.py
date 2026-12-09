"""Professeur : étiquetage des reçus par gpt-oss-120b (Groq), avec cache sur disque."""

import hashlib
import json
import random
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import groq
from pydantic import ValidationError

from receipt_distill.donnees.normalisation import depuis_cord
from receipt_distill.schema import ExtractionBrute, schema_json

MODELE = "openai/gpt-oss-120b"
LIMITE_TOKENS_MINUTE = 8_000  # offre gratuite de Groq

# reçu d'entraînement montré en exemple
ID_EXEMPLE = "train-764"

REGLES = """Tu extrais les informations d'un reçu de caisse à partir de son texte OCR.
Réponds uniquement par un objet JSON, avec exactement ces clés, dans cet ordre :
- `articles` : liste d'objets {`nom`, `quantite`, `prix_unitaire`, `prix`, `remise`,
  `sous_articles`}, où `sous_articles` est une liste d'objets {`nom`, `quantite`, `prix`} ;
- puis `sous_total`, `remise`, `service`, `taxe`, `autres_frais`, `total`, `especes`, `carte`,
  `paiement_electronique`, `rendu`.

Définitions :
- `prix` : montant total de la ligne (quantité × prix unitaire), pas le prix d'une unité.
- `prix_unitaire` : prix d'une unité, seulement s'il est imprimé sur la ligne.
- `remise` d'un article : remise propre à cet article ; `remise` du reçu : remise globale.
- `sous_articles` : lignes rattachées à un article (supplément, cuisson, composant d'un menu).
- `autres_frais` : autres montants du sous-total (arrondi, frais divers).
- `especes`, `carte`, `paiement_electronique` : montant payé par chaque moyen ; `rendu` :
  monnaie rendue.

Règles :
- Recopie chaque valeur exactement comme elle est écrite dans le texte (séparateurs, symboles,
  préfixes compris), sous forme de chaîne ; ne convertis rien, ne calcule rien.
- Toutes les clés sont toujours présentes : mets null pour toute information absente du reçu,
  et une liste vide s'il n'y a pas de sous-article. N'invente aucune valeur.
- Garde les articles dans l'ordre du reçu.
- Le reçu peut être en indonésien : « Kembali » ou « Kembalian » = monnaie rendue, « Tunai » =
  espèces, « PB1 » = taxe."""


def consigne(exemple_texte: str, exemple_reponse: ExtractionBrute) -> str:
    """Consigne système : règles, puis un exemple complet de reçu et de réponse attendue."""
    return (
        f"{REGLES}\n\nExemple.\nTexte du reçu :\n{exemple_texte}\n\nRéponse attendue :\n"
        f"{exemple_reponse.model_dump_json()}"
    )


def consigne_depuis(recus_train: list[dict[str, Any]]) -> str:
    """Consigne standard, construite sur le reçu d'exemple et sa vraie réponse (CORD train)."""
    exemple = next(r for r in recus_train if r["id"] == ID_EXEMPLE)
    return consigne(exemple["texte"], depuis_cord(exemple["gt_parse"])[0])


def messages(systeme: str, texte: str) -> list[dict[str, str]]:
    """Messages envoyés au modèle, professeur comme élève : consigne, puis texte du reçu."""
    return [{"role": "system", "content": systeme}, {"role": "user", "content": texte}]


def empreinte(texte: str) -> str:
    """Empreinte courte de la consigne, pour savoir avec quelle version un reçu a été étiqueté."""
    return hashlib.sha256(texte.encode("utf-8")).hexdigest()[:12]


def format_reponse() -> dict[str, Any]:
    """Format de réponse demandé à Groq : JSON simple.

    Le mode strict (`json_schema`) ajoute le schéma à chaque requête (~1 000 tokens) ; la forme
    est décrite dans la consigne et vérifiée au retour par Pydantic.
    """
    return {"type": "json_object"}


def schema_strict() -> dict[str, Any]:
    """Format strict, gardé pour comparaison : notre JSON Schema imposé par Groq."""
    return {
        "type": "json_schema",
        "json_schema": {"name": "extraction_recu", "schema": schema_json(), "strict": True},
    }


def valider(contenu: str) -> tuple[dict[str, Any] | None, str | None]:
    """Valide la réponse du professeur avec le schéma ; renvoie (extraction, erreur)."""
    try:
        return ExtractionBrute.model_validate_json(contenu).model_dump(), None
    except ValidationError as e:
        return None, str(e)


def generation_refusee(e: groq.BadRequestError) -> str | None:
    """Texte généré refusé par Groq parce que ce n'est pas du JSON ; None pour une autre erreur."""
    corps = e.body.get("error", e.body) if isinstance(e.body, dict) else {}
    if corps.get("code") != "json_validate_failed":
        return None
    return str(corps.get("failed_generation", ""))


def etiqueter(client: Any, systeme: str, recu: dict[str, Any]) -> dict[str, Any]:
    """Envoie un reçu au professeur et renvoie l'enregistrement à mettre en cache."""
    debut = time.perf_counter()
    try:
        reponse = client.chat.completions.create(
            model=MODELE,
            messages=messages(systeme, recu["texte"]),
            response_format=format_reponse(),
            reasoning_effort="low",
            temperature=0,
        )
        contenu = reponse.choices[0].message.content or ""
        usage = reponse.usage.model_dump() if reponse.usage else None
        extraction, erreur = valider(contenu)
    except groq.BadRequestError as e:
        # JSON mal formé : Groq le refuse
        refusee = generation_refusee(e)
        if refusee is None:
            raise
        contenu, usage, extraction = refusee, None, None
        erreur = "json_validate_failed : JSON mal formé, refusé par Groq"
    return {
        "id": recu["id"],
        "modele": MODELE,
        "empreinte_consigne": empreinte(systeme),
        "date": datetime.now(UTC).isoformat(timespec="seconds"),
        "duree_s": round(time.perf_counter() - debut, 2),
        "usage": usage,
        "reponse": contenu,
        "valide": extraction is not None,
        "erreur": erreur,
        "extraction": extraction,
    }


def chemin_cache(dossier: Path, id_recu: str) -> Path:
    """Fichier de cache d'un reçu."""
    return dossier / f"{id_recu}.json"


def sous_ensemble(
    recus: list[dict[str, Any]], nombre: int, graine: int = 0
) -> list[dict[str, Any]]:
    """Tirage aléatoire reproductible de reçus (hors exemple), rendu dans l'ordre d'origine."""
    candidats = [r for r in recus if r["id"] != ID_EXEMPLE]
    if nombre >= len(candidats):
        return candidats
    tires = {r["id"] for r in random.Random(graine).sample(candidats, nombre)}
    return [r for r in candidats if r["id"] in tires]


def a_faire(
    recus: list[dict[str, Any]], dossier: Path, empreinte_actuelle: str
) -> list[dict[str, Any]]:
    """Reçus à étiqueter : absents du cache, ou étiquetés avec une autre version de la consigne."""
    restants = []
    for r in recus:
        if r["id"] == ID_EXEMPLE:
            continue
        chemin = chemin_cache(dossier, r["id"])
        if chemin.exists():
            ancien = json.loads(chemin.read_text(encoding="utf-8"))
            if ancien.get("empreinte_consigne") == empreinte_actuelle:
                continue
        restants.append(r)
    return restants


def enregistrer(dossier: Path, enregistrement: dict[str, Any]) -> None:
    """Écrit l'enregistrement d'un reçu dans le cache."""
    dossier.mkdir(parents=True, exist_ok=True)
    chemin_cache(dossier, enregistrement["id"]).write_text(
        json.dumps(enregistrement, ensure_ascii=False, indent=1), encoding="utf-8"
    )


def pause_apres(tokens: int, duree_s: float) -> float:
    """Pause à respecter après un appel pour rester sous la limite de tokens par minute."""
    return max(0.0, 60 * tokens / LIMITE_TOKENS_MINUTE - duree_s)
