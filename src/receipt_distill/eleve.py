"""Élève : consigne courte et format de réponse appris pendant l'entraînement."""

from receipt_distill.schema import ExtractionBrute

# consigne identique à l'entraînement et en production ; le format est appris, pas montré
CONSIGNE = """Extrais les informations de ce reçu de caisse. Réponds uniquement par un objet JSON.
Clés, dans cet ordre : articles (liste de {nom, quantite, prix_unitaire, prix, remise, \
sous_articles}, sous_articles étant une liste de {nom, quantite, prix}), sous_total, remise, \
service, taxe, autres_frais, total, especes, carte, paiement_electronique, rendu.
Recopie chaque valeur exactement comme elle est écrite. Omets toute clé dont l'information est \
absente du reçu."""


def cible(extraction: ExtractionBrute) -> str:
    """Réponse attendue : JSON compact, sans les clés à null ni les listes de sous-articles vides."""
    return extraction.model_dump_json(exclude_defaults=True)
