"""Fabriques partagées par les tests : petit vocabulaire où tout peut sortir."""

from collections import Counter

from receipt_distill.donnees.normalisation import CHAMPS_CORD
from receipt_distill.donnees.vocabulaire import STYLES, Vocabulaire

DISPOSITIONS = ("Q N P", "N / Q U P", "N P", "N Q P", "N Q U P", "Q N U P")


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
