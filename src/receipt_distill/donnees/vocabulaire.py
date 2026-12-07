"""Vocabulaire du générateur synthétique, tiré uniquement de CORD train."""

import re
from collections import Counter
from dataclasses import dataclass
from typing import Any

from receipt_distill.donnees.normalisation import CHAMPS_CORD, depuis_cord, montant, quantite
from receipt_distill.schema import ArticleBrut

# catégorie de ligne CORD -> champ du schéma (ex. 'sub_total.tax_price' -> 'taxe')
CATEGORIES = {
    f"{section}.{cle}": champ for champ, (section, cles) in CHAMPS_CORD.items() for cle in cles
}

# styles d'écriture des montants, du plus au moins précis
STYLES = {
    "9,999.99": r"\d{1,3}(?:,\d{3})*\.\d{2}",
    "9.999,99": r"\d{1,3}(?:\.\d{3})*,\d{2}",
    "9,999": r"\d{1,3}(?:,\d{3})+",
    "9.999": r"\d{1,3}(?:\.\d{3})+",
    "9999": r"\d{4,}",
}

PRIX_MINIMUM = 100  # roupies

# moyens de paiement, presque exclusifs dans CORD : un seul par reçu
MOYENS = ("especes", "carte", "paiement_electronique")

# lignes qui comptent les articles ('Total Item: 3') : absentes du schéma, à ignorer
CATEGORIES_PARASITES = ("total.menuqty_cnt", "total.menutype_cnt")


@dataclass
class Vocabulaire:
    """Ce que le générateur tire au hasard, avec les fréquences observées dans CORD train."""

    articles: list[tuple[str, int]]  # (nom, prix unitaire)
    sous_articles: list[tuple[str, int | None]]  # (nom, prix ; None si non imprimé)
    libelles: dict[str, Counter[str]]  # champ → libellés imprimés devant la valeur
    styles_montant: Counter[str]  # style du total, un par reçu
    taux_rp: float  # part des reçus dont les montants portent « Rp »
    formes_quantite: Counter[str]  # ex. '9', 'x9', '9 x'
    nombre_articles: Counter[int]  # nombre d'articles par reçu
    taux_champs: dict[str, float]  # part des reçus où chaque champ est présent
    taux_prix_unitaire: float  # part des articles dont le prix unitaire est imprimé
    taux_sous_articles: float  # part des reçus qui ont au moins un sous-article
    dispositions: Counter[str]  # disposition des lignes d'articles, une par reçu
    quantites: Counter[int]  # quantités entières imprimées
    taux_arobase: float  # part des prix unitaires imprimés précédés de '@'
    taux_remise_negative: float  # part des remises imprimées avec un '-'
    paiements: Counter[str]  # moyen de paiement du reçu, ou 'aucun'
    gabarits_parasites: Counter[str]  # ex. 'Total Item: {n}'
    taux_parasites: float  # part des reçus qui ont une ligne parasite


# lecture des formes


def libelle(ligne: str, valeur: str) -> str | None:
    """Libellé d'une ligne annotée : son texte sans la valeur ('TOTAL 20,000' -> 'TOTAL')."""
    position = ligne.rfind(valeur)
    if position < 0:
        return None
    reste = (ligne[:position] + ligne[position + len(valeur) :]).strip(" :")
    return reste or None


def style_montant(texte: str | None) -> str | None:
    """Style d'écriture d'un montant ('25.000' -> '9.999') ; None s'il est ambigu (ex. '500')."""
    if texte is None:
        return None
    s = re.sub(r"[^\d.,]", "", texte).strip(".,")
    return next((nom for nom, motif in STYLES.items() if re.fullmatch(motif, s)), None)


def forme_quantite(texte: str) -> str:
    """Forme d'une quantité, nombres remplacés par 9 ('x2' → 'x9', '1 X' -> '9 X')."""
    return re.sub(r"\d+(?:[.,]\d+)?", "9", texte.strip())


def prix_unitaire(prix_u: str | None, prix: str | None, qte: str | None) -> int | None:
    """Prix d'une unité : imprimé, sinon prix de la ligne / quantité si la division tombe juste."""
    if (pu := montant(prix_u)) and pu > 0:
        return pu
    total, q = montant(prix), quantite(qte)
    if total and total > 0 and q and q == int(q) and total % int(q) == 0:
        return total // int(q)
    return None


def present(valeur: str, ligne: str, fois: int = 1) -> bool:
    """Vrai si la valeur figure dans la ligne, en mots entiers ('1' absent de '10,000')."""
    return len(re.findall(rf"(?<!\S){re.escape(valeur)}(?!\S)", ligne)) >= fois


def disposition(lignes: list[str], a: ArticleBrut) -> str | None:
    """Disposition d'un article dans le texte (N nom, Q quantité, U prix unitaire, P prix)."""
    if not a.nom or not a.prix:
        return None
    i = next((i for i, ligne in enumerate(lignes) if a.nom in ligne), None)
    if i is None:
        return None
    ligne = lignes[i]
    debut = ligne.find(a.nom)
    avant, apres = ligne[:debut], ligne[debut + len(a.nom) :]
    q, u = a.quantite, a.prix_unitaire
    # prix unitaire imprimé : présent en plus du prix (deux fois s'ils sont égaux)
    u_imprime = bool(u) and present(u or "", apres, 2 if u == a.prix else 1)
    if not present(a.prix, apres):
        # nom seul, quantité et prix sur la ligne suivante
        suivante = lignes[i + 1] if i + 1 < len(lignes) else ""
        return "N / Q U P" if q and present(a.prix, suivante) and present(q, suivante) else None
    if q and present(q, avant):
        return "Q N U P" if u_imprime else "Q N P"
    if q and present(q, apres):
        return "N Q U P" if u_imprime else "N Q P"
    return "N P"


def gabarit(ligne: str) -> str | None:
    """Gabarit d'une ligne parasite, nombre remplacé par {n} ('ITEMS: 3' -> 'ITEMS: {n}')."""
    return re.sub(r"\d+", "{n}", ligne, count=1) if re.search(r"\d", ligne) else None


# construction


def construire(recus: list[dict[str, Any]]) -> Vocabulaire:
    """Construit le vocabulaire ; refuse tout reçu qui n'est pas de CORD train (pas de fuite)."""
    if any(r["partie"] != "train" or "bruit" in r for r in recus):
        raise ValueError("le vocabulaire ne doit venir que de CORD train, sans bruit")

    articles, sous_articles = [], []
    libelles: dict[str, Counter[str]] = {champ: Counter() for champ in CHAMPS_CORD}
    styles, formes, nombres = Counter[str](), Counter[str](), Counter[int]()
    presences = Counter[str]()
    avec_rp = avec_sous = imprimes = total_articles = 0
    dispositions, quantites, paiements = Counter[str](), Counter[int](), Counter[str]()
    gabarits = Counter[str]()
    arobases = remises = remises_negatives = avec_parasite = 0

    for r in recus:
        brut, _ = depuis_cord(r["gt_parse"])
        nombres[len(brut.articles)] += 1
        texte = r["texte"].split("\n")
        # disposition du reçu : la plus fréquente parmi ses articles
        if trouvees := Counter(d for a in brut.articles if (d := disposition(texte, a))):
            dispositions[trouvees.most_common(1)[0][0]] += 1
        for a in brut.articles:
            total_articles += 1
            imprimes += a.prix_unitaire is not None
            if a.quantite:
                formes[forme_quantite(a.quantite)] += 1
                q = quantite(a.quantite)
                if q and q == int(q) and 1 <= q <= 20:
                    quantites[int(q)] += 1
            arobases += bool(a.prix_unitaire and "@" in a.prix_unitaire)
            # moins de 100 roupies : erreur d'annotation (aucun article ne coûte si peu)
            pu = prix_unitaire(a.prix_unitaire, a.prix, a.quantite)
            if a.nom and pu and pu >= PRIX_MINIMUM:
                articles.append((a.nom, pu))
            sous_articles += [(s.nom, montant(s.prix)) for s in a.sous_articles if s.nom]
        avec_sous += any(a.sous_articles for a in brut.articles)

        for champ in CHAMPS_CORD:
            presences[champ] += getattr(brut, champ) is not None
        if style := style_montant(brut.total):
            styles[style] += 1
        avec_rp += bool(brut.total and "rp" in brut.total.lower())
        if brut.remise:
            remises += 1
            remises_negatives += "-" in brut.remise
        paiements[next((m for m in MOYENS if getattr(brut, m) is not None), "aucun")] += 1

        # lignes parasites : nombre d'articles, hors schéma
        parasites = [
            g
            for ligne in r["lignes"]
            if ligne["categorie"] in CATEGORIES_PARASITES and (g := gabarit(ligne["texte"]))
        ]
        gabarits.update(parasites)
        avec_parasite += bool(parasites)

        # libellés : texte des lignes annotées, valeur retirée
        for ligne in r["lignes"]:
            cible = CATEGORIES.get(ligne["categorie"])
            valeur = getattr(brut, cible) if cible else None
            if cible and valeur and (lib := libelle(ligne["texte"], valeur)):
                libelles[cible][lib] += 1

    n = len(recus)
    return Vocabulaire(
        articles=articles,
        sous_articles=sous_articles,
        libelles=libelles,
        styles_montant=styles,
        taux_rp=avec_rp / n,
        formes_quantite=formes,
        nombre_articles=nombres,
        taux_champs={champ: presences[champ] / n for champ in CHAMPS_CORD},
        taux_prix_unitaire=imprimes / max(total_articles, 1),
        taux_sous_articles=avec_sous / n,
        dispositions=dispositions,
        quantites=quantites,
        taux_arobase=arobases / max(imprimes, 1),
        taux_remise_negative=remises_negatives / max(remises, 1),
        paiements=paiements,
        gabarits_parasites=gabarits,
        taux_parasites=avec_parasite / n,
    )
