"""Générateur de reçus synthétiques au format CORD, vérité connue par construction."""

import random
from collections import Counter
from typing import Any, TypeVar

from receipt_distill.donnees.vocabulaire import Vocabulaire

T = TypeVar("T", str, int)

# segment imprimé : (catégorie CORD, texte), une ligne du reçu est une liste de segments
Segment = tuple[str, str]

TAUX_TAXE = 0.10  # PB1, taxe des restaurants en Indonésie


# tirages


def tirer(rng: random.Random, compteur: Counter[T]) -> T:
    """Tire une clé selon les fréquences observées (clés triées : tirage reproductible)."""
    cles = sorted(compteur)
    return rng.choices(cles, weights=[compteur[c] for c in cles])[0]


def oui(rng: random.Random, taux: float) -> bool:
    """Vrai avec la probabilité donnée."""
    return rng.random() < taux


# écriture des valeurs


def ecrire_montant(valeur: int, style: str, rp: bool = False, negatif: bool = False) -> str:
    """Écrit un montant dans le style du reçu (ex. 20000, '9.999' -> '20.000')."""
    milliers = f"{abs(valeur):,}"
    texte = {
        "9,999": milliers,
        "9.999": milliers.replace(",", "."),
        "9,999.99": f"{milliers}.00",
        "9.999,99": f"{milliers.replace(',', '.')},00",
        "9999": str(abs(valeur)),
    }[style]
    signe = "-" if negatif or valeur < 0 else ""
    return f"{'Rp ' if rp else ''}{signe}{texte}"


def ecrire_quantite(q: int, forme: str) -> str:
    """Écrit une quantité selon une forme du vocabulaire ('x9', 2 -> 'x2')."""
    return forme.replace("9", str(q), 1)


# reçu


def generer(vocab: Vocabulaire, rng: random.Random, rang: int) -> dict[str, Any]:
    """Génère un reçu : texte imprimé et vérité CORD écrits ensemble, avec les mêmes chaînes."""
    # conventions du reçu, tirées une fois
    style, rp = tirer(rng, vocab.styles_montant), oui(rng, vocab.taux_rp)
    dispo = tirer(rng, vocab.dispositions)
    forme_q = tirer(rng, vocab.formes_quantite)
    arobase = oui(rng, vocab.taux_arobase)

    def m(valeur: int, negatif: bool = False) -> str:
        return ecrire_montant(valeur, style, rp, negatif)

    def libelle(champ: str) -> str:
        return tirer(rng, vocab.libelles[champ])

    lignes: list[list[Segment]] = []
    menu: list[dict[str, Any]] = []
    sous_total = 0

    # articles
    for _ in range(tirer(rng, vocab.nombre_articles)):
        nom, pu = rng.choice(vocab.articles)
        q = tirer(rng, vocab.quantites)
        prix = q * pu
        cnt, unit = ecrire_quantite(q, forme_q), ("@" if arobase else "") + m(pu)
        article: dict[str, Any] = {"nm": nom, "price": m(prix)}
        n, p = ("menu.nm", nom), ("menu.price", m(prix))
        qs, us = ("menu.cnt", cnt), ("menu.unitprice", unit)
        lignes += {
            "Q N P": [[qs, n, p]],
            "N / Q U P": [[n], [qs, us, p]],
            "N P": [[n, p]],
            "N Q P": [[n, qs, p]],
            "N Q U P": [[n, qs, us, p]],
            "Q N U P": [[qs, n, us, p]],
        }[dispo]
        if "Q" in dispo:
            article["cnt"] = cnt
        if "U" in dispo:
            article["unitprice"] = unit
        menu.append(article)
        sous_total += prix

    # sous-articles, rattachés à un article tiré au hasard
    if menu and oui(rng, vocab.taux_sous_articles):
        cible = rng.randrange(len(menu))
        sous, sous_lignes = [], []
        for _ in range(rng.randint(1, 3)):
            nom, prix_sous = rng.choice(vocab.sous_articles)
            if prix_sous is None:
                sous.append({"nm": nom})
                sous_lignes.append([("menu.sub.nm", nom)])
            else:
                sous.append({"nm": nom, "price": m(prix_sous)})
                sous_lignes.append([("menu.sub.nm", nom), ("menu.sub.price", m(prix_sous))])
                sous_total += prix_sous
        menu[cible]["sub"] = sous
        # les sous-lignes suivent la (ou les) ligne(s) de leur article
        par_article = 2 if dispo == "N / Q U P" else 1
        position = (cible + 1) * par_article
        lignes[position:position] = sous_lignes

    # montants du sous-total
    taux = vocab.taux_champs
    remise = service = taxe = 0
    if oui(rng, taux["remise"]):
        # 5, 10 ou 20 % du sous-total, arrondi à la centaine
        remise = round(sous_total * rng.choice((5, 10, 20)) / 10_000) * 100
    if oui(rng, taux["service"]):
        service = round((sous_total - remise) * rng.choice((5, 10)) / 100)
    if oui(rng, taux["taxe"]):
        # PB1 : 10 % après remise et service, non arrondie
        taxe = round((sous_total - remise + service) * TAUX_TAXE)
    base = sous_total - remise + service + taxe
    # autres frais : arrondi qui ramène le total à une centaine
    arrondi = -(base % 100) if oui(rng, taux["autres_frais"]) else None
    total = base + (arrondi or 0)

    gt_sous: dict[str, str] = {}
    gt_total: dict[str, str] = {}

    def imprimer(section: dict[str, str], cle: str, categorie: str, champ: str, texte: str) -> None:
        section[cle] = texte
        lignes.append([(categorie, f"{libelle(champ)} {texte}")])

    if oui(rng, taux["sous_total"]):
        imprimer(gt_sous, "subtotal_price", "sub_total.subtotal_price", "sous_total", m(sous_total))
    if remise:
        negatif = oui(rng, vocab.taux_remise_negative)
        imprimer(
            gt_sous, "discount_price", "sub_total.discount_price", "remise", m(remise, negatif)
        )
    if service:
        imprimer(gt_sous, "service_price", "sub_total.service_price", "service", m(service))
    if taxe:
        imprimer(gt_sous, "tax_price", "sub_total.tax_price", "taxe", m(taxe))
    if arrondi is not None:
        imprimer(gt_sous, "etc", "sub_total.etc", "autres_frais", m(arrondi))

    # total, ligne parasite (nombre d'articles), paiement
    if oui(rng, taux["total"]):
        imprimer(gt_total, "total_price", "total.total_price", "total", m(total))
    if oui(rng, vocab.taux_parasites):
        compte = str(len(menu))
        gt_total["menuqty_cnt"] = compte
        texte = tirer(rng, vocab.gabarits_parasites).replace("{n}", compte)
        lignes.append([("total.menuqty_cnt", texte)])

    moyen = tirer(rng, vocab.paiements)
    if moyen == "especes":
        billets = sorted({total, *(-(-total // b) * b for b in (10_000, 50_000, 100_000))})
        especes = rng.choice(billets)
        imprimer(gt_total, "cashprice", "total.cashprice", "especes", m(especes))
        if oui(rng, taux["rendu"] / taux["especes"]):
            imprimer(gt_total, "changeprice", "total.changeprice", "rendu", m(especes - total))
    elif moyen == "carte":
        imprimer(gt_total, "creditcardprice", "total.creditcardprice", "carte", m(total))
    elif moyen == "paiement_electronique":
        imprimer(gt_total, "emoneyprice", "total.emoneyprice", "paiement_electronique", m(total))

    gt_parse: dict[str, Any] = {"menu": menu}
    if gt_sous:
        gt_parse["sub_total"] = gt_sous
    if gt_total:
        gt_parse["total"] = gt_total
    return {
        "id": f"synth-{rang:05d}",
        "partie": "synthetique",
        "texte": "\n".join(" ".join(texte for _, texte in ligne) for ligne in lignes),
        "gt_parse": gt_parse,
        "lignes": [{"categorie": c, "texte": t} for ligne in lignes for c, t in ligne],
    }


def generer_lot(vocab: Vocabulaire, nombre: int, graine: int = 0) -> list[dict[str, Any]]:
    """Génère `nombre` reçus avec un seul générateur aléatoire : même graine, mêmes reçus."""
    rng = random.Random(graine)
    return [generer(vocab, rng, rang) for rang in range(nombre)]
