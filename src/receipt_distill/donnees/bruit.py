"""Bruit de type OCR sur les reçus : caractères des mots, la vérité suit le texte."""

import random
from dataclasses import asdict, dataclass
from typing import Any

from receipt_distill.donnees.exploration import feuilles
from receipt_distill.donnees.filtrage import valeurs_absentes
from receipt_distill.schema import ExtractionBrute

# lettre lue comme un chiffre
LETTRE_CHIFFRE = {"O": "0", "o": "0", "I": "1", "l": "1", "S": "5", "B": "8", "Z": "2", "G": "6"}

# groupes de lettres confondus
GROUPES = {"rn": "m", "m": "rn", "cl": "d", "vv": "w"}


# bruit sur les caractères


def admissible(mot: str) -> bool:
    """Mot qu'on peut abîmer : au moins deux caractères, une lettre, aucun chiffre."""
    return len(mot) >= 2 and any(c.isalpha() for c in mot) and not any(c.isdigit() for c in mot)


def abimer_mot(mot: str, rng: random.Random) -> str:
    """Applique une erreur d'OCR au mot : confusion, caractère perdu ou doublé, espace en trop."""
    operations = ["perte", "doublement"]
    if any(c in LETTRE_CHIFFRE for c in mot) or any(g in mot for g in GROUPES):
        operations.append("confusion")
    if len(mot) >= 4:
        operations.append("espace")
    operation = rng.choice(sorted(operations))
    i = rng.randrange(len(mot))
    if operation == "perte":
        return mot[:i] + mot[i + 1 :]
    if operation == "doublement":
        return mot[:i] + mot[i] + mot[i:]
    if operation == "espace":
        coupe = rng.randrange(1, len(mot))
        return f"{mot[:coupe]} {mot[coupe:]}"
    # confusion : une position où une lettre ou un groupe de lettres est confondable
    positions = [(p, c, LETTRE_CHIFFRE[c]) for p, c in enumerate(mot) if c in LETTRE_CHIFFRE]
    for groupe, remplacement in GROUPES.items():
        debut = mot.find(groupe)
        while debut >= 0:
            positions.append((debut, groupe, remplacement))
            debut = mot.find(groupe, debut + 1)
    p, avant, apres = rng.choice(sorted(positions))
    return mot[:p] + apres + mot[p + len(avant) :]


def mots_proteges(gt: dict[str, Any]) -> set[str]:
    """Mots des valeurs autres que les noms (montants, quantités) : jamais abîmés."""
    return {
        mot
        for chemin, valeur in feuilles(gt)
        if not chemin.endswith("nm")
        for mot in valeur.split(" ")
    }


def tirer_remplacements(
    texte: str, gt: dict[str, Any], rng: random.Random, taux: float
) -> dict[str, str]:
    """Choisit les mots à abîmer (taux parmi les mots admissibles) et leur version abîmée."""
    proteges = mots_proteges(gt)
    candidats = sorted({m for m in texte.split() if admissible(m) and m not in proteges})
    return {m: abimer_mot(m, rng) for m in candidats if rng.random() < taux}


def remplacer_mots(texte: str, remplacements: dict[str, str]) -> str:
    """Remplace les mots entiers du texte, ligne par ligne ; les espaces sont conservées."""
    return "\n".join(
        " ".join(remplacements.get(mot, mot) for mot in ligne.split(" "))
        for ligne in texte.split("\n")
    )


def remplacer_noms(gt: Any, remplacements: dict[str, str]) -> Any:
    """Copie de la vérité où les noms (clé 'nm') subissent les mêmes remplacements que le texte."""
    if isinstance(gt, dict):
        return {
            cle: _remplacer_valeur(val, remplacements)
            if cle == "nm"
            else remplacer_noms(val, remplacements)
            for cle, val in gt.items()
        }
    if isinstance(gt, list):
        return [remplacer_noms(val, remplacements) for val in gt]
    return gt


def _remplacer_valeur(valeur: Any, remplacements: dict[str, str]) -> Any:
    """Remplace les mots d'un nom, qu'il soit une chaîne ou une liste de chaînes (CORD)."""
    if isinstance(valeur, list):
        return [_remplacer_valeur(v, remplacements) for v in valeur]
    return remplacer_mots(str(valeur), remplacements) if valeur is not None else None


# bruit sur la structure


def noms_du_menu(gt: dict[str, Any]) -> list[str]:
    """Noms des articles et sous-articles de la vérité, dans l'ordre."""
    return [v for chemin, v in feuilles(gt) if chemin.startswith("menu") and chemin.endswith("nm")]


def coupures_possibles(ligne: str, valeurs: list[str]) -> list[int]:
    """Positions des espaces où couper la ligne sans couper une valeur ('2 x', 'NASI PUTIH')."""
    interdites: set[int] = set()
    for valeur in valeurs:
        debut = ligne.find(valeur)
        while debut >= 0:
            interdites.update(range(debut + 1, debut + len(valeur)))
            debut = ligne.find(valeur, debut + 1)
    return [p for p, c in enumerate(ligne) if c == " " and p not in interdites]


def couper(
    lignes: list[str], valeurs: list[str], rng: random.Random, taux: float
) -> tuple[list[str], int]:
    """Coupe des lignes en deux à une espace autorisée ; renvoie les lignes et le nombre de coupes."""
    sortie, n = [], 0
    for ligne in lignes:
        positions = coupures_possibles(ligne, valeurs)
        if positions and rng.random() < taux:
            p = rng.choice(positions)
            sortie += [ligne[:p], ligne[p + 1 :]]
            n += 1
        else:
            sortie.append(ligne)
    return sortie, n


def fusionner(lignes: list[str], rng: random.Random, taux: float) -> tuple[list[str], int]:
    """Fusionne des paires de lignes voisines ; renvoie les lignes et le nombre de fusions."""
    sortie, n, i = [], 0, 0
    while i < len(lignes):
        if i + 1 < len(lignes) and rng.random() < taux:
            sortie.append(f"{lignes[i]} {lignes[i + 1]}")
            n += 1
            i += 2
        else:
            sortie.append(lignes[i])
            i += 1
    return sortie, n


def inverser(
    lignes: list[str], noms: list[str], rng: random.Random, taux: float
) -> tuple[list[str], int]:
    """Inverse des lignes voisines, jamais deux lignes du menu : l'ordre des articles est gardé."""

    def du_menu(ligne: str) -> bool:
        return any(nom in ligne for nom in noms)

    sortie, n, i = list(lignes), 0, 0
    while i + 1 < len(sortie):
        if not (du_menu(sortie[i]) and du_menu(sortie[i + 1])) and rng.random() < taux:
            sortie[i], sortie[i + 1] = sortie[i + 1], sortie[i]
            n += 1
            i += 2
        else:
            i += 1
    return sortie, n


# assemblage


@dataclass(frozen=True)
class Reglages:
    """Taux de bruit : part des mots abîmés, puis probabilité par ligne ou paire de lignes."""

    mots: float = 0.05
    coupures: float = 0.02
    fusions: float = 0.02
    inversions: float = 0.02


def bruiter(
    recu: dict[str, Any], rng: random.Random, reglages: Reglages = Reglages()
) -> dict[str, Any]:
    """Copie bruitée d'un reçu (réel ou synthétique) ; la vérité suit, le bruit est tracé."""
    # caractères : mêmes remplacements dans le texte, les lignes annotées et les noms
    remplacements = tirer_remplacements(recu["texte"], recu["gt_parse"], rng, reglages.mots)
    texte = remplacer_mots(recu["texte"], remplacements)
    gt = remplacer_noms(recu["gt_parse"], remplacements)
    annotees = [
        {**ligne, "texte": remplacer_mots(ligne["texte"], remplacements)}
        for ligne in recu["lignes"]
    ]

    # structure : coupures, fusions, inversions, sur les valeurs déjà bruitées
    lignes = texte.split("\n")
    lignes, coupures = couper(lignes, [v for _, v in feuilles(gt)], rng, reglages.coupures)
    lignes, fusions = fusionner(lignes, rng, reglages.fusions)
    lignes, inversions = inverser(lignes, noms_du_menu(gt), rng, reglages.inversions)

    return {
        **recu,
        "id": f"{recu['id']}-b",
        "texte": "\n".join(lignes),
        "gt_parse": gt,
        "lignes": annotees,
        "bruit": {
            "mots": remplacements,
            "coupures": coupures,
            "fusions": fusions,
            "inversions": inversions,
            "reglages": asdict(reglages),
        },
    }


def copies_bruitees(
    recus: list[dict[str, Any]], rng: random.Random, reglages: Reglages = Reglages()
) -> tuple[list[dict[str, Any]], int]:
    """Copies bruitées des reçus, sans celles restées identiques ; renvoie aussi leur nombre."""
    copies = [bruiter(r, rng, reglages) for r in recus]
    gardees = [c for c, r in zip(copies, recus, strict=True) if c["texte"] != r["texte"]]
    return gardees, len(copies) - len(gardees)


# étiquettes du professeur

# champ de l'article -> clé CORD (le suffixe 'nm' marque les noms, seuls à pouvoir être abîmés)
CLES_ARTICLE = {
    "nom": "nm",
    "quantite": "cnt",
    "prix_unitaire": "unitprice",
    "prix": "price",
    "remise": "discountprice",
}


def vers_cord(extraction: ExtractionBrute) -> dict[str, Any]:
    """Vérité au format CORD tirée d'une étiquette, pour réutiliser `bruiter` tel quel."""
    menu = []
    for article in extraction.articles:
        entree = {
            CLES_ARTICLE[cle]: getattr(article, cle)
            for cle in CLES_ARTICLE
            if getattr(article, cle) is not None
        }
        sous = [
            {
                CLES_ARTICLE[cle]: getattr(s, cle)
                for cle in ("nom", "quantite", "prix")
                if getattr(s, cle) is not None
            }
            for s in article.sous_articles
        ]
        menu.append({**entree, "sub": sous} if sous else entree)
    champs = {cle: valeur for cle, valeur in extraction if cle != "articles" and valeur is not None}
    return {"menu": menu, "total": champs}


def renommer(extraction: ExtractionBrute, remplacements: dict[str, str]) -> ExtractionBrute:
    """Copie de l'étiquette où les noms subissent les mêmes remplacements que le texte."""
    donnees = extraction.model_dump()
    for article in donnees["articles"]:
        for ligne in [article, *article["sous_articles"]]:
            if ligne["nom"] is not None:
                ligne["nom"] = remplacer_mots(ligne["nom"], remplacements)
    return ExtractionBrute.model_validate(donnees)


def bruiter_etiquette(
    recu: dict[str, Any],
    extraction: ExtractionBrute,
    rng: random.Random,
    reglages: Reglages = Reglages(),
) -> dict[str, Any]:
    """Copie bruitée d'un reçu étiqueté par le professeur ; l'étiquette suit le texte."""
    copie = bruiter({**recu, "gt_parse": vers_cord(extraction)}, rng, reglages)
    return {
        "id": copie["id"],
        "texte": copie["texte"],
        "extraction": renommer(extraction, copie["bruit"]["mots"]),
        "bruit": copie["bruit"],
    }


def etiquettes_bruitees(
    etiquettes: list[dict[str, Any]],
    recus: dict[str, dict[str, Any]],
    rng: random.Random,
    reglages: Reglages = Reglages(),
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Copies bruitées des reçus étiquetés, sans les identiques ni celles où une valeur se perd."""
    gardees, identiques, perdues = [], 0, 0
    for etiquette in etiquettes:
        recu = recus[etiquette["id"]]
        copie = bruiter_etiquette(recu, etiquette["extraction"], rng, reglages)
        if copie["texte"] == recu["texte"]:
            identiques += 1
        elif valeurs_absentes(copie["extraction"], copie["texte"]):
            perdues += 1
        else:
            gardees.append(copie)
    return gardees, {"gardees": len(gardees), "identiques": identiques, "perdues": perdues}
