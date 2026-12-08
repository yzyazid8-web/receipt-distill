"""Métriques de Donut (TED-acc et F1), reproduites d'après le `JSONParseEvaluator` de Donut.

Calculées sur l'extraction brute (chaînes recopiées) ; non comparables aux résultats de Donut,
qui partent de l'image et non d'un texte déjà lu.
"""

from typing import Any

import zss

FEUILLE = "<leaf>"


# mise en forme


def normaliser_json(donnee: Any) -> Any:
    """Forme canonique de Donut : valeurs vides retirées, clés triées, feuilles en listes de chaînes."""
    if not donnee:
        return {}
    if isinstance(donnee, dict):
        sortie: dict[str, Any] = {}
        for cle in sorted(donnee, key=lambda k: (len(k), k)):
            valeur = normaliser_json(donnee[cle])
            if valeur:
                sortie[cle] = valeur if isinstance(valeur, list) else [valeur]
        return sortie
    if isinstance(donnee, list):
        if all(isinstance(x, dict) for x in donnee):
            return [n for x in donnee if (n := normaliser_json(x))]
        return [
            str(x).strip() for x in donnee if isinstance(x, str | int | float) and str(x).strip()
        ]
    return [str(donnee).strip()]


def aplatir(donnee: Any, cle: str = "") -> list[tuple[str, str]]:
    """Liste des (chemin, valeur) d'un JSON normalisé ; les listes sont traversées."""
    if isinstance(donnee, dict):
        return [p for k, v in donnee.items() for p in aplatir(v, f"{cle}.{k}" if cle else k)]
    if isinstance(donnee, list):
        return [p for v in donnee for p in aplatir(v, cle)]
    return [(cle, donnee)]


# F1


def comptes_f1(predit: Any, vrai: Any) -> tuple[int, int]:
    """(vrais positifs, faux positifs + faux négatifs) : paires (chemin, valeur) identiques."""
    attendues = aplatir(normaliser_json(vrai))
    vp = fp_fn = 0
    for paire in aplatir(normaliser_json(predit)):
        if paire in attendues:
            vp += 1
            attendues.remove(paire)
        else:
            fp_fn += 1
    return vp, fp_fn + len(attendues)


# TED-acc


def levenshtein(a: str, b: str) -> int:
    """Distance d'édition entre deux chaînes (insertion, suppression, substitution)."""
    precedente = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        courante = [i]
        for j, cb in enumerate(b, 1):
            courante.append(
                min(precedente[j] + 1, courante[j - 1] + 1, precedente[j - 1] + (ca != cb))
            )
        precedente = courante
    return precedente[-1]


def arbre(donnee: Any, nom: str = "<root>") -> zss.Node:
    """Arbre d'un JSON normalisé : clés et '<subtree>' en nœuds, valeurs en feuilles '<leaf>…'."""
    noeud = zss.Node(nom)
    if isinstance(donnee, dict):
        for cle, valeur in donnee.items():
            noeud.addkid(arbre(valeur, cle))
    elif isinstance(donnee, list):
        for x in donnee:
            noeud.addkid(
                arbre(x, "<subtree>") if isinstance(x, dict) else zss.Node(f"{FEUILLE}{x}")
            )
    return noeud


def cout_insertion(noeud: zss.Node) -> int:
    """Insérer ou supprimer : une feuille coûte sa longueur, un nœud coûte 1."""
    etiquette: str = noeud.label
    return len(etiquette.removeprefix(FEUILLE)) if etiquette.startswith(FEUILLE) else 1


def cout_remplacement(a: zss.Node, b: zss.Node) -> int:
    """Remplacer : distance d'édition entre feuilles, 1 + longueur entre feuille et nœud."""
    ea, eb = a.label, b.label
    fa, fb = ea.startswith(FEUILLE), eb.startswith(FEUILLE)
    if fa and fb:
        return levenshtein(ea.removeprefix(FEUILLE), eb.removeprefix(FEUILLE))
    if fa != fb:
        return 1 + len((ea if fa else eb).removeprefix(FEUILLE))
    return int(ea != eb)


def distance(a: zss.Node, b: zss.Node) -> float:
    """Distance d'édition d'arbres de Zhang-Shasha avec les coûts de Donut."""
    resultat: float = zss.distance(
        a,
        b,
        get_children=zss.Node.get_children,
        insert_cost=cout_insertion,
        remove_cost=cout_insertion,
        update_cost=cout_remplacement,
    )
    return resultat


def ted_acc(predit: Any, vrai: Any) -> float:
    """1 - distance(prédit, vrai) / distance(vide, vrai), bornée à 0 ; 1 si les deux sont vides."""
    cible = arbre(normaliser_json(vrai))
    reference = distance(arbre({}), cible)
    if reference == 0:
        return 1.0 if not normaliser_json(predit) else 0.0
    return max(0.0, 1 - distance(arbre(normaliser_json(predit)), cible) / reference)
