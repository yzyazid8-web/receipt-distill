"""Comparaison avec le `JSONParseEvaluator` original de Donut (groupe `reference`, hors CI).

Lancement : uv run poe reference-donut
"""

import importlib.util
import random
from pathlib import Path
from types import ModuleType

import pytest
from fabriques import vocab

from receipt_distill.donnees.bruit import Reglages, bruiter
from receipt_distill.donnees.normalisation import depuis_cord
from receipt_distill.donnees.synthetique import generer_lot
from receipt_distill.evaluation.donut import comptes_f1, ted_acc
from receipt_distill.evaluation.metriques import f1

pytestmark = pytest.mark.reference
pytest.importorskip("torch", reason="groupe `reference` non installé")


def util_original() -> ModuleType:
    """Charge donut/util.py seul : donut/__init__.py importe le modèle, cassé avec transformers 5."""
    spec = importlib.util.find_spec("donut")
    if spec is None or not spec.submodule_search_locations:
        pytest.skip("donut-python non installé")
    chemin = Path(next(iter(spec.submodule_search_locations))) / "util.py"
    spec_util = importlib.util.spec_from_file_location("donut_util_original", chemin)
    assert spec_util is not None and spec_util.loader is not None
    module = importlib.util.module_from_spec(spec_util)
    spec_util.loader.exec_module(module)
    return module


def abimer(reponse: dict, rng: random.Random) -> dict:
    """Prédiction imparfaite : article oublié, total faux, clé vidée, selon le hasard."""
    predit = {**reponse, "articles": list(reponse["articles"])}
    if predit["articles"] and rng.random() < 0.3:
        predit["articles"].pop(rng.randrange(len(predit["articles"])))
    if predit["total"] and rng.random() < 0.3:
        predit["total"] = predit["total"][:-1] + "7"
    if rng.random() < 0.3:
        predit[rng.choice(["sous_total", "taxe", "especes", "rendu"])] = None
    return predit


@pytest.fixture(scope="module")
def paires() -> list[tuple[dict, dict]]:
    """300 paires (prédiction, vérité) : reçus synthétiques, bruités puis abîmés."""
    rng = random.Random(0)
    sortie = []
    for recu in generer_lot(vocab(), 300):
        vrai = depuis_cord(recu["gt_parse"])[0].model_dump()
        copie = bruiter(recu, rng, Reglages(mots=0.3))  # noms abîmés : feuilles différentes
        predit = abimer(depuis_cord(copie["gt_parse"])[0].model_dump(), rng)
        sortie.append((predit, vrai))
    return sortie


def test_ted_acc_identique_a_donut(paires: list[tuple[dict, dict]]) -> None:
    """Notre TED-acc égale celui de Donut sur chaque reçu."""
    original = util_original().JSONParseEvaluator()
    ecarts = [abs(ted_acc(p, v) - original.cal_acc(p, v)) for p, v in paires]
    assert max(ecarts) < 1e-9
    assert len({round(ted_acc(p, v), 6) for p, v in paires}) > 50  # cas variés, pas tous à 1


def test_f1_identique_a_donut(paires: list[tuple[dict, dict]]) -> None:
    """Notre F1 de Donut égale celui de Donut sur le jeu entier."""
    original = util_original().JSONParseEvaluator()
    vp = fp_fn = 0
    for p, v in paires:
        a, b = comptes_f1(p, v)
        vp, fp_fn = vp + a, fp_fn + b
    attendu = original.cal_f1([p for p, _ in paires], [v for _, v in paires])
    assert f1(vp, fp_fn, 0) == pytest.approx(attendu, abs=1e-12)
    assert attendu < 1  # les prédictions sont bien imparfaites
