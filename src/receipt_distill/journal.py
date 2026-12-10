"""Journal d'un run d'entraînement : un événement validé par ligne JSON, écrit au fil du run."""

from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter


class Evenement(BaseModel):
    """Base des événements : champs obligatoires, aucun champ inconnu, inf et NaN conservés."""

    # une loss qui diverge ou un gradient infini (step sauté en fp16) doivent rester lisibles
    model_config = ConfigDict(extra="forbid", ser_json_inf_nan="constants")


class Debut(Evenement):
    """Ouverture du run : de quoi le refaire à l'identique."""

    type: Literal["debut"] = "debut"
    run: str
    config: dict[str, Any]  # réglages LoRA et d'optimisation
    modele: str
    revision: str  # commit du modèle sur le Hub, pas seulement son nom
    donnees: dict[str, str]  # SHA-256 des fichiers d'entraînement et de validation
    code: str  # commit du dépôt installé
    exemples: int
    exclues: list[str]  # exemples de plus de LONGUEUR_MAX tokens
    gpu: str | None = None


class Pas(Evenement):
    """Un step d'optimisation (tous les N steps)."""

    type: Literal["pas"] = "pas"
    pas: int
    epoque: float  # fractionnaire : 1.5 = milieu de la deuxième epoch
    perte: float  # loss moyenne par token de réponse sur le batch effectif
    lr: float
    norme_grad: float  # norme avant gradient clipping
    echelle: float  # scale du GradScaler
    saute: bool  # step sauté par le GradScaler (gradient infini ou NaN)
    tokens_s: float
    memoire_max: float  # Go alloués au plus sur le GPU


class Eval(Evenement):
    """Loss sur la validation, sans génération."""

    type: Literal["eval"] = "eval"
    pas: int
    epoque: float
    perte_val: float


class Epoque(Evenement):
    """Fin d'une epoch : métriques de la tâche sur la validation, par génération."""

    type: Literal["epoque"] = "epoque"
    epoque: int
    pas: int
    metriques: dict[str, float]  # json_valide, f1_donut, total_correct...
    meilleur: bool  # meilleure F1 Donut jusqu'ici, donc checkpoint gardé
    duree_s: float


class Fin(Evenement):
    """Clôture du run."""

    type: Literal["fin"] = "fin"
    duree_s: float
    meilleure_epoque: int | None
    meilleure_f1: float | None


Evenements = Debut | Pas | Eval | Epoque | Fin
LECTEUR: TypeAdapter[Evenements] = TypeAdapter(Annotated[Evenements, Field(discriminator="type")])


# écriture et lecture


class Journal:
    """Écrit les événements à la suite du fichier, en vidant le tampon à chaque ligne.

    Si Kaggle coupe le run, tout ce qui a été écrit est déjà sur le disque.
    """

    def __init__(self, chemin: Path) -> None:
        self.chemin = chemin
        chemin.parent.mkdir(parents=True, exist_ok=True)

    def ecrire(self, evenement: Evenement) -> None:
        """Ajoute un événement au journal."""
        with self.chemin.open("a", encoding="utf-8") as f:
            f.write(evenement.model_dump_json() + "\n")
            f.flush()


def lire(chemin: Path) -> list[Evenements]:
    """Événements du journal, validés ; une ligne mal formée lève une erreur avec son numéro."""
    evenements = []
    for numero, ligne in enumerate(chemin.read_text(encoding="utf-8").splitlines(), 1):
        if not ligne.strip():
            continue
        try:
            evenements.append(LECTEUR.validate_json(ligne))
        except ValueError as e:
            raise ValueError(f"{chemin.name}, ligne {numero} : {e}") from e
    return evenements


def par_type(evenements: list[Evenements]) -> dict[str, list[dict[str, Any]]]:
    """Événements regroupés par type, en dictionnaires : prêts pour un DataFrame par type."""
    groupes: dict[str, list[dict[str, Any]]] = {}
    for e in evenements:
        groupes.setdefault(e.type, []).append(e.model_dump(exclude={"type"}))
    return groupes
