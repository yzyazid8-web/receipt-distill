"""Séquences d'entraînement : prompt et réponse en tokens, loss sur la seule réponse."""

import random
from collections.abc import Iterator
from typing import Any, Protocol

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

from receipt_distill.conversation import messages

IGNORE = -100  # label ignoré par la loss (convention de PyTorch et de transformers)
FIN = (
    "<|im_end|>"  # fin de tour dans le chat template de Qwen : le modèle doit apprendre à s'arrêter
)
LONGUEUR_MAX = 1024


class Tokenizer(Protocol):
    """Ce que les séquences utilisent d'un tokenizer de transformers."""

    pad_token_id: int

    def apply_chat_template(self, conversation: Any, **kwargs: Any) -> Any: ...

    def __call__(self, text: str, **kwargs: Any) -> Any: ...

    def decode(self, ids: list[int], **kwargs: Any) -> str: ...


class ModeleCausal(Protocol):
    """Ce que la loss utilise d'un modèle causal de transformers : le corps, puis la tête."""

    model: Any  # renvoie last_hidden_state
    lm_head: nn.Module


# séquences


def prompt(tokenizer: Tokenizer, consigne: str, texte: str) -> list[int]:
    """Tokens du prompt : system, user, puis l'ouverture du tour assistant (comme à l'inférence)."""
    chaine = tokenizer.apply_chat_template(
        messages(consigne, texte), tokenize=False, add_generation_prompt=True
    )
    # le chat template de Qwen n'ajoute pas de BOS : rien d'autre à ajouter
    return list(tokenizer(chaine, add_special_tokens=False)["input_ids"])


def sequence(tokenizer: Tokenizer, consigne: str, texte: str, cible: str) -> dict[str, list[int]]:
    """Prompt suivi de la réponse ; labels à IGNORE sur le prompt, la réponse et FIN sont appris."""
    debut = prompt(tokenizer, consigne, texte)
    reponse = list(tokenizer(cible + FIN, add_special_tokens=False)["input_ids"])
    return {"input_ids": debut + reponse, "labels": [IGNORE] * len(debut) + reponse}


def construire(
    tokenizer: Tokenizer,
    consigne: str,
    exemples: list[dict[str, str]],
    longueur_max: int = LONGUEUR_MAX,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Séquences des exemples ; les trop longues sont exclues (jamais tronquées), et listées."""
    gardees, exclues = [], []
    for e in exemples:
        s = sequence(tokenizer, consigne, e["texte"], e["cible"])
        if len(s["input_ids"]) > longueur_max:
            exclues.append(e["id"])
        else:
            gardees.append({"id": e["id"], **s})
    return gardees, exclues


# batches


def lots(
    sequences: list[dict[str, Any]], taille: int, rng: random.Random
) -> Iterator[list[dict[str, Any]]]:
    """Batches d'une epoch, dans un ordre mélangé par le générateur donné (reproductible)."""
    ordre = list(range(len(sequences)))
    rng.shuffle(ordre)
    for debut in range(0, len(ordre), taille):
        yield [sequences[i] for i in ordre[debut : debut + taille]]


def assembler(lot: list[dict[str, Any]], pad_id: int) -> dict[str, torch.Tensor]:
    """Tenseurs d'un batch, avec padding à droite jusqu'à la séquence la plus longue du batch."""
    longueur = max(len(s["input_ids"]) for s in lot)

    def completer(valeurs: list[int], remplissage: int) -> list[int]:
        return valeurs + [remplissage] * (longueur - len(valeurs))

    return {
        "input_ids": torch.tensor([completer(s["input_ids"], pad_id) for s in lot]),
        "attention_mask": torch.tensor([completer([1] * len(s["input_ids"]), 0) for s in lot]),
        "labels": torch.tensor([completer(s["labels"], IGNORE) for s in lot]),
    }


# loss


def perte_tete(tete: nn.Module, etats: torch.Tensor, cibles: torch.Tensor) -> torch.Tensor:
    """Somme des cross-entropies des états donnés (logits calculés en fp32)."""
    return F.cross_entropy(tete(etats).float(), cibles, reduction="sum")


def perte(
    modele: ModeleCausal, lot: dict[str, torch.Tensor], morceau: int | None = None
) -> tuple[torch.Tensor, int]:
    """Somme des loss des tokens de réponse, et leur nombre.

    Le token t est prédit par l'état caché t - 1. On ne passe à `lm_head` que les états qui
    prédisent un token étiqueté. On renvoie une somme : avec l'accumulation, on divise par le
    nombre total de tokens du batch effectif.

    Avec `morceau`, les logits sont calculés par morceaux de positions, chacun en checkpoint :
    une réponse de 1 000 tokens sur un vocabulaire de 152 000 donne des logits de plusieurs Go,
    on n'en garde ainsi qu'un morceau à la fois, recalculé au backward. Résultat identique.
    """
    # pas de cache clés/valeurs à l'entraînement : il ne sert qu'à la génération
    etats = modele.model(
        input_ids=lot["input_ids"], attention_mask=lot["attention_mask"], use_cache=False
    ).last_hidden_state
    cibles = lot["labels"][:, 1:]
    utiles = cibles != IGNORE
    etats_utiles, cibles_utiles = etats[:, :-1][utiles], cibles[utiles]
    n = int(utiles.sum())
    if morceau is None or n <= morceau:
        return perte_tete(modele.lm_head, etats_utiles, cibles_utiles), n
    morceaux = [
        checkpoint(
            perte_tete,
            modele.lm_head,
            etats_utiles[debut : debut + morceau],
            cibles_utiles[debut : debut + morceau],
            use_reentrant=False,
        )
        for debut in range(0, n, morceau)
    ]
    return torch.stack(morceaux).sum(), n
