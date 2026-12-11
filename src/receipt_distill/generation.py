"""Génération greedy par batches, pour évaluer un modèle sur des reçus (padding à gauche)."""

from typing import Any

import torch

from receipt_distill.sequences import Tokenizer, prompt


def padding_gauche(prompts: list[list[int]], pad_id: int) -> dict[str, torch.Tensor]:
    """Tenseurs d'un batch de prompts alignés à droite : la génération continue la fin de chacun."""
    longueur = max(len(p) for p in prompts)
    return {
        "input_ids": torch.tensor([[pad_id] * (longueur - len(p)) + p for p in prompts]),
        "attention_mask": torch.tensor([[0] * (longueur - len(p)) + [1] * len(p) for p in prompts]),
    }


def couper_a_la_fin(ids: list[int], fin_id: int, pad_id: int) -> list[int]:
    """Tokens générés jusqu'à la fin de tour exclue ; le padding ajouté après est retiré."""
    if fin_id in ids:
        ids = ids[: ids.index(fin_id)]
    return [t for t in ids if t != pad_id]


@torch.inference_mode()
def generer(
    modele: Any,
    prompts: list[list[int]],
    pad_id: int,
    fin_id: int,
    lot: int = 16,
    tokens_max: int = 768,
) -> list[list[int]]:
    """Décodage greedy des prompts, par batches de longueurs voisines ; sorties dans l'ordre reçu."""
    device = next(modele.parameters()).device
    # tri par longueur : des batches homogènes gaspillent moins de padding
    ordre = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    sorties: dict[int, list[int]] = {}
    for debut in range(0, len(ordre), lot):
        indices = ordre[debut : debut + lot]
        entree = {
            k: v.to(device)
            for k, v in padding_gauche([prompts[i] for i in indices], pad_id).items()
        }
        genere = modele.generate(
            **entree,
            max_new_tokens=tokens_max,
            do_sample=False,
            # sinon generate() reprend la pénalité 1.1 du generation_config de Qwen, même en greedy
            repetition_penalty=1.0,
            pad_token_id=pad_id,
            eos_token_id=fin_id,
        )
        nouveaux = genere[:, entree["input_ids"].shape[1] :].tolist()
        for i, ids in zip(indices, nouveaux, strict=True):
            sorties[i] = couper_a_la_fin(ids, fin_id, pad_id)
    return [sorties[i] for i in range(len(prompts))]


def predire(
    modele: Any,
    tokenizer: Tokenizer,
    consigne: str,
    recus: list[dict[str, Any]],
    fin_id: int,
    lot: int = 16,
    tokens_max: int = 768,
) -> list[dict[str, str]]:
    """Prédictions au format unique {id, reponse}, avec le même prompt qu'à l'entraînement."""
    prompts = [prompt(tokenizer, consigne, r["texte"]) for r in recus]
    sorties = generer(modele, prompts, tokenizer.pad_token_id, fin_id, lot, tokens_max)
    return [
        {"id": r["id"], "reponse": tokenizer.decode(ids)}
        for r, ids in zip(recus, sorties, strict=True)
    ]
