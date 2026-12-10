"""LoRA codé à la main : la couche gelée W devient W x + (alpha / r) · B A x, seuls A et B apprennent."""

import math
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

# couches linéaires de Qwen2 : attention (q, k, v, o) et MLP (gate, up, down)
CIBLES = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")

# couche


class LoRALinear(nn.Module):
    """Couche linéaire gelée, augmentée d'une mise à jour de rang faible B A."""

    def __init__(self, base: nn.Linear, r: int = 16, alpha: float = 32, dropout: float = 0.05):
        super().__init__()
        self.base = base
        for p in base.parameters():
            p.requires_grad_(False)
        self.r, self.alpha, self.scale = r, alpha, alpha / r
        # A et B en fp32, même si la base est en fp16 : le GradScaler exige des gradients fp32,
        # et les petites mises à jour ne se perdent pas dans l'arrondi
        device = base.weight.device
        self.A = nn.Parameter(torch.empty(r, base.in_features, device=device, dtype=torch.float32))
        self.B = nn.Parameter(torch.zeros(base.out_features, r, device=device, dtype=torch.float32))
        # A aléatoire (comme une couche linéaire), B nul : B A = 0, le modèle part de la base
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Sortie de la base, plus la mise à jour calculée dans le type de l'entrée."""
        delta = F.linear(F.linear(self.dropout(x), self.A.to(x.dtype)), self.B.to(x.dtype))
        return self.base(x) + self.scale * delta

    def poids_fusionnes(self) -> torch.Tensor:
        """W + scale · B A, calculé en fp32 puis rendu dans le type de la base."""
        w = self.base.weight
        return (w.float() + self.scale * (self.B @ self.A)).to(w.dtype)


# modèle


def remplacer(modele: nn.Module, nom: str, module: nn.Module) -> None:
    """Remplace le sous-module désigné par son nom complet (« model.layers.0.self_attn.q_proj »)."""
    parent, _, enfant = nom.rpartition(".")
    setattr(modele.get_submodule(parent) if parent else modele, enfant, module)


def injecter(
    modele: nn.Module,
    r: int = 16,
    alpha: float = 32,
    dropout: float = 0.05,
    cibles: tuple[str, ...] = CIBLES,
) -> list[str]:
    """Gèle tout le modèle, puis enveloppe chaque couche linéaire ciblée dans un LoRALinear."""
    for p in modele.parameters():
        p.requires_grad_(False)
    noms = [
        nom
        for nom, module in modele.named_modules()
        if isinstance(module, nn.Linear) and nom.rpartition(".")[2] in cibles
    ]
    for nom in noms:
        remplacer(modele, nom, LoRALinear(modele.get_submodule(nom), r, alpha, dropout))  # type: ignore[arg-type]
    return noms


def couches_lora(modele: nn.Module) -> dict[str, LoRALinear]:
    """Couches LoRA du modèle, par nom."""
    return {nom: m for nom, m in modele.named_modules() if isinstance(m, LoRALinear)}


def compter(modele: nn.Module) -> tuple[int, int]:
    """Paramètres entraînables et paramètres au total."""
    total = sum(p.numel() for p in modele.parameters())
    return sum(p.numel() for p in modele.parameters() if p.requires_grad), total


def fusionner(modele: nn.Module) -> nn.Module:
    """Remplace chaque couche LoRA par une couche linéaire simple aux poids W + scale · B A.

    Le modèle fusionné calcule la même chose sans surcoût : c'est lui qui sera converti en GGUF.
    """
    for nom, couche in couches_lora(modele).items():
        base = couche.base
        with torch.no_grad():
            base.weight.copy_(couche.poids_fusionnes())
        remplacer(modele, nom, base)
    return modele


# sauvegarde de l'adapter seul


def etat(modele: nn.Module) -> dict[str, torch.Tensor]:
    """Matrices A et B de toutes les couches LoRA, copiées sur CPU."""
    return {
        f"{nom}.{lettre}": getattr(c, lettre).detach().cpu().clone()
        for nom, c in couches_lora(modele).items()
        for lettre in ("A", "B")
    }


def sauvegarder(modele: nn.Module, chemin: Path, meta: dict[str, Any] | None = None) -> None:
    """Écrit l'adapter : réglages LoRA, matrices A et B, et métadonnées libres (types simples)."""
    couches = couches_lora(modele)
    exemple = next(iter(couches.values()))
    config = {
        "r": exemple.r,
        "alpha": exemple.alpha,
        "cibles": sorted({nom.rpartition(".")[2] for nom in couches}),
    }
    torch.save({"config": config, "meta": meta or {}, "poids": etat(modele)}, chemin)


def charger(modele: nn.Module, chemin: Path) -> dict[str, Any]:
    """Injecte les couches LoRA décrites dans le fichier, puis y charge A et B ; renvoie les métadonnées."""
    contenu = torch.load(chemin, map_location="cpu", weights_only=True)
    config = contenu["config"]
    injecter(modele, config["r"], config["alpha"], cibles=tuple(config["cibles"]))
    couches = couches_lora(modele)
    attendus = {f"{nom}.{lettre}" for nom in couches for lettre in ("A", "B")}
    if set(contenu["poids"]) != attendus:
        raise ValueError("l'adapter ne correspond pas aux couches du modèle")
    with torch.no_grad():
        for cle, valeur in contenu["poids"].items():
            nom, _, lettre = cle.rpartition(".")
            getattr(couches[nom], lettre).copy_(valeur)
    return contenu["meta"]
