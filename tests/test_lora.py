"""Tests du LoRA codé à la main, sur un petit modèle aux noms de couches de Qwen2."""

import copy

import pytest
import torch
from torch import nn

from receipt_distill.lora import (
    LoRALinear,
    charger,
    compter,
    couches_lora,
    fusionner,
    injecter,
    sauvegarder,
)

D, KV, MLP = 12, 4, 20  # dimension, k et v réduits (comme le GQA de Qwen), MLP


class Bloc(nn.Module):
    """Bloc à la Qwen2 : attention (q, k, v, o) et MLP (gate, up, down), sans le calcul réel."""

    def __init__(self) -> None:
        super().__init__()
        self.self_attn = nn.Module()
        for nom, entree, sortie in [
            ("q_proj", D, D),
            ("k_proj", D, KV),
            ("v_proj", D, KV),
            ("o_proj", KV, D),
        ]:
            self.self_attn.add_module(nom, nn.Linear(entree, sortie))
        self.mlp = nn.Module()
        for nom, entree, sortie in [
            ("gate_proj", D, MLP),
            ("up_proj", D, MLP),
            ("down_proj", MLP, D),
        ]:
            self.mlp.add_module(nom, nn.Linear(entree, sortie, bias=False))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a = self.self_attn
        x = x + a.o_proj(a.q_proj(x)[..., :KV] * a.k_proj(x) + a.v_proj(x))
        m = self.mlp
        return x + m.down_proj(torch.relu(m.gate_proj(x)) * m.up_proj(x))


class Modele(nn.Module):
    """Deux blocs et une tête de sortie (non ciblée par LoRA)."""

    def __init__(self) -> None:
        super().__init__()
        self.layers = nn.ModuleList([Bloc(), Bloc()])
        self.lm_head = nn.Linear(D, 7, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for bloc in self.layers:
            x = bloc(x)
        return self.lm_head(x)


@pytest.fixture
def modele() -> Modele:
    torch.manual_seed(0)
    return Modele()


def entrainer(m: nn.Module, pas: int = 5) -> None:
    """Quelques pas de descente, pour que B A ne soit plus nul."""
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=1e-2)
    for _ in range(pas):
        m(torch.randn(3, D)).pow(2).mean().backward()
        opt.step()
        opt.zero_grad()


# injection


def test_injecter_cible_les_sept_couches_et_pas_la_tete(modele):
    noms = injecter(modele)
    assert len(noms) == 2 * 7
    assert "lm_head" not in noms and isinstance(modele.lm_head, nn.Linear)
    assert all(isinstance(c, LoRALinear) for c in couches_lora(modele).values())


def test_sortie_identique_au_depart(modele):
    x = torch.randn(3, D)
    avant = modele(x)
    injecter(modele)
    modele.train()  # même avec le dropout actif : B = 0, la mise à jour est nulle
    assert torch.equal(modele(x), avant)


def test_seuls_a_et_b_apprennent(modele):
    injecter(modele, r=2)
    entrainables, total = compter(modele)
    # r · (entrée + sortie) par couche, pour les deux blocs
    attendu = (
        2
        * 2
        * sum(e + s for e, s in [(D, D), (D, KV), (D, KV), (KV, D), (D, MLP), (D, MLP), (MLP, D)])
    )
    assert entrainables == attendu < total
    modele(torch.randn(3, D)).sum().backward()
    for nom, p in modele.named_parameters():
        assert (p.grad is not None) == (nom.endswith(".A") or nom.endswith(".B")), nom


def test_a_et_b_en_fp32_sur_une_base_fp16(modele):
    modele.half()
    injecter(modele)
    couche = modele.layers[0].self_attn.q_proj
    assert couche.A.dtype == couche.B.dtype == torch.float32
    sortie = modele(torch.randn(3, D, dtype=torch.float16))
    assert sortie.dtype == torch.float16
    sortie.float().sum().backward()
    assert couche.B.grad is not None and couche.B.grad.dtype == torch.float32


# fusion


def test_fusion_meme_sortie_sans_couche_lora(modele):
    base = copy.deepcopy(modele).eval()
    injecter(modele)
    entrainer(modele)
    modele.eval()
    x = torch.randn(3, D)
    avant = modele(x)
    assert not torch.allclose(avant, base(x))  # l'entraînement a bien changé B A
    fusionner(modele)
    assert couches_lora(modele) == {}
    assert isinstance(modele.layers[0].mlp.down_proj, nn.Linear)
    torch.testing.assert_close(modele(x), avant, rtol=1e-5, atol=1e-5)


# sauvegarde


def test_sauvegarder_puis_charger_sur_une_base_neuve(modele, tmp_path):
    torch.manual_seed(1)
    neuf = Modele()
    neuf.load_state_dict(modele.state_dict())  # même base, avant injection
    injecter(modele)
    entrainer(modele)
    modele.eval()
    chemin = tmp_path / "adapter.pt"
    sauvegarder(modele, chemin, {"pas": 5})

    meta = charger(neuf, chemin)
    neuf.eval()
    x = torch.randn(3, D)
    assert meta == {"pas": 5}
    torch.testing.assert_close(neuf(x), modele(x))


def test_charger_refuse_un_adapter_d_un_autre_modele(modele, tmp_path):
    injecter(modele, cibles=("q_proj",))
    chemin = tmp_path / "adapter.pt"
    sauvegarder(modele, chemin)
    autre = nn.Sequential()
    autre.add_module("q_proj", nn.Linear(D, D))
    autre.add_module("k_proj", nn.Linear(D, KV))
    with pytest.raises(ValueError, match="ne correspond pas"):
        charger(autre, chemin)
