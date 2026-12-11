"""Tests de la génération par batches et du schedule du learning rate."""

import pytest
import torch

from receipt_distill.generation import couper_a_la_fin, generer, padding_gauche
from receipt_distill.optimisation import facteur_lr, steps_par_epoch

# génération


def test_padding_gauche():
    t = padding_gauche([[5, 6, 7], [8]], pad_id=0)
    assert t["input_ids"].tolist() == [[5, 6, 7], [0, 0, 8]]
    assert t["attention_mask"].tolist() == [[1, 1, 1], [0, 0, 1]]


def test_couper_a_la_fin():
    assert couper_a_la_fin([3, 4, 9, 0, 0], fin_id=9, pad_id=0) == [3, 4]
    assert couper_a_la_fin([3, 4, 0], fin_id=9, pad_id=0) == [3, 4]  # tokens_max atteint


def test_generer_par_batches_comme_un_par_un():
    """Le padding à gauche ne change pas la sortie greedy : batch et un par un concordent."""
    transformers = pytest.importorskip("transformers")
    torch.manual_seed(0)
    config = transformers.Qwen2Config(
        vocab_size=50,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
    )
    modele = transformers.Qwen2ForCausalLM(config).eval()
    prompts = [[5, 6, 7, 8, 9, 10], [11, 12], [13, 14, 15], [16]]
    ensemble = generer(modele, prompts, pad_id=0, fin_id=1, lot=4, tokens_max=6)
    seuls = [generer(modele, [p], pad_id=0, fin_id=1, lot=1, tokens_max=6)[0] for p in prompts]
    assert ensemble == seuls
    assert all(1 not in s and 0 not in s for s in ensemble)


def test_generer_ignore_la_penalite_du_modele():
    """Greedy pur : la pénalité de répétition du generation_config ne change pas la sortie."""
    transformers = pytest.importorskip("transformers")
    torch.manual_seed(0)
    config = transformers.Qwen2Config(
        vocab_size=200,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
    )
    modele = transformers.Qwen2ForCausalLM(config).eval()
    prompts = [[5, 6, 7, 8]]
    neutre = generer(modele, prompts, pad_id=0, fin_id=1, tokens_max=8)
    modele.generation_config.repetition_penalty = 1.1
    assert generer(modele, prompts, pad_id=0, fin_id=1, tokens_max=8) == neutre


# schedule


def test_facteur_lr_warmup_puis_cosinus():
    total = 100
    facteurs = [facteur_lr(p, total, 0.05) for p in range(total)]
    assert facteurs[0] == pytest.approx(0.2) and facteurs[4] == pytest.approx(1.0)
    assert all(a >= b for a, b in zip(facteurs[4:], facteurs[5:], strict=False))  # décroissant
    assert facteurs[-1] < 0.01


def test_steps_par_epoch():
    assert steps_par_epoch(1191, 4, 4) == 75  # 298 micro-batches, le dernier step en a 2
    assert steps_par_epoch(16, 4, 4) == 1
