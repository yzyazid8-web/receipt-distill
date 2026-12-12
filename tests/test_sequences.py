"""Tests des séquences d'entraînement : masquage des labels, batches et loss."""

import random
import re
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from receipt_distill.sequences import (
    FIN,
    IGNORE,
    assembler,
    construire,
    lots,
    perte,
    prompt,
    sequence,
)

SPECIAUX = {"<|im_start|>": 1001, FIN: 1002, "<|endoftext|>": 1003}


class FauxTokenizer:
    """Tokenizer caractère par caractère, avec les tokens spéciaux et le chat template de Qwen."""

    pad_token_id = SPECIAUX["<|endoftext|>"]

    def apply_chat_template(self, conversation, tokenize=False, add_generation_prompt=False):
        texte = "".join(f"<|im_start|>{m['role']}\n{m['content']}{FIN}\n" for m in conversation)
        return texte + ("<|im_start|>assistant\n" if add_generation_prompt else "")

    def __call__(self, text, add_special_tokens=False):
        morceaux = re.split(r"(<\|im_start\|>|<\|im_end\|>|<\|endoftext\|>)", text)
        ids = [
            SPECIAUX[m] if m in SPECIAUX else ord(c)
            for m in morceaux
            for c in ([m] if m in SPECIAUX else m)
        ]
        return {"input_ids": ids}

    def decode(self, ids):
        inverse = {v: k for k, v in SPECIAUX.items()}
        return "".join(inverse.get(i, chr(i)) for i in ids)


TOK = FauxTokenizer()


# séquences


def test_sequence_seule_la_reponse_et_la_fin_sont_apprises():
    s = sequence(TOK, "Consigne", "TOTAL 5", '{"total":"5"}')
    debut = prompt(TOK, "Consigne", "TOTAL 5")
    assert s["input_ids"][: len(debut)] == debut
    assert s["labels"][: len(debut)] == [IGNORE] * len(debut)
    appris = [t for t in s["labels"] if t != IGNORE]
    assert TOK.decode(appris) == '{"total":"5"}' + FIN
    assert TOK.decode(debut).endswith("<|im_start|>assistant\n")


def test_construire_exclut_sans_tronquer():
    court = {"id": "a", "texte": "x", "cible": "{}"}
    long = {"id": "b", "texte": "x" * 200, "cible": "{}"}
    taille_court = len(sequence(TOK, "C", "x", "{}")["input_ids"])
    gardees, exclues = construire(TOK, "C", [court, long], longueur_max=taille_court)
    assert [s["id"] for s in gardees] == ["a"] and exclues == ["b"]
    assert len(gardees[0]["input_ids"]) == taille_court


# batches


def test_lots_chaque_sequence_une_fois_ordre_reproductible():
    seqs = [{"id": str(i)} for i in range(10)]
    premiers = [[s["id"] for s in lot] for lot in lots(seqs, 4, random.Random(0))]
    assert [len(lot) for lot in premiers] == [4, 4, 2]
    assert sorted(i for lot in premiers for i in lot) == sorted(s["id"] for s in seqs)
    assert premiers == [[s["id"] for s in lot] for lot in lots(seqs, 4, random.Random(0))]
    assert premiers != [[s["id"] for s in lot] for lot in lots(seqs, 4, random.Random(1))]


def test_assembler_padding_a_droite():
    lot = [
        {"input_ids": [1, 2, 3], "labels": [IGNORE, 2, 3]},
        {"input_ids": [4], "labels": [IGNORE]},
    ]
    t = assembler(lot, pad_id=0)
    assert t["input_ids"].tolist() == [[1, 2, 3], [4, 0, 0]]
    assert t["attention_mask"].tolist() == [[1, 1, 1], [1, 0, 0]]
    assert t["labels"].tolist() == [[IGNORE, 2, 3], [IGNORE, IGNORE, IGNORE]]


# loss


class Petit(nn.Module):
    """Modèle causal minimal à l'interface de transformers : `model(...)` puis `lm_head`."""

    def __init__(self, vocab: int = 20, d: int = 8) -> None:
        super().__init__()
        corps = nn.Embedding(vocab, d)
        self.model = lambda input_ids, attention_mask, **_: SimpleNamespace(
            last_hidden_state=corps(input_ids)
        )
        self.corps = corps
        self.lm_head = nn.Linear(d, vocab, bias=False)


def test_perte_egale_la_loss_sur_tous_les_logits():
    torch.manual_seed(0)
    m = Petit()
    lot = assembler(
        [
            {"input_ids": [1, 2, 3, 4, 5], "labels": [IGNORE, IGNORE, 3, 4, 5]},
            {"input_ids": [6, 7, 8], "labels": [IGNORE, 7, 8]},
        ],
        pad_id=0,
    )
    somme, n = perte(m, lot)
    # référence naïve : logits de toute la séquence, décalés d'une position
    logits = m.lm_head(m.corps(lot["input_ids"]))[:, :-1]
    attendu = F.cross_entropy(
        logits.reshape(-1, 20), lot["labels"][:, 1:].reshape(-1), reduction="sum"
    )
    assert n == 5
    torch.testing.assert_close(somme, attendu)
    somme.backward()
    assert m.lm_head.weight.grad is not None


def test_perte_par_morceaux_identique_valeur_et_gradient():
    torch.manual_seed(0)
    lot = assembler(
        [
            {"input_ids": list(range(1, 12)), "labels": [IGNORE, IGNORE, *range(3, 12)]},
            {"input_ids": [6, 7, 8, 9], "labels": [IGNORE, 7, 8, 9]},
        ],
        pad_id=0,
    )
    resultats = []
    for morceau in (None, 4):
        torch.manual_seed(0)
        m = Petit()
        somme, n = perte(m, lot, morceau=morceau)
        somme.backward()
        resultats.append(
            (somme.detach(), n, m.lm_head.weight.grad.clone(), m.corps.weight.grad.clone())
        )
    (s1, n1, g1, e1), (s2, n2, g2, e2) = resultats
    assert n1 == n2 == 12
    torch.testing.assert_close(s1, s2)
    torch.testing.assert_close(g1, g2)
    torch.testing.assert_close(e1, e2)


# vrai tokenizer de Qwen (lancé avec le groupe explo, si le tokenizer est en cache)


def test_qwen_labels_et_conversation_complete():
    transformers = pytest.importorskip("transformers")
    try:
        tok = transformers.AutoTokenizer.from_pretrained(
            "Qwen/Qwen2.5-1.5B-Instruct", local_files_only=True
        )
    except OSError:
        pytest.skip("tokenizer Qwen absent du cache")
    cible = '{"articles":[{"nom":"NASI PUTIH","prix":"10,000"}],"total":"Rp 15,000"}'
    s = sequence(tok, "Extrais le reçu.", "NASI PUTIH 10,000\nTOTAL Rp 15,000", cible)
    appris = [t for t in s["labels"] if t != IGNORE]
    assert tok.decode(appris) == cible + FIN
    assert appris[-1] == tok.convert_tokens_to_ids(FIN)
    # mêmes tokens que la conversation complète rendue par le chat template (sans le "\n" final)
    complete = tok.apply_chat_template(
        [
            {"role": "system", "content": "Extrais le reçu."},
            {"role": "user", "content": "NASI PUTIH 10,000\nTOTAL Rp 15,000"},
            {"role": "assistant", "content": cible},
        ],
        tokenize=False,
    )
    assert s["input_ids"] == tok(complete, add_special_tokens=False)["input_ids"][:-1]
