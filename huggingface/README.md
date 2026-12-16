---
license: apache-2.0
base_model: Qwen/Qwen2.5-1.5B-Instruct
base_model_relation: finetune
datasets:
  - naver-clova-ix/cord-v2
language:
  - id
  - en
library_name: gguf
pipeline_tag: text-generation
tags:
  - distillation
  - knowledge-distillation
  - lora
  - information-extraction
  - structured-output
  - json
  - receipts
  - gguf
  - llama.cpp
  - cpu
---

# receipt-distill: receipt text to JSON

**A 1.5B model distilled from gpt-oss-120b that turns the OCR text of a receipt into JSON, and
beats its teacher.** On 100 unseen receipts, **51 are fully correct, against 37 for the teacher**
(McNemar, p = 0.007). Quantized to 8 bits, it runs on a laptop CPU with llama.cpp.

[**Code**](https://github.com/yzyazid8-web/receipt-distill) ·
[**Live demo**](https://yzyazid8-web.github.io/recus/) ·
[**Training notebook**](https://www.kaggle.com/code/yazidfarez/receipt-distill-entrainement) ·
[**Quickstart**](#quickstart)

## Highlights

- **Beats its 120B teacher** on fully correct receipts (51 % vs 37 %) and on field-level F1
  (86.1 % vs 81.2 %), with paired bootstrap confidence intervals that exclude zero.
- **From 2 % to 51 % fully correct receipts** compared with the same model before fine-tuning.
- **100 % valid JSON**, thanks to constrained decoding with the provided JSON Schema.
- **No human label used as a training target.** The teacher labels real receipts, and synthetic
  receipts provide answers known by construction.
- **Hand-written LoRA in PyTorch**, trained on a free Kaggle T4 GPU, then merged and quantized.

## Quick facts

| Field | Value |
|---|---|
| Task | Structured extraction: line items, fees, total and payment, from receipt text |
| Input | OCR text of a receipt (the model does not read images) |
| Output | One JSON object, valid against `schema_reponse.json` |
| Base model | [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) |
| Teacher | [gpt-oss-120b](https://huggingface.co/openai/gpt-oss-120b) |
| Method | Knowledge distillation, LoRA (r = 16, alpha = 32), merged into the base weights |
| Quantization | Q8_0 (8 bits), 1.65 GB |
| Runtime | llama.cpp (`b12977`), CPU only |
| Evaluation | 100 test receipts of CORD v2, never seen in training |
| Speed | About 15 s per receipt on a 4-core laptop CPU (Intel i5-8365U) |
| License | Apache 2.0 |

## Files

| File | Content |
|---|---|
| `receipt-distill-Q8_0.gguf` | Merged and quantized model (1.65 GB) |
| `schema_reponse.json` | JSON Schema of the answer, for constrained decoding |

## Results

Test split of CORD v2, 100 receipts.

| | Qwen2.5-1.5B, before | Teacher gpt-oss-120b | **This model** | Same student, trained on human labels |
|---|---|---|---|---|
| Donut F1 | 49.6 % | 81.2 % | **86.1 %** | 90.4 % |
| Fully correct receipts | 2 % | 37 % | **51 %** | 59 % |
| Correct total | 89 % | 88 % | **94 %** | 94 % |
| Valid JSON | 98 % | 97 % | **100 %** | 98 % |

- **Against the teacher:** +4.9 F1 points [+1.3; +8.3] and +14 fully correct receipts [+5; +23],
  95 % paired bootstrap. The gap on the total alone is not significant (p = 0.11).
- **Against human labels:** they remain a better training signal. Distillation gets close without
  using them as targets.
- **How each column was measured:** this model is the published Q8_0 file with constrained
  decoding. The other Qwen models are evaluated without quantization or constraint, and the
  teacher in JSON mode.
- **Why 8 bits:** a 4-bit version (Q4_K_M) was rejected because, on the same test, it added
  subtotals that do not appear on the receipts.

## Example

Real text from the CORD test split, and the model's answer. The JSON keys are in French, as in
training: `articles` (line items), `nom` (name), `quantite` (quantity), `prix` (price),
`sous_total` (subtotal), `taxe` (tax), `especes` (cash), `rendu` (change).

```text
1 Superice Cauburry 17,727
SubTulal: 17,727
PB1: 1,773
Total: 19,500
Lash: 100,000
Change: 80,500
```

```json
{"articles": [{"nom": "Superice Cauburry", "quantite": "1", "prix": "17,727"}],
 "sous_total": "17,727", "taxe": "1,773", "total": "19,500",
 "especes": "100,000", "rendu": "80,500"}
```

OCR mistakes such as `SubTulal` and `Lash` (*Cash*) are interpreted correctly.

## Quickstart

The output format was learned with one exact prompt, written in French. **Use it verbatim**: any
other prompt degrades the results. Decode greedily, without repetition penalty, with the provided
schema.

```bash
llama-server -m receipt-distill-Q8_0.gguf -c 4096 -np 1 --port 8080
```

```python
import json
import urllib.request

# Training prompt, to keep exactly as is
CONSIGNE = """Extrais les informations de ce reçu de caisse. Réponds uniquement par un objet JSON.
Clés, dans cet ordre : articles (liste de {nom, quantite, prix_unitaire, prix, remise, sous_articles}, sous_articles étant une liste de {nom, quantite, prix}), sous_total, remise, service, taxe, autres_frais, total, especes, carte, paiement_electronique, rendu.
Recopie chaque valeur exactement comme elle est écrite. Omets toute clé dont l'information est absente du reçu."""

texte = "2 NASI GORENG 50,000\n1 ES TEH 8,000\nTOTAL 58,000\nCASH 100,000\nCHANGE 42,000"
corps = {
    "prompt": f"<|im_start|>system\n{CONSIGNE}<|im_end|>\n<|im_start|>user\n{texte}<|im_end|>\n"
    "<|im_start|>assistant\n",
    "n_predict": 768,
    "temperature": 0,
    "top_k": 1,
    "repeat_penalty": 1.0,
    "json_schema": json.load(open("schema_reponse.json", encoding="utf-8")),
}
requete = urllib.request.Request(
    "http://127.0.0.1:8080/completion",
    data=json.dumps(corps).encode(),
    headers={"Content-Type": "application/json"},
)
print(json.load(urllib.request.urlopen(requete))["content"])
```

## Intended use and limitations

**Intended use:** research and demonstration of knowledge distillation for structured extraction,
and a starting point for receipt parsing pipelines where a human or a rule checks the amounts.

**Limitations:**

- **About one receipt in two still contains at least one error.** Check the amounts before any
  accounting use. A typical error: an add-on (`COCONUT JELLY` after a drink) is returned as a
  separate item instead of a sub-item.
- **Indonesian receipts only.** Trained and evaluated on receipts in Indonesian rupiah. Other
  countries, languages and currencies are not evaluated, and invoices (customer, invoice number,
  VAT) are not covered.
- **Clean text.** Scores use the annotated text of CORD, cleaner than raw OCR output. On 55
  receipts with simulated OCR errors, F1 before quantization drops from 85.6 % to 78.9 %.
- **Not an OCR model.** It needs the text of the receipt as input.

## Training

- **Data:** 1,201 examples. 579 come from real CORD receipts (with or without simulated OCR noise),
  labeled by gpt-oss-120b; 622 are synthetic receipts whose answer is known by construction.
- **Decontamination:** 34 validation and test receipts had a near-duplicate in the training set;
  the 58 corresponding training examples were removed.
- **Role of human labels:** none is used as a training target. CORD annotations served to calibrate
  the synthetic generator, to give the teacher one example, and to select the learning rate and the
  epoch on the validation split.
- **Fine-tuning:** LoRA written by hand in PyTorch, on every linear layer: 18.5 M trained
  parameters (1.2 % of the model). Learning rate 2e-4, effective batch size 16, 2 epochs selected
  on validation, fp16 on a Kaggle T4 GPU.
- **Export:** adapter merged into the base weights, conversion and quantization with llama.cpp
  `b12977`.

Every step is reproducible from the [code](https://github.com/yzyazid8-web/receipt-distill) and
the public Kaggle notebooks:
[baselines](https://www.kaggle.com/code/yazidfarez/receipt-distill-references),
[training and evaluation](https://www.kaggle.com/code/yazidfarez/receipt-distill-entrainement),
[merge and quantization](https://www.kaggle.com/code/yazidfarez/receipt-distill-gguf).

## License and attributions

Released under the Apache 2.0 license, like the base model
[Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct), modified here by
fine-tuning and quantization. Receipts come from
[CORD v2](https://huggingface.co/datasets/naver-clova-ix/cord-v2) (Park et al., 2019), under the
CC BY 4.0 license.
