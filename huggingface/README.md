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
  - lora
  - information-extraction
  - receipts
  - gguf
---

# receipt-distill : du texte d'un reçu au JSON

Qwen2.5-1.5B-Instruct spécialisé dans une seule tâche : extraire en JSON les articles, les frais, le
total et le paiement d'un reçu de caisse, à partir de son **texte OCR** (le modèle ne lit pas les
images). Il est entraîné par distillation de gpt-oss-120b, puis quantifié pour tourner sur CPU.

Code, choix et incidents : https://github.com/yzyazid8-web/receipt-distill

| Fichier | Contenu |
|---|---|
| `receipt-distill-Q8_0.gguf` | Modèle fusionné et quantifié en 8 bits (1,65 Go) |
| `schema_reponse.json` | JSON Schema de la réponse, pour le décodage contraint |

## Résultats

Test de CORD v2 (100 reçus), avec le fichier publié, llama.cpp sur CPU et décodage contraint.

| | gpt-oss-120b (professeur) | Ce modèle |
|---|---|---|
| F1 de Donut | 81,2 % | **86,1 %** |
| Reçus entièrement corrects | 37 % | **51 %** |
| Total correct | 88 % | 94 % |
| JSON valide | 97 % | 100 % |

- Écart avec le professeur : +4,9 points de F1 [+1,3 ; +8,3] et +14 points de reçus corrects
  [+5 ; +23] (bootstrap apparié à 95 %, McNemar p = 0,007). L'écart sur le total n'est pas
  significatif (p = 0,11).
- Le même modèle entraîné sur les annotations humaines de CORD reste meilleur : 90,4 % de F1 et
  59 % de reçus corrects, avant quantification.
- Ce fichier a été retenu après qu'une version en 4 bits (Q4_K_M) a montré, au même test, qu'elle
  ajoutait des sous-totaux absents des reçus.

## Limites

- **Un reçu sur deux contient au moins une erreur.** Les montants doivent être contrôlés avant tout
  usage comptable.
- Appris et évalué sur des reçus indonésiens, en roupies. Les autres pays, langues et devises ne
  sont pas évalués ; les factures (client, numéro, TVA) ne sont pas couvertes.
- Les scores portent sur le texte annoté de CORD, plus propre que la sortie d'un OCR. Sur 55 reçus
  aux erreurs d'OCR simulées, la F1 avant quantification passe de 85,6 % à 78,9 %.
- Environ 15 s par reçu sur un processeur de portable à 4 cœurs (i5-8365U).

## Utilisation

Le format de réponse est appris avec une consigne précise : toute autre consigne dégrade les
résultats. Génération greedy, sans pénalité de répétition, avec le schéma fourni.

```bash
llama-server -m receipt-distill-Q8_0.gguf -c 4096 -np 1 --port 8080
```

```python
import json
import urllib.request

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

## Entraînement

- **Données :** 579 exemples tirés de reçus réels de CORD (bruités ou non), étiquetés par
  gpt-oss-120b, et 622 exemples synthétiques dont la réponse est connue par construction. Les
  exemples décrivant la même commande qu'un reçu de validation ou de test ont été retirés.
- **Rôle des annotations humaines :** aucune ne sert de cible d'entraînement. Celles de CORD ont
  servi à calibrer le générateur synthétique, à montrer un exemple au professeur et à choisir le
  learning rate et l'epoch sur la validation.
- **Méthode :** LoRA codé à la main (r = 16, alpha = 32), learning rate 2e-4, batch effectif de 16,
  2 epochs retenues sur la validation, fp16 sur un GPU T4.
- **Export :** adapter fusionné, conversion et quantification avec llama.cpp `b12977`.

## Licence et attributions

Publié sous licence Apache 2.0, comme le modèle de base
[Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct), modifié ici par
entraînement et quantification. Reçus issus de
[CORD v2](https://huggingface.co/datasets/naver-clova-ix/cord-v2) (Park et al., 2019), sous licence
CC BY 4.0.
