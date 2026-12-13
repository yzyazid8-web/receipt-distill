# receipt-distill

**Distillation de gpt-oss-120b vers un modèle 80 fois plus petit, pour transformer le texte d'un
reçu en JSON.** Qwen2.5-1.5B est fine-tuné avec un LoRA codé à la main en PyTorch, quantifié en
8 bits, puis servi sur CPU.

Sur 100 reçus jamais vus, l'élève dépasse son professeur : **51 reçus entièrement corrects contre
37** (McNemar, p = 0,007).

[Démo](https://receipt-distill.politebeach-befb1bc3.francecentral.azurecontainerapps.io) ·
[Modèle](https://huggingface.co/YazidFarez/receipt-distill-qwen2.5-1.5b-gguf) ·
[Entraînement sur Kaggle](https://www.kaggle.com/code/yazidfarez/receipt-distill-entrainement) ·
[Journal des décisions](docs/decisions.md) ·
[Références](docs/references.md)

> La démo s'éteint sans visiteur : le premier chargement prend environ une minute.

## Exemples

Textes réels du test de CORD, réponses du modèle en service.

**Vocabulaire indonésien, prix unitaires, deux totaux**

```text
BASO KUAH 1 43.636 43.636
A.MINERAL GELAS 1 3,000 3,000
TOTAL 46.636
DPP 46.636
TAX 10.00 % 4.664
GRAND TOTAL 51.300
TUNAI 52.000
KEMBALI 700
```
```json
{"articles": [
   {"nom": "BASO KUAH", "quantite": "1", "prix_unitaire": "43.636", "prix": "43.636"},
   {"nom": "A.MINERAL GELAS", "quantite": "1", "prix_unitaire": "3,000", "prix": "3,000"}],
 "sous_total": "46.636", "taxe": "4.664", "total": "51.300",
 "especes": "52.000", "rendu": "700"}
```
`TUNAI` (espèces) et `KEMBALI` (monnaie rendue) sont compris, et `TOTAL` est reconnu comme le
sous-total.

**Texte mal lu**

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
`SubTulal` et `Lash` (*Cash*) sont bien interprétés.

<details>
<summary>Autre format de montants, avec les options d'un article</summary>

```text
6 Pcs Cheese Tart 165000.00
Box of 6
PP Carrier
Subtotal: Rp 165000.00
Total Tax Included: Rp 15000.00
Total: Rp 165000.00
Customer Paid Cash: Rp 200000.00
Customer Change: Rp 35000.00
```
```json
{"articles": [
   {"nom": "Cheese Tart", "quantite": "6", "prix": "165000.00",
    "sous_articles": [{"nom": "Box of 6"}, {"nom": "PP Carrier"}]}],
 "sous_total": "Rp 165000.00", "taxe": "Rp 15000.00", "total": "Rp 165000.00",
 "especes": "Rp 200000.00", "rendu": "Rp 35000.00"}
```
</details>

**Une erreur typique.** Dans `1 JASMINE MT ( L ) 24,000` suivi de `COCONUT JELLY ( L ) 4,000`, le
supplément devrait être rattaché à la boisson. Le modèle en fait un article séparé : les montants
sont justes, mais le reçu compte comme faux.

## Résultats

Test de CORD v2, 100 reçus.

| | Qwen2.5-1.5B avant | Professeur gpt-oss-120b | **Élève distillé, servi** | Élève entraîné sur annotations humaines |
|---|---|---|---|---|
| F1 de Donut | 49,6 % | 81,2 % | **86,1 %** | 90,4 % |
| Reçus entièrement corrects | 2 % | 37 % | **51 %** | 59 % |
| Total correct | 89 % | 88 % | **94 %** | 94 % |
| JSON valide | 98 % | 97 % | **100 %** | 98 % |

- **Contre le professeur :** +4,9 points de F1 [+1,3 ; +8,3] et +14 reçus corrects [+5 ; +23],
  bootstrap apparié à 95 %. L'écart sur le total n'est pas significatif (p = 0,11).
- **Contre les annotations humaines :** elles restent une meilleure source d'apprentissage. La
  distillation s'en approche sans les utiliser comme cible d'entraînement.
- L'élève servi est quantifié en Q8_0, avec décodage contraint. Les deux autres
  modèles Qwen sont évalués sans quantification ni contrainte, et le professeur en mode JSON.

## Méthode

```mermaid
flowchart LR
  CORD[(CORD v2)] --> P[Professeur<br/>gpt-oss-120b]
  CORD --> S[Reçus synthétiques<br/>et bruit OCR]
  P --> D[Filtrage et<br/>décontamination]
  S --> D
  D --> L[Fine-tuning LoRA<br/>Qwen2.5-1.5B]
  L --> Q[Fusion et<br/>quantification Q8_0]
  Q --> E[Évaluation<br/>F1, bootstrap, McNemar]
  Q --> H[(Hugging Face)]
  H --> I[Image Docker<br/>GitHub Actions]
  I --> A[API<br/>FastAPI + llama.cpp]
```

1. **Données.** 1 201 exemples : 579 tirés de reçus réels, étiquetés par le professeur, et 622
   synthétiques, dont la réponse est connue par construction. Une partie reçoit du bruit d'OCR
   simulé.
2. **Décontamination.** 34 reçus de validation et de test avaient un jumeau dans l'entraînement :
   58 exemples ont été retirés.
3. **LoRA codé à la main.** r = 16, alpha = 32, sur toutes les couches linéaires : 18,5 M de
   paramètres entraînés, soit 1,2 % du modèle. Learning rate 2e-4, 2 epochs, fp16 sur un GPU T4
   (Kaggle).
4. **Quantification.** Q8_0 retenu. La version 4 bits a été écartée : elle inventait des sous-totaux
   absents des reçus.
5. **Service.** Décodage contraint par un JSON Schema, réponse en flux, et contrôles arithmétiques
   qui signalent les montants incohérents.

Chaque choix, chaque incident et chaque mesure sont détaillés dans le
[journal des décisions](docs/decisions.md).

## Limites

- **Un reçu sur deux contient au moins une erreur.** Sur ces 49 reçus, le total reste juste dans 43
  cas, et seuls les articles sont en cause dans 24.
- Les scores portent sur le texte annoté de CORD, plus propre qu'une sortie d'OCR. Avec des erreurs
  simulées (55 reçus), la F1 avant quantification passe de 85,6 % à 78,9 %.
- Reçus indonésiens uniquement. Les factures ne sont pas couvertes.
- Aucune annotation humaine ne sert de cible d'entraînement, mais celles de CORD ont servi à
  calibrer le générateur synthétique, à montrer un exemple au professeur et à choisir les réglages.

## Essayer en local

```bash
docker run -p 8000:8000 ghcr.io/yzyazid8-web/receipt-distill:latest
```
Puis ouvrir http://localhost:8000. L'image contient le modèle et demande environ 2 Go de mémoire.

## Reproduire

```bash
uv sync
uv run poe extraire-cord         # CORD v2, annotations seulement
uv run poe etiqueter             # professeur, clé GROQ_API_KEY dans .env
uv run poe synthetique           # reçus synthétiques et copies bruitées
uv run poe entrainement-donnees  # filtrage, décontamination, jeux finaux
uv run poe check                 # lint, types, tests
```
Le reste tourne sur Kaggle, avec le code de `kaggle/` :

- [modèles de base](https://www.kaggle.com/code/yazidfarez/receipt-distill-references) ;
- [entraînement et évaluation](https://www.kaggle.com/code/yazidfarez/receipt-distill-entrainement) ;
- [fusion, conversion GGUF et quantification](https://www.kaggle.com/code/yazidfarez/receipt-distill-gguf) ;
- datasets : [entraînement](https://www.kaggle.com/datasets/yazidfarez/receipt-distill-donnees-entrainement),
  [adapters et tests](https://www.kaggle.com/datasets/yazidfarez/receipt-distill-evaluation).

## Organisation

| Dossier | Contenu |
|---|---|
| `src/receipt_distill/` | Schéma, données, LoRA, évaluation, service |
| `kaggle/` | Entraînement, références, conversion GGUF |
| `scripts/` | Étapes en ligne de commande |
| `charge/` | Test de charge Locust |
| `infra/` | Déploiement Azure (Bicep) |
| `docs/` | Décisions, références, déploiement |

## Licences

- **Code et modèle publié :** Apache 2.0 ([LICENSE](LICENSE)).
- **Modèle de base :** [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct),
  Alibaba Cloud, Apache 2.0, modifié par fine-tuning et quantification.
- **Professeur :** [gpt-oss-120b](https://huggingface.co/openai/gpt-oss-120b), OpenAI, Apache 2.0.
- **Reçus**, y compris les exemples ci-dessus et `charge/recus.jsonl` :
  [CORD v2](https://huggingface.co/datasets/naver-clova-ix/cord-v2), Park et al., 2019, CC BY 4.0.
