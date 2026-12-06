# Journal des décisions

Chaque choix : ce que c'est, pourquoi, ce qu'il faut savoir. Les « ref N » renvoient à
[references.md](references.md).

## J1 — Socle

### Gestionnaire de projet : uv
- **Quoi** : outil qui crée l'environnement virtuel, installe les dépendances et écrit `uv.lock`,
  la liste exacte des versions installées.
- **Pourquoi** : le fichier de verrouillage rend l'installation reproductible ; même outil que les
  autres projets.
- **À savoir** : `pyproject.toml` déclare des bornes minimales (`>=`), `uv.lock` fige les versions
  réellement résolues. On versionne les deux.

### Disposition `src/`
- **Quoi** : le code vit dans `src/receipt_distill/`, installé comme un paquet.
- **Pourquoi** : les tests importent le paquet installé, pas les fichiers du dossier courant ; et le
  même paquet sera installé sur Kaggle, où le notebook se contentera d'appeler ses fonctions.
- **À savoir** : `requires-python = ">=3.11"` parce que les notebooks Kaggle tournent en Python
  3.11, alors que la machine locale est en 3.12.

### Dépendances ajoutées seulement quand on en a besoin
- **Quoi** : au J1, seulement `datasets` (CORD), `groq` (professeur), `pydantic` (schéma) et
  `python-dotenv` (clé dans `.env`). Outils de développement : ruff, mypy, pytest.
- **Pourquoi** : PyTorch, Transformers et PEFT ne servent qu'à l'entraînement, sur Kaggle ; les
  installer ici alourdirait la machine (8 Go de RAM) pour rien.

### Qualité : ruff, mypy, pytest
- **ruff** : formatage et règles de style (imports triés, syntaxe moderne, pièges courants).
- **mypy** : vérification des types.
- **pytest** : tests.

### Vérification 1 — Quota GPU Kaggle
- **Résultat (06/12/2026)** : 30 h de GPU par semaine, remise à zéro le samedi
  (`kaggle quota`, CLI ≥ 2.2.5). Confirme le chiffre de source secondaire du rapport (§ 9.4).
- **À savoir** : seul le T4 ×2 est gratuit depuis le retrait du P100 (ref 45) ; pas de bf16.

### Vérification 2 — Structure réelle de CORD v2
- **Résultat** : `ground_truth` est une chaîne JSON avec les clés `gt_parse`, `meta`,
  `valid_line`, `roi`, `repeating_symbol`, `dontcare`. Chaque `valid_line` contient des mots avec
  `text`, `quad` (coordonnées), `row_id` et `is_key`.
- **Observé dans `gt_parse`** :
  - la super-classe s'écrit `sub_total` (et non `subtotal` comme dans le README de CORD) ;
  - `cnt` vaut tantôt « 1 x », tantôt « 1 » ;
  - `price` est le **montant de la ligne**, pas le prix unitaire (« 3 x … 366,000 ») ;
  - montants en chaînes avec virgule des milliers, parfois avec un point parasite (« 40,000. ») ;
  - montants négatifs possibles (`changeprice` « -16,000 », arrondi `etc` « -45 ») ;
  - sous-articles dans une clé `sub` (« WELL DONE ») ;
  - champs absents plutôt que vides.
- **Conséquence** : normalisation obligatoire avant toute métrique (rapport § 12), au J2.

### Texte d'entrée : reconstruit depuis les mots annotés
- **Quoi** : `texte_ocr()` regroupe les mots par `row_id`, trie les lignes de haut en bas et les mots
  de gauche à droite.
- **Pourquoi** : CORD ne fournit pas de texte brut ; c'est la façon standard d'obtenir l'entrée
  d'un modèle texte.
- **À savoir** : le texte est **corrigé à la main** (OCR annoté), donc plus propre qu'un vrai OCR
  (ref 17). La reconstruction produit déjà des désordres réalistes : sur le 2ᵉ reçu, « PB1 52,815 »
  sort en deux lignes inversées, exactement le type de bruit étudié par Form Attacks (ref 18).

### Vérification 3 — Consommation de tokens du professeur
- **Quoi** : `scripts/mesurer_tokens_groq.py` envoie 10 reçus à gpt-oss-120b et relève
  `usage.total_tokens`, dont les tokens de raisonnement.
- **Pourquoi** : le quota gratuit est de 200 000 tokens par jour (ref 44) ; c'est ce chiffre qui
  fixe combien de reçus le professeur peut étiqueter par jour.
- **Résultat (06/12/2026, `reasoning_effort="low"`)** : 558 tokens par reçu en moyenne (375 à
  1 026), dont 60 à 231 tokens de raisonnement, **comptés dans `completion_tokens`** donc dans le
  quota. Soit environ 358 reçus par jour avec la consigne courte ; prévoir ~250 par jour avec la
  consigne définitive, plus longue. Latence : 0,6 à 1,9 s par reçu.
- **Erreur observée sur le reçu 9** : « 2 @20.000 40.000 » ; le professeur met `prix` = 20.000
  (prix unitaire) alors que CORD attend 40.000 (montant de la ligne). La consigne définitive doit
  définir chaque champ sans ambiguïté et prévoir `prix_unitaire`.
- **Autres constats** : `menu` est un dictionnaire quand le reçu n'a qu'un article ; certains reçus
  utilisent le **point** comme séparateur des milliers (« 40.000 ») ; `unitprice` garde le « @ ».
- **À savoir** : les quotas Groq sont comptés par modèle ; la démo de ledger-agent utilise
  gpt-oss-20b, elle n'est donc pas touchée.
