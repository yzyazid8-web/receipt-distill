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

### Vérification 2 — Structure réelle de CORD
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

## J2 — Données

### Extraction locale de CORD
- **Quoi** : `uv run poe extraire-cord` écrit `data/cord/{train,validation,test}.jsonl` (identifiant,
  texte reconstruit, `gt_parse` brut, lignes annotées) et `manifeste.json`.
- **Pourquoi** : la lecture depuis le Hub télécharge aussi les images (~17 min) ; en local, tout se
  relit en une fraction de seconde.
- **Reproductibilité** : révision du jeu figée (`REVISION`) ; empreinte SHA-256 de chaque fichier
  dans le manifeste ; `data/` non versionné, régénérable.

### Exploration (`notebooks/eda_cord.py`, train et validation ; test non exploré)
- **Présence des champs (train)** : total 97 %, sous-total 66 %, espèces 65 %, rendu 63 %,
  taxe 44 %, **carte bancaire 15 %**, service 12 %, remise 8 %, paiement électronique 6 %.
  → **Décision** : ajouter `carte` et `paiement_electronique` au schéma (oubliés dans le plan).
  Les champs à moins de ~10 % (remise, service) restent dans le schéma mais ne sont pas des
  métriques principales : environ 6 à 13 reçus de test seulement (estimation d'après la validation).
- **Articles** : médiane 2, maximum 22 ; `menu` est une liste dans 57 % des reçus seulement ;
  sous-articles (`sub`) dans 15 % des reçus. → la normalisation produit toujours une liste.
- **Montants** : séparateur des milliers virgule (« 99,999 ») ou point (« 99.999 ») ; centimes
  dans les deux conventions (« 99,999.99 », « 99.999,99 ») ; préfixes (« Rp ») ; signe moins.
  → **Décision** : convertir tous les montants en entiers (roupies, sans centimes) avec une règle
  explicite pour les deux conventions.
- **Quantités** : surtout « 9 », mais aussi « 9x », « x9 », « 9 x » et des décimales (« 9.99 »,
  poids). → la quantité est un nombre décimal, pas un entier.
- **Cohérence de la vérité humaine (train)** : somme des articles = sous-total 90 % ;
  sous-total + ajouts = total 88 % ; espèces − total = rendu 96 %. Sur 51 écarts « articles ≠
  sous-total » : 19 remises par article, 6 prix TTC (somme = total), 26 autres.
  → **Décision** : le filtre arithmétique du professeur accepte ces conventions et sert de
  **signal** (journalisé), pas de rejet automatique strict ; sinon on rejetterait ~10 % de
  reçus corrects.
- **Valeurs présentes mot pour mot dans le texte** : 99 % → l'extraction est presque toujours
  possible ; le contrôle « valeur absente du texte » est un bon filtre anti-hallucination.
- **Longueur en tokens (tokenizer Qwen2.5)** : séquence complète (consigne ~150 + entrée + cible)
  médiane 324, 95ᵉ centile 601, 99ᵉ centile 930, maximum 1 186 ; 0,6 % au-delà de 1 024.
  → **Décision** : longueur maximale 1 024 à l'entraînement (les ~5 reçus plus longs sont
  écartés de l'entraînement, jamais de l'évaluation).
- **Train et validation** se ressemblent sur la présence des champs ; la validation a des reçus
  un peu plus courts (99ᵉ centile 559 contre 930 tokens).

### Schéma (`src/receipt_distill/schema.py`)
- **Deux niveaux** : `ExtractionBrute`, ce que le modèle produit (valeurs **recopiées** telles
  qu'écrites, en chaînes) ; `Recu`, la version normalisée (montants en roupies entières,
  quantités décimales), utilisée pour l'évaluation et l'API.
- **Pourquoi recopier** : 99 % des valeurs figurent mot pour mot dans le texte ; la conversion
  (point des milliers ou décimal) est faite par du code testé, pas par le modèle ; on peut
  mesurer l'exactitude sur la chaîne brute et sur la valeur.
- **Toutes les clés obligatoires**, `null` si absent, **ordre fixe** (grammaire de llama.cpp) ;
  `extra="forbid"` refuse toute clé inventée.
- **Champs** : articles (nom, quantité, prix unitaire, prix de la ligne, remise, sous-articles),
  sous-total, remise, service, taxe, autres frais, total, espèces, carte, paiement électronique,
  rendu. Écartés : compteurs d'articles, articles annulés (1 cas).
- **Remise par article ajoutée** en préparant la normalisation : 90 occurrences dans
  l'entraînement, et elle explique 19 écarts arithmétiques.
- Les descriptions des champs passent dans le JSON Schema, donc dans la consigne du professeur :
  `prix` y est défini comme le montant de la ligne (correction de l'erreur du reçu 9).

### Normalisation (`src/receipt_distill/donnees/normalisation.py`)
- `depuis_cord` : gt_parse → `ExtractionBrute` (renommage des clés, valeurs recopiées, première
  valeur gardée quand CORD donne une liste). `normaliser` : `ExtractionBrute` → `Recu`.
- **Règle des montants** : préfixes et signes retirés ; séparateur suivi de 1 ou 2 chiffres en
  fin = décimales (arrondies) ; séparateurs restants = milliers, groupes de 3 chiffres exigés,
  sinon `null` (forme ambiguë). Remise et rendu en valeur positive ; les autres montants gardent
  leur signe (un arrondi peut être négatif).
- **Quantités** : premier nombre trouvé, point ou virgule = séparateur décimal.
- **Rien ne plante** : toute valeur non convertible devient `null` et est journalisée.
- **Bilan sur train + validation (900 reçus)** : 832 sans aucune alerte ; 59 listes réduites à
  leur première valeur ; 9 centimes non nuls arrondis ; 19 valeurs illisibles, toutes de vraies
  anomalies d'annotation (« --- », « O », « Rp 57,0000 », « 30.273 200 », un nom de plat à la
  place d'une quantité).
- **Correction en cours de route** : la règle initiale ne reconnaissait que 2 décimales ;
  « 39,200.0 » était déclaré illisible. Étendue à 1 ou 2 décimales.

### Étiquetage par le professeur (`src/receipt_distill/professeur.py`, `uv run poe etiqueter`)
- **Consigne système fixe** : liste des clés dans l'ordre, définitions des champs (dont `prix` =
  montant de la ligne), règles (recopier tel quel, null si absent, ne rien inventer, vocabulaire
  indonésien), puis **un exemple complet** : `train-764` et sa vraie réponse. Ce reçu n'est
  jamais étiqueté (le professeur aurait la réponse sous les yeux).
- **Réglages** : `reasoning_effort="low"`, `temperature=0`.
- **Cache** : un fichier par reçu dans `data/professeur/<partie>/` (réponse brute, usage, durée,
  date, modèle, empreinte de la consigne, validité, erreur). Le script saute les reçus déjà faits
  avec la même consigne et refait ceux d'une ancienne version : il est relançable sans rien
  payer deux fois.
- **Quota** : pause calculée après chaque appel pour rester sous 8 000 tokens par minute ; attente
  et nouvel essai sur une limite par minute ; arrêt propre quand le quota du jour est atteint.
- **Réponses invalides** gardées avec leur erreur : le taux de réponses valides du professeur est
  une mesure en soi.

#### Mode strict abandonné, sous-ensemble de 400 reçus (décision B)
- **Mesure en mode strict** (`json_schema`) sur 2 reçus : 3 338 et 2 587 tokens, soit ~70 reçus
  par jour et 11 à 12 jours pour 800 reçus. Le schéma ajouté par Groq à chaque requête pèse à lui
  seul ~1 000 tokens.
- **Hypothèse du rapport non vérifiée** : aucun token en cache n'est signalé par Groq
  (`prompt_tokens_details: null`) ; la consigne est payée à chaque appel.
- **Décision** : mode JSON simple (`json_object`), la forme étant décrite dans la consigne et
  vérifiée par Pydantic au retour ; mesuré à 2 200 et 1 645 tokens sur les mêmes reçus (−35 %),
  soit ~100 reçus par jour.
- **400 reçus d'entraînement** tirés au hasard (graine 0, l'exemple exclu), soit ~4 jours. Le
  modèle principal s'entraîne sur les vraies étiquettes ; celles du professeur ne servent qu'à
  mesurer ses erreurs (±3 points environ sur 400 reçus) et à l'expérience « professeur contre
  vraies étiquettes », menée sur ce même sous-ensemble pour une comparaison à armes égales.
- **Effet secondaire assumé** : sans schéma imposé, le taux de réponses valides devient une vraie
  mesure au lieu d'un 100 % garanti.
- **JSON mal formé** : en mode `json_object`, Groq vérifie la syntaxe et refuse lui-même un JSON
  invalide (erreur 400, code `json_validate_failed`, texte généré dans `failed_generation`). Premier
  cas observé sur `train-133` (`"sous_articles[]` au lieu de `"sous_articles":[]`). Ce refus est
  enregistré comme réponse invalide, sans nouvel essai, pour que le taux d'échec du professeur
  reste mesuré honnêtement ; les tokens de ces appels ne sont pas rapportés par Groq.

### Générateur de reçus synthétiques

#### Vocabulaire (CORD train uniquement)
- Tout ce que le générateur tire vient de CORD train : 1 817 paires (nom, prix unitaire),
  libellés de chaque champ, styles de montant, formes de quantité, taux de présence. Un reçu de
  validation ou de test fait échouer la construction (aucune fuite vers l'évaluation).
- Prix unitaires inférieurs à 100 roupies écartés (erreurs d'annotation, ex. un article à 1).

#### Reçus propres
- **Dispositions des articles** mesurées sur 756 reçus : `Q N P` 50 %, `N / Q U P` 19 %,
  `N P` 15 %, `N Q P` 7 %, `N Q U P` 6 %, `Q N U P` 3 % ; une par reçu, comme le style des
  montants et la forme des quantités.
- **Texte et vérité écrits ensemble**, avec les mêmes chaînes : la vérité est juste par
  construction et chaque valeur figure telle quelle dans le texte.
- **Arithmétique cohérente** : prix = quantité x prix unitaire ; remise 5, 10 ou 20 % ;
  service 5 ou 10 % ; taxe PB1 10 % non arrondie ; arrondi final ; un seul moyen de paiement
  (espèces 65 %, aucun 15 %, carte 15 %, électronique 6 %), billets plausibles et rendu exact.
- **Ligne parasite** (`Total Item: 3`, 30 % des reçus) : hors schéma, le modèle apprend à
  l'ignorer.
- **Pas d'incohérences volontaires** (remises par article, prix TTC) : les 800 reçus réels les
  apportent.
- Un seul `random.Random(graine)` pour tout le lot : même graine, mêmes reçus.

### Bruit de type OCR

- **Pourquoi** : les textes de CORD ont été corrigés par des annotateurs, donc plus propres qu'un
  vrai OCR ; le bruit sert à entraîner la robustesse et à la mesurer (test bruité à J4).
- **Caractères** : confusions lettre-chiffre (O→0, S→5…), groupes de lettres (rn↔m…), caractère
  perdu ou doublé, espace en trop. Un dictionnaire de remplacement par reçu est appliqué au texte
  et aux noms de la vérité : la règle « recopie tel quel » reste vraie.
- **Montants et quantités jamais modifiés** : aucun mot contenant un chiffre n'est touché, ni
  aucun mot d'une valeur autre qu'un nom (`Rp`, `x`). Le bruit « sûr » sur les montants prévu au
  départ est abandonné (risque de désaccord texte / vérité pour un gain faible).
- **Structure** : coupure de ligne (jamais au milieu d'une valeur), fusion de lignes voisines,
  inversion de lignes voisines (jamais deux lignes du menu : l'ordre des articles est gardé).
- **Réglages par défaut** : 5 % des mots, 2 % par opération de structure ; sur CORD train,
  59 % des reçus sont modifiés (449 mots, 119 coupures, 121 fusions, 85 inversions pour 800
  reçus). Calibrage final sur la validation, jamais sur le test.
- **Trace** : chaque copie (`id` suffixé `-b`) garde ses remplacements et le nombre de chaque
  opération, pour mesurer la robustesse par type de bruit.
- **Limite** : bruit simulé, pas un vrai OCR.
- **Copies restées identiques écartées (décision A)** : avec les réglages par défaut, environ
  40 % des copies ne subissent aucun bruit ; les garder créerait des doublons des reçus propres.
  `uv run poe synthetique` écrit dans `data/synthetique/` : 800 reçus synthétiques, 479 copies
  synthétiques bruitées, 456 copies bruitées de CORD train, et un manifeste (graine, réglages,
  révision CORD, effectifs, copies écartées, SHA-256). Deux exécutions donnent des fichiers
  identiques. Le test bruité (`--test`) ne sera produit qu'à J4, pour l'évaluation seulement.

### Contrôle du synthétique (`notebooks/controle_synthetique.py`)
- **Fréquences des champs, nombre d'articles, dispositions, styles** : synthétique à moins de
  2,5 points du réel partout (ex. taxe 41,9 % contre 44,4 %, carte 13,4 % contre 15,1 %),
  écarts compatibles avec le hasard sur 800 reçus.
- **Cohérence** : 100 % sur le total et le rendu (réel : 88 % et 96 %), écart voulu ;
  96,8 % sur « articles = sous-total », l'écart venant des sous-articles payants, que le
  contrôle ne compte pas.
- **Bruit** : environ un mot abîmé par copie gardée et 0,2 à 0,3 opération de structure ;
  remplacements réalistes (`TOTAL` → `T0TAL`, `CASH` → `CA5H`).
- **Longueur, constat à trancher avant l'entraînement** : mesurée sur la vraie cible
  (JSON de l'extraction brute, toutes les clés présentes), la séquence a une médiane de
  383 tokens et dépasse 1 024 tokens pour 1,9 % des reçus réels (3,5 % des copies bruitées) ;
  l'EDA, qui mesurait le `gt_parse` de CORD, sous-estimait la cible.

## J4 - Harnais d'évaluation

### Métriques de Donut vérifiées contre le code original
- TED-acc et F1 de Donut réécrits d'après le `JSONParseEvaluator` (distance d'arbres de
  Zhang-Shasha via `zss`, Levenshtein écrit à la main).
- **Vérification** : `uv run poe reference-donut` compare nos résultats à ceux du code original
  (`donut-python`, groupe de dépendances `reference` avec `torch` CPU, hors CI) sur 300 paires
  prédiction / vérité variées : écarts nuls (< 1e-9) sur chaque TED-acc et sur le F1 du jeu.
- `donut/__init__.py` importe le modèle, incompatible avec transformers 5 : on charge
  `donut/util.py` seul, qui contient l'évaluateur intact.
- **Limite** : ces scores partent du texte lu et corrigé, pas de l'image ; ils ne sont pas
  comparables à ceux publiés pour Donut.

### Format unique des prédictions et script d'évaluation
- Chaque système produit un JSONL `{id, reponse}` (réponse brute) ; `uv run poe evaluer`
  calcule tout et écrit `data/evaluations/<système>.json` (complet, réutilisable comme
  référence) et `.md` (lisible).
- Un reçu sans prédiction compte faux ; une prédiction pour un reçu inconnu est refusée. Le mode
  `--seulement-predits` (reçus sans prédiction écartés) sert aux essais partiels, jamais à un
  résultat, et le rapport le signale.
- Une réponse entourée de texte ou d'un bloc ```json est lue après nettoyage ; le taux de JSON
  lu sans nettoyage est rapporté à part.
- `--reference` ajoute la comparaison appariée (écarts avec IC par bootstrap, McNemar exact) ;
  les copies bruitées sont analysées par type de bruit d'après leur trace.

### Références avant entraînement (Kaggle)
- Script `kaggle/references/references.py`, envoyé par la CLI Kaggle (GPU T4, accès Internet) :
  il installe le paquet depuis GitHub (`main`) et lit CORD depuis le Hub à la révision figée.
- Élèves de base Qwen2.5-0.5B et 1.5B Instruct, avec exactement la consigne et les messages du
  professeur (`consigne_depuis`, `messages`, partagés) ; décodage glouton, fp16, lots de 8,
  1 536 tokens au plus ; validation et test au format unique.
- Mémorisation : moitié d'un reçu donnée en tokens (pas de re-tokenisation à la coupure), part de
  la suite reproduite mot pour mot ; témoin : 100 reçus synthétiques jamais vus.
- Constat pour J5 : avec l'exemple complet, le prompt fait environ 1 000 tokens ; l'élève
  fine-tuné aura besoin d'une consigne courte.

## J5 - Données d'entraînement

### Décisions prises avant de coder
- **Étiquettes du réel** : celles du professeur, filtrées, pour le modèle livré (distillation) ;
  ablation à nombre de reçus égal avec l'annotation de référence de CORD, pour mesurer le coût
  des erreurs du professeur.
- **Composition** : environ moitié réel, moitié synthétique. Les copies bruitées du réel sont
  refaites à partir des reçus du professeur (les copies déjà produites portent la référence).
- **Consigne de l'élève** : courte, sans exemple, identique à l'entraînement et en production.
- **Format de sortie** : JSON compact, clés à null omises (un tiers de tokens générés en moins
  à la médiane : 107 contre 159).
- **Longueur** : 1 024 tokens au plus ; les exemples plus longs sont écartés, jamais tronqués
  (une cible tronquée apprendrait à couper le JSON). Le test reste évalué en entier.
- **Bruit** : réglages par défaut, non calibrés ; la validation est corrigée à la main comme le
  reste de CORD, il n'y a pas de vrai OCR à imiter.

### Filtrage des étiquettes du professeur (`src/receipt_distill/donnees/filtrage.py`)
- Une étiquette est écartée si elle est invalide, ou si l'une de ses valeurs est introuvable
  dans le texte du reçu, blancs ignorés (un nom peut s'étaler sur deux lignes).
- Pas de filtre sur la cohérence arithmétique : seuls 88 % des vrais reçus sont cohérents, il
  écarterait des reçus difficiles mais justes.
- Résultat sur les 400 étiquettes de train : 390 gardées ; 4 invalides, 5 quantités « 1 »
  inventées alors que le reçu n'en imprime pas, 1 prix halluciné.

### Copies bruitées des reçus du professeur (`bruiter_etiquette`, `etiquettes_bruitees`)
- Le bruit existant est réutilisé tel quel : l'étiquette est convertie en vérité au format CORD
  (`vers_cord`), puis les remplacements de mots tirés pour le texte sont appliqués aux noms de
  l'étiquette (`renommer`). Montants et quantités ne changent jamais.
- Filet de sécurité : une copie est écartée si une valeur de l'étiquette ne figure plus dans le
  texte bruité (cas d'un nom sur deux lignes séparées par une inversion).
- Essai sur les 390 étiquettes gardées : 229 copies, 160 restées identiques (écartées),
  1 perdue (`train-194`, nom sur deux lignes séparées par une inversion). Les chiffres
  définitifs, avec leur graine, seront dans le manifeste du jeu d'entraînement.

### Consigne et format de l'élève (`src/receipt_distill/eleve.py`)
- Consigne courte, sans exemple : 126 tokens (contre environ 1 000 pour le professeur). Elle
  nomme les clés dans l'ordre du schéma et demande d'omettre les informations absentes.
- Réponse : JSON compact sans les clés à null ni les listes de sous-articles vides
  (`exclude_defaults`). Sur les 390 étiquettes gardées : cible médiane de 99 tokens ; avec la
  consigne et le chat template de Qwen, séquence médiane de 315 tokens, une seule
  au-delà de 1 024.
- Schéma : toutes les clés sauf `articles` ont une valeur par défaut (null, ou liste vide pour
  les sous-articles). Une clé absente se lit donc comme null, pour tous les systèmes évalués.
  La consigne du professeur et son empreinte ne changent pas.
- Effet sur les références : seul l'élève de base 0.5B change (il omettait des clés) ; sur
  test, JSON valide 77 % → 84 %, total correct 66 % → 72 %. Professeur et 1.5B inchangés.
- `schema_strict` (mode strict de Groq, gardé pour comparaison, non utilisé) exigerait toutes
  les clés : il ne fonctionnerait plus tel quel avec ce schéma.

### Construction du jeu d'entraînement (`uv run poe entrainement-donnees`)
- Format : JSONL `{id, source, texte, cible}`, la cible étant déjà le JSON compact de l'élève ;
  le chat template est appliqué sur Kaggle.
- Séquences de plus de 1 024 tokens écartées dans le script d'entraînement, qui tokenise de
  toute façon (environ 1 exemple sur 1 259) ; le script local reste sans `transformers`.
- Synthétique : 400 reçus propres tirés au hasard, copies bruitées prises parmi les 400 autres
  (800 reçus synthétiques différents vus au lieu de 400 vus deux fois).
- Ablation : mêmes textes dans les deux variantes, seules les cibles du réel changent. Une copie
  bruitée n'est gardée que si les deux étiquettes restent lisibles dans le texte. Pour la
  référence, on compare au texte d'origine : 24 annotations de CORD ne sont déjà pas
  recopiables telles quelles (nom en morceaux non contigus), ce n'est pas le bruit qui les perd.
- Construction (graine 0), avant décontamination : 1 259 exemples par variante, 390 réels,
  242 réels bruités (147 copies identiques écartées, 1 non appariée), 400 synthétiques,
  227 synthétiques bruités. Validation : 100 reçus CORD, cible de référence. Deux exécutions
  donnent des fichiers identiques ; le manifeste garde graine, réglages, révision de CORD,
  empreintes des deux consignes, bilans et SHA-256.

### Décontamination : CORD contient des doublons entre ses parties
- Constat : des reçus de validation et de test se retrouvent dans CORD train, parfois à
  l'identique (texte et annotation), parfois relus avec de petites erreurs d'OCR
  (`REDBEAN BRE/D` / `REDBEAN BREAD`), parfois même commande payée autrement. Sans retrait,
  une partie du test mesurerait la mémoire de l'élève entraîné plutôt que l'extraction.
- Critère « même commande » : mêmes montants (total et prix des articles, chiffres seuls)
  et noms d'articles similaires à 90 % au moins (`difflib`, au caractère). On compare la
  réponse attendue plutôt que le texte : les n-grammes de mots échouent sur des reçus de
  20 mots en médiane (une erreur d'OCR casse plusieurs n-grammes), la similarité du texte
  seule confond doublon et « même boutique, autre article au même prix ».
- Résultat : 34 reçus évalués sur 200 (17 en validation, 17 en test) ont un jumeau dans le
  jeu ; on retire de l'entraînement leurs 41 reçus d'origine et leurs copies bruitées, soit
  58 exemples (36 réels, 17 réels bruités, 4 synthétiques, 1 synthétique bruité). Le
  générateur synthétique avait recréé par hasard quelques reçus d'une ligne.
- On retire de l'entraînement, pas de l'évaluation : validation et test restent identiques,
  donc toutes les références déjà mesurées (professeur, élèves de base) restent comparables.
  Les deux variantes perdent les mêmes exemples, l'ablation garde les mêmes textes.
- Jeu final : 1 201 exemples par variante, 354 réels, 225 réels bruités, 396 synthétiques,
  226 synthétiques bruités (48 % de réel). Les 80 paires sont dans le manifeste.

## J6 - Fine-tuning LoRA

### Décisions
- **Adapter** : rank 16, alpha 32 (scale 2), dropout 0,05, toutes les couches linéaires
  (q, k, v, o, gate, up, down), soit 196 couches et 18,46 M paramètres entraînables (1,18 %
  de Qwen2.5-1.5B). A en Kaiming uniforme, B à zéro : le modèle part exactement de la base.
- **Précision (T4, pas de bf16)** : base gelée en fp16, A et B en fp32 (le GradScaler refuse
  de dé-scaler des gradients fp16, et les petites mises à jour ne se perdent pas dans
  l'arrondi), autocast fp16 et GradScaler. Gradient checkpointing désactivé par défaut, en
  option si la mémoire manque.
- **Séquences** : chat template Qwen (system, user, assistant), labels à -100 sauf sur
  `cible + <|im_end|>`, séquences de plus de 1 024 tokens exclues. Les logits ne sont
  calculés que sur les positions étiquetées : avec un vocabulaire de 152 000 tokens, ce sont
  eux qui coûtent le plus de mémoire.
- **Optimisation** : AdamW, weight decay 0, gradient clipping 1,0 ; learning rate de pic
  2e-4, warmup 5 %, puis cosinus jusqu'à 0 ; micro-batch 2 × accumulation 8 (batch
  effectif 16 ; voir l'incident mémoire plus bas), padding au plus long du batch ; 3 epochs ; seed 0.
- **Sélection** : loss de validation tous les 25 steps (diagnostic) ; à chaque fin d'epoch,
  génération sur les 100 reçus de validation, et le meilleur checkpoint est celui de la
  meilleure F1 Donut, pas de la meilleure loss. Seul l'adapter est sauvegardé.
- **Runs** : un run d'essai de 20 steps, un sweep du learning rate (1e-4, 2e-4, 4e-4) en
  runs complets sur la variante distillation, puis l'ablation référence avec le learning
  rate retenu.
- **Traçabilité** : révision exacte de Qwen, SHA-256 des données, config et commit du code
  dans le journal du run.

### LoRA codé à la main (`src/receipt_distill/lora.py`)
- `LoRALinear` enveloppe une couche gelée : `W x + scale · B (A dropout(x))`, A et B castés
  dans le type de l'entrée, donc compatible fp32 (tests sur CPU) et autocast fp16 (Kaggle).
- `injecter` gèle tout le modèle puis remplace les couches ciblées ; `fusionner` remplace
  chaque couche LoRA par une couche simple de poids `W + scale · B A` (calculé en fp32),
  pour la conversion GGUF ; `sauvegarder` et `charger` ne manipulent que l'adapter.
- torch vient d'un groupe `torch` par défaut, depuis l'index CPU de PyTorch (celui de PyPI
  tire les bibliothèques CUDA sous Linux) ; il n'est pas dans les dépendances du paquet,
  pour ne pas toucher au torch CUDA déjà installé sur Kaggle.

### Séquences et loss (`src/receipt_distill/sequences.py`)
- Prompt = chat template avec `add_generation_prompt=True`, exactement comme à l'inférence ;
  réponse = `cible + <|im_end|>`, tokenisée à part. Vérifié sur les 1 201 exemples : prompt
  et réponse tokenisés séparément donnent les mêmes tokens que la conversation complète
  (au `\n` final près, que le modèle n'a pas à apprendre).
- Labels à -100 sur tout le prompt. Padding à droite avec `<|endoftext|>`, labels à -100 et
  attention_mask à 0 sur le padding ; batches mélangés par un `random.Random` à seed fixe.
- Loss : seuls les états cachés qui prédisent un token étiqueté passent par `lm_head`. La
  fonction renvoie une somme et un nombre de tokens : avec l'accumulation, on divise par le
  total du batch effectif, pour que chaque token de réponse pèse pareil. Vérifié égal à la
  loss de transformers sur un petit Qwen2 aléatoire.
- Le test sur le vrai tokenizer Qwen tourne en local (groupe explo, tokenizer en cache) ; en
  CI, un faux tokenizer caractère par caractère couvre la même logique.

### Journal du run (`src/receipt_distill/journal.py`)
- Contrat entre le script Kaggle et le notebook des courbes : un événement par ligne JSON,
  validé par pydantic (champs obligatoires, aucun champ inconnu), écrit à la suite et vidé
  à chaque ligne pour survivre à un run coupé.
- Cinq types : `debut` (config, modèle et révision, SHA-256 des données, commit du code,
  exemples exclus, GPU), `pas` (loss, learning rate, norme du gradient avant clipping, scale
  du GradScaler, step sauté, tokens/s, mémoire max), `eval` (loss de validation), `epoque`
  (métriques de la tâche par génération, meilleur checkpoint), `fin`.
- Les valeurs infinies et NaN sont conservées (`Infinity`, `NaN`) : un gradient infini est
  justement ce qu'on cherche à voir en fp16.

### Génération, schedule et script Kaggle
- `generation.py` : décodage greedy par batches de longueurs voisines, padding à gauche,
  arrêt à `<|im_end|>`, même prompt qu'à l'entraînement. Testé : la génération par batches
  donne exactement les sorties de la génération un par un (petit Qwen2 aléatoire).
- `optimisation.py` : facteur du learning rate (warmup linéaire puis cosinus jusqu'à 0) et
  nombre de steps par epoch (1 191 séquences, micro-batch 2, accumulation 8 : 75 steps).
- `kaggle/entrainement/entrainement.py` : une constante `PHASE` choisit les runs (`essai` :
  20 steps et génération sur 16 reçus ; `sweep` : 1e-4, 2e-4, 4e-4 à la suite dans la même
  session ; `ablation` : variante référence au learning rate retenu). Chaque run recharge le
  modèle de base, à la révision `989aa79…` du Hub. Les métriques de fin d'epoch sont celles
  du harnais (`evaluer_systeme`, `agreger`), sur CORD validation lu depuis le Hub.
- La loss d'un step est la somme sur ses 4 micro-batches divisée par le nombre total de
  tokens de réponse : chaque token pèse pareil. Le clipping se fait après `unscale_`, sur
  les vrais gradients ; un step sauté se lit à la baisse du scale du GradScaler.
- Essai local avant tout envoi : la même boucle sur CPU, avec un Qwen2 minuscule aléatoire,
  le vrai tokenizer et les vraies données (4 steps). Loss de départ 11,88, proche de
  ln(151 665) = 11,93 attendu pour un modèle aléatoire ; journal relu et validé, adapter
  rechargé. Le script choisit donc `cuda` ou `cpu` et n'installe le paquet que sur Kaggle.
- `notebooks/courbes_entrainement.py` lit les journaux de `data/kaggle/entrainement/<run>/` :
  loss d'entraînement et de validation, learning rate, norme du gradient et seuil de
  clipping, scale du GradScaler et steps sautés, débit et mémoire, métriques par epoch,
  comparaison des runs.

### Incident : manque de mémoire au premier run d'essai
- Avec un micro-batch de 4, le run d'essai s'est arrêté avant le 10ᵉ step : `CUDA out of
  memory`, 13,7 Go alloués sur les 14,6 Go du T4. Les activations gardées pour le backward
  (séquences jusqu'à 1 024 tokens, copies d'entrée du dropout LoRA dans 7 couches par bloc)
  dépassent largement les poids (3,1 Go) et l'état d'AdamW (0,3 Go).
- Correctif : micro-batch 2 × accumulation 8. Le batch effectif reste de 16 et la loss reste
  normalisée par le total de tokens de réponse : les mises à jour sont les mêmes, le pic
  d'activations est divisé par deux. Préféré au gradient checkpointing (environ 30 % plus
  lent), qui reste en option.
- Sonde mémoire au début de chaque run : forward/backward sur le micro-batch des séquences
  les plus longues, pic inscrit dans le journal (`memoire_pire_cas`). Un manque de mémoire
  apparaît dès la première minute, pas au milieu d'un sweep. Ajout de
  `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` contre la fragmentation.
- Deuxième essai (micro-batch 2) : la sonde a échoué dès la première minute, 14,2 Go alloués
  au backward. Les activations du MLP (dimension intermédiaire 8 960, plus les copies du
  dropout LoRA : environ 250 Mo par couche, 28 couches) et surtout les logits : les reçus
  synthétiques les plus longs ont une réponse de près de 1 000 tokens, donc environ 2 000
  positions × 151 936 tokens de vocabulaire, en fp16 puis fp32, plus leur gradient.
- Correctif : gradient checkpointing activé (chaque couche ne garde que son entrée et
  recalcule le reste au backward ; les masques de dropout sont identiques, PyTorch restaure
  l'état aléatoire) et loss calculée par morceaux de 1 024 positions, chacun en checkpoint
  (`perte(..., morceau=1024)`) : un seul morceau de logits en mémoire à la fois. Testé :
  même valeur et mêmes gradients qu'en un seul bloc.

### Run d'essai (20 steps, génération sur 16 reçus de validation)
- Sonde : 5,24 Go au pire cas ; 4,89 Go au plus pendant l'entraînement (sur 14,6 Go).
- 830 à 1 110 tokens/s, soit environ 8 min par epoch et 30 à 35 min par run complet.
- Scale du GradScaler stable à 65 536, aucun step sauté ; norme du gradient 0,28 à 0,39,
  sous le seuil de clipping.
- Loss 0,128 → 0,068 (entraînement), 0,087 → 0,079 (validation).
- Après 20 steps seulement : 15 JSON valides sur 16, total correct 87,5 %, F1 Donut 74,4 %
  (élève de base sur toute la validation : 55,3 %). Le JSON invalide contient une clé
  inventée (`discount`) : la grammaire du J8 l'empêchera au service.

### Sweep du learning rate (variante distillation, 3 epochs, 100 reçus de validation)
| Learning rate | F1 Donut (meilleure epoch) | Total correct | Reçu correct | Loss de validation min. |
|---|---|---|---|---|
| 1e-4 | 82,1 % (e3) | 95 % | 47 % | 0,053 (step 75) |
| 2e-4 | **84,5 %** (e2) | 97 % | 50 % | 0,048 (step 75) |
| 4e-4 | 84,1 % (e3) | 97 % | 54 % | 0,044 (step 75) |

- Les trois runs sont stables : aucun step sauté, scale du GradScaler constant, norme du gradient
  au plus 0,51, 4,9 Go de mémoire, environ 1 030 tokens/s, 24 min par run.
- La loss de validation atteint son minimum en fin d'epoch 1 puis remonte légèrement, alors que
  les métriques de génération continuent de progresser ou se stabilisent : la sélection du
  checkpoint sur la F1 Donut, et non sur la loss, est justifiée.
- 1e-4 est nettement en dessous. Entre 2e-4 et 4e-4, l'écart (0,3 point sur 100 reçus) est
  dans le bruit. On retient **2e-4**, la valeur prévue au départ et la meilleure F1 Donut.

### Convention des quantités et F1 Donut
- CORD recopie la quantité telle qu'imprimée (`1 x`, `x1`, `1X`) ; le professeur n'en garde que
  le nombre (`1`), et ajoute parfois `1` là où CORD n'a rien. La F1 de Donut, calculée sur les
  chaînes brutes, compte cette différence de convention comme une erreur.
- Effet mesuré (F1 Donut brute → quantités ramenées à leur nombre des deux côtés) :

| Système | Brute | Quantités normalisées |
|---|---|---|
| Professeur, test | 81,2 % | 84,1 % |
| Élève distillation 2e-4, epoch 2, validation | 84,5 % | 86,7 % |
| Cibles du professeur contre CORD (354 reçus réels du train) | 82,5 % | 85,8 % |

- La convention coûte 2 à 3 points ; elle ne change pas le classement du sweep. Même
  normalisées, les cibles du professeur ne s'accordent avec CORD qu'à 85,8 % (noms, champs
  ajoutés ou omis) : c'est le plafond de la variante distillation mesurée contre CORD, et
  l'élève l'atteint.
- La variante référence apprend la convention de CORD : elle part avec 2 à 3 points d'avance
  mécanique sur la F1 brute. L'ablation se lit donc aussi sur la F1 à quantités normalisées et
  sur les métriques structurées.
- Décisions : la F1 Donut brute reste la métrique officielle (définition de Donut) et sert à
  choisir le checkpoint ; `f1_donut_quantites` est ajoutée comme métrique secondaire dans
  tous les rapports ; les cibles du professeur ne sont pas modifiées (une quantité en nombre
  est plus utile à l'usage que la chaîne recopiée).

### Évaluation finale sur le test
- Le test n'est évalué qu'une fois, après que tous les choix ont été figés sur la validation
  (learning rate, checkpoint, variantes, prompt, réglages de génération).
- Systèmes : élève de base (Qwen2.5-1.5B sans LoRA), professeur (gpt-oss-120b), élève
  distillation et élève référence (meilleur checkpoint de chacun, learning rate 2e-4), sur les
  100 reçus du test CORD ; F1 Donut brute et à quantités normalisées, IC bootstrap à 95 %,
  écarts appariés et McNemar.
- Test bruité (`poe synthetique --test`, graine 0) : 55 reçus (45 copies identiques à
  l'original écartées). Évalué pour le professeur et les deux élèves entraînés.
- Génération sur Kaggle (phase `evaluation`, sans entraînement) : Dataset
  `receipt-distill-evaluation` avec les deux adapters, `test.jsonl` et `cord_test_bruite.jsonl`
  (copies exactes des fichiers locaux, évalués ensuite en local par `poe evaluer`).

### Ablation : distillation contre référence (validation, learning rate 2e-4, mêmes textes)
Seules les cibles diffèrent : réponses du professeur (distillation) ou annotations CORD
(référence). Meilleur checkpoint de chacun (epoch 2 et epoch 3), IC bootstrap appariés à 95 %.

| Métrique | Distillation | Référence | Écart (IC 95 %) |
|---|---|---|---|
| F1 Donut brute | 84,5 % | 87,4 % | +2,9 [+0,7 ; +5,2] |
| F1 Donut, quantités normalisées | 86,7 % | 88,0 % | +1,3 [-0,5 ; +3,0] |
| Reçu entièrement correct | 50 % | 59 % | +9 [+1 ; +17], McNemar p = 0,049 |
| Total correct | 97 % | 95 % | -2 [-5 ; 0] |
| F1 champs | 93,7 % | 96,2 % | +2,5 [0,0 ; +5,5] |
| TED acc | 92,0 % | 93,1 % | +1,1 [-0,3 ; +2,4] |

- La référence est meilleure contre CORD, ce qui est attendu : elle apprend la convention
  d'annotation de l'évaluateur. Une fois les quantités normalisées, l'écart de F1 Donut
  n'est plus significatif ; il reste un écart sur les reçus entièrement corrects.
- La distillation atteint 98,5 % de la F1 à quantités normalisées de la référence sans
  aucune annotation humaine pour cible : c'est l'argument du projet, à présenter avec ces chiffres.
- La loss de validation, calculée sur les cibles CORD, favorise mécaniquement la référence :
  elle ne sert pas à comparer les variantes.
- La référence progresse encore à l'epoch 3, la distillation plafonne dès l'epoch 2. Le
  protocole (3 epochs pour les deux) n'est pas modifié après coup.

### Résultats finaux sur le test (évalué une seule fois)
100 reçus du test CORD ; IC bootstrap à 95 % entre crochets.

| Métrique | Élève de base | Professeur | Élève distillé | Élève référence |
|---|---|---|---|---|
| F1 Donut | 54,4 % | 81,2 % | 84,9 % [80,3 ; 89,0] | 89,2 % |
| F1 Donut, quantités normalisées | 56,4 % | 84,1 % | 87,3 % | 89,5 % |
| TED acc | 63,8 % | 82,1 % | 91,0 % | 91,3 % |
| Reçu entièrement correct | 5 % | 37 % | 49 % | 55 % |
| Total correct | 77 % | 88 % | 95 % | 94 % |
| F1 champs | 76,9 % | 90,2 % | 94,4 % | 93,3 % |
| JSON valide | 100 % | 97 % | 99 % | 99 % |

- Élève distillé contre élève de base : +30,5 points de F1 Donut [+25,5 ; +35,7].
- Élève distillé contre professeur : +12 points de reçus corrects [+3 ; +21], McNemar
  p = 0,023 ; +7 points sur le total [+1 ; +14] ; +3,6 points de F1 Donut [-0,2 ; +7,3].
  L'élève de 1,5 milliard de paramètres fait au moins aussi bien que le professeur.
- Élève référence contre élève distillé : +4,3 points de F1 Donut brute [+1,1 ; +8,0], mais
  +2,3 [-0,6 ; +5,6] une fois les quantités normalisées, +6 points de reçus corrects
  (p = 0,24), -1 point sur le total : écarts non significatifs hors convention d'annotation.
- Composition des cibles de la variante distillation : réponses du professeur sur les 579
  exemples réels (bruités ou non), vérité du générateur sur les 622 exemples synthétiques
  (identiques dans les deux variantes). Aucune annotation humaine pour cible. Le dépassement du
  professeur vient vraisemblablement de là (structure apprise sur une vérité exacte, comme le
  prix unitaire : F1 86,7 % contre 69,9 %) et de la régularité de l'élève (format constant).

### Test bruité (55 reçus, erreurs d'OCR simulées)
| Métrique | Professeur | Élève distillé | Élève référence |
|---|---|---|---|
| F1 Donut | 75,2 % | 78,4 % | 84,6 % |
| Reçu entièrement correct | 24 % | 35 % | 49 % |
| Total correct | 87 % | 91 % | 93 % |
| JSON valide | 93 % | 98 % | 96 % |

- L'élève distillé perd 6,5 points de F1 Donut entre le test et le test bruité, comme le
  professeur (6,0). Les fusions de lignes et les inversions sont les bruits les plus coûteux
  (F1 Donut 66 % et 74 %, contre 78 % pour les mots altérés), sur de petits effectifs.
- Sur ce jeu, la référence devance nettement l'élève distillé (+6,2 points de F1 Donut,
  +14,5 points de reçus corrects, p = 0,02) : l'écart s'y creuse, à signaler.

## J8 : fusion, GGUF, quantification, décodage contraint

### Décisions
- Fusion, conversion, quantification et matrice de qualité sur Kaggle (llama.cpp compilé avec
  CUDA, tag `b12977` fixé) ; latence mesurée en local sur CPU (binaire officiel du même tag).
- Fusion W + (alpha/r) B A en fp16, contrôlée : écart maximal des logits du premier token et
  réponses greedy identiques avant et après, sur 3 reçus témoins.
- GGUF F16 (référence), Q8_0, Q4_K_M avec imatrix calculée sur 200 exemples d'entraînement
  (prompt et réponse), jamais sur la validation ni le test.
- Le serveur reçoit les tokens du prompt calculés par `prompt()` : mêmes tokens qu'à
  l'entraînement, le chat template du GGUF n'est pas utilisé. Greedy, arrêt sur `<|im_end|>`.
- Décodage contraint : `contrainte.schema_reponse()` décrit exactement les cibles (JSON compact,
  ordre des clés du schéma Pydantic, clés vides omises, chaînes, aucune clé inconnue) ;
  llama.cpp le convertit en GBNF. Les 2 502 cibles (distillation, référence, validation) sont
  conformes (test) ; 99 % des réponses de l'élève sur la validation le sont déjà sans contrainte.
- Matrice {F16, Q8_0, Q4_K_M} x {libre, contraint} sur la validation. Règle fixée avant les
  résultats : Q8_0 par défaut ; Q4_K_M retenu si sa perte face à F16 est d'au plus 1 point de
  F1 Donut et 2 points de total correct ; contrainte activée si elle ne baisse pas la F1 Donut.
- La configuration retenue est passée une seule fois sur le test (phase `controle`) : contrôle
  de la version servie, pas une sélection.

### Incident : premier run arrêté à la configuration de llama.cpp
- CMake ne trouve pas `libcuda.so` (bibliothèque du pilote) sur l'image Kaggle : la cible
  `CUDA::cuda_driver` manque. Option `GGML_CUDA_NO_VMM=ON` : llama.cpp se passe du pilote au link
  et alloue la mémoire du GPU par le chemin classique ; les calculs ne changent pas.
- `json_schema_to_grammar.py` n'existe plus dans llama.cpp : la grammaire GBNF est lue dans la
  réponse du serveur, c'est donc exactement celle qui a contraint la génération.
- imatrix avec `--parse-special` : sans cette option, `<|im_start|>` et `<|im_end|>` seraient
  découpés en texte ordinaire, et la calibration ne verrait pas les vrais tokens du prompt.
- Un seul slot sur le serveur (`-np 1`) : tout le contexte va à la requête en cours.

### Incident : pénalité de répétition héritée de Qwen
- Premier passage de la matrice : F1 Donut 79,8 % en F16 sur la validation, contre 84,5 % avec
  Hugging Face et les mêmes poids. La quantification n'est pas en cause.
- Cause : le `generation_config` de Qwen contient `repetition_penalty: 1.1`. La conversion le
  copie dans le GGUF et `llama-server` l'applique, même en greedy. `modele.generate()` l'applique
  aussi : `do_sample=False` ne la désactive pas. Les deux n'ont pas la même portée (64 derniers
  tokens pour llama.cpp, prompt entier et réponse pour Hugging Face), d'où l'écart.
- Conséquence : **toutes les évaluations de l'élève ci-dessus (base, sweep, ablation, test, test
  bruité) ont été générées avec cette pénalité**, inadaptée à une tâche de recopie. Celles du
  professeur (API) ne sont pas concernées. L'entraînement et les adapters non plus, mais le choix
  du learning rate et de l'epoch s'est fait sur des générations pénalisées.
- Correction : pénalité neutre explicite (1.0) dans `generer()` et dans les requêtes au serveur,
  `generation_config` neutralisé avant la conversion, test de non-régression.
- Contrôle ajouté : le modèle fusionné est évalué avec Hugging Face dans le même run que le GGUF
  F16. La règle de décision n'est appliquée que si les deux concordent.

### Matrice de quantification (validation, sans pénalité)
| | Hugging Face | F16 | Q8_0 | Q4_K_M |
|---|---|---|---|---|
| Taille | | 3,1 Go | 1,64 Go | 0,98 Go |
| F1 Donut, libre | 84,6 % | 84,5 % | 84,4 % | 83,8 % |
| F1 Donut, contraint | | 84,6 % | 84,4 % | 83,9 % |
| Total correct, contraint | 96 % (libre) | 96 % | 97 % | 95 % |
| Reçu correct, contraint | 49 % (libre) | 47 % | 47 % | 41 % |

- Hugging Face et F16 concordent : la conversion est fidèle, la règle fixée à l'avance s'applique.
- Décodage contraint activé : F1 Donut jamais en baisse, 100 % de réponses conformes au schéma.
- **Q4_K_M retenu** : -0,7 point de F1 Donut et -1 point de total correct face au F16, dans les
  limites fixées. Il perd aussi 6 points de reçus entièrement corrects, métrique absente de la
  règle : la règle n'est pas changée après coup, la perte est publiée.
- Effet de la pénalité de Qwen sur l'élève distillé (validation, Hugging Face) : négligeable
  (F1 Donut 84,5 % avec, 84,6 % sans ; reçus corrects 50 % et 49 %). Elle pesait surtout dans
  llama.cpp.

### Reprise des évaluations sans pénalité
- Test et test bruité régénérés pour les élèves distillé et référence, références avant
  entraînement (élèves de base, mémorisation) régénérées avec la même correction. Aucun réglage
  n'est choisi sur ces résultats ; les deux séries de scores sont conservées.
- Contrôle du modèle servi (Q4_K_M contraint, test, une seule fois) fait en local sur CPU avec le
  GGUF et le binaire officiels (`scripts/mesurer_service.py`), plutôt que sur un GGUF reconstruit
  sur Kaggle : c'est le fichier et le moteur de la production.

### Résultats finaux sans pénalité de répétition (test, remplacent la première série)
100 reçus du test CORD ; entre parenthèses, la première série, générée avec la pénalité de Qwen.

| Métrique | Élève de base | Professeur | Élève distillé | Élève référence |
|---|---|---|---|---|
| F1 Donut | 49,6 % (54,4) | 81,2 % | 85,6 % (84,9) | 90,4 % (89,2) |
| F1 Donut, quantités normalisées | 51,7 % (56,4) | 84,1 % | 88,0 % (87,3) | 90,7 % (89,5) |
| TED acc | 61,7 % (63,8) | 82,1 % | 90,7 % (91,0) | 91,4 % (91,3) |
| Reçu entièrement correct | 2 % (5) | 37 % | 49 % (49) | 59 % (55) |
| Total correct | 89 % (77) | 88 % | 94 % (95) | 94 % (94) |
| F1 champs | 68,4 % (76,9) | 90,2 % | 93,6 % (94,4) | 93,9 % (93,3) |
| JSON valide | 98 % (100) | 97 % | 99 % (99) | 98 % (99) |

- Élève distillé contre professeur : +4,4 points de F1 Donut [+0,6 ; +7,9], +12 points de reçus
  corrects [+3 ; +21], McNemar p = 0,023 ; +6 points sur le total [0 ; +12], p = 0,11.
- Élève référence contre élève distillé : +4,8 points de F1 Donut [+1,8 ; +7,7], +2,8 à quantités
  normalisées [+0,1 ; +5,4], +10 points de reçus corrects [+2 ; +18], p = 0,031 ; total identique.
  **L'écart est désormais significatif, y compris hors convention des quantités** : la
  conclusion de la première série (« non significatif ») est corrigée.
- Élève de base : la pénalité améliorait sa F1 Donut (elle limite ses répétitions) mais abîmait
  son total. Son total correct atteint 89 % sans entraînement : l'apport de la distillation
  est dans la structure (articles, champs), pas dans la lecture du total.
- Test bruité (55 reçus) : F1 Donut 78,9 % pour le distillé (78,4) et 85,4 % pour la référence
  (84,6) ; reçus corrects 38 % et 53 %. Le distillé dépasse le professeur sur les reçus corrects
  (+14,5 points, p = 0,039), la référence dépasse le distillé d'autant (p = 0,039).
- Mémorisation sans pénalité : 5,3 % de la suite reproduite sur CORD test, contre 6,4 % sur des
  reçus synthétiques jamais vus ; aucun reçu de CORD à moitié reproduit. Pas de signe de
  contamination, conclusion inchangée.

### Contrôle du modèle servi : Q4_K_M ajoute des sous-totaux
- Q4_K_M contraint, 100 reçus du test en local sur CPU : F1 Donut 84,3 %, total correct 93 %,
  JSON valide 100 %, mais reçus entièrement corrects **38 %**, contre 49 % avec Hugging Face.
- Cause principale : il ajoute un `sous_total` à des reçus qui n'en ont pas, le plus souvent en
  recopiant le total (13 ajouts face à l'élève non quantifié ; sous-total correct 77 % contre
  87 %). Écart sur les reçus corrects : -11 points [-18 ; -5], McNemar p = 0,003.
- Le défaut était visible sur la validation : 10 sous-totaux ajoutés par rapport au F16, tous
  absents de CORD ; aucun avec Q8_0. La règle fixée (F1 Donut et total) n'y est pas sensible.

### Version servie : Q8_0 avec grammaire
- **Q8_0 remplace Q4_K_M.** La décision est prise après avoir vu le test de Q4_K_M, mais elle
  repose sur la validation : Q8_0 y équivaut au F16 (reçus corrects 47 % et 47 %, F1 Donut
  -0,1 point) et n'ajoute aucun sous-total. La règle initiale ne couvrait pas ce défaut.
- Contrôle sur le test, en local sur CPU avec le GGUF et le binaire de la production :

| Test, 100 reçus | Professeur | Élève distillé (Hugging Face) | Q4_K_M | **Q8_0 (servi)** |
|---|---|---|---|---|
| F1 Donut | 81,2 % | 85,6 % | 84,3 % | **86,1 %** |
| Reçu entièrement correct | 37 % | 49 % | 38 % | **51 %** |
| Total correct | 88 % | 94 % | 93 % | **94 %** |
| Sous-total correct | 79 % | 87 % | 77 % | **90 %** |
| JSON valide | 97 % | 99 % | 100 % | **100 %** |

- Q8_0 contre professeur : +4,9 points de F1 Donut [+1,3 ; +8,3], +14 points de reçus corrects
  [+5 ; +23], McNemar p = 0,007 ; +6 points sur le total [0 ; +12], p = 0,11.
- Q8_0 contre l'élève non quantifié : aucun écart significatif, 90 réponses identiques sur 100.
- Latence sur i5-8365U, 4 threads, sans réutilisation de la consigne, 20 reçus de validation :
  médiane 14,9 s et p95 23,7 s pour Q8_0, 10,4 s et 14,2 s pour Q4_K_M. Le processeur a ralenti
  pendant la mesure de Q8_0. Sur les 100 reçus du test : médiane 17,7 s, p95 34,3 s.
- Le run de contrôle a été interrompu à 98 reçus (mémoire du PC insuffisante) puis repris pour les
  2 derniers (`--reprendre`) ; les temps des 98 premiers viennent du journal du serveur.
- Mémoire : environ 2 Go pour le serveur avec Q8_0, à prévoir pour le conteneur.

## J9 : service

### Décisions
- `llama-server` (moteur évalué au J8) derrière FastAPI ; une requête à la fois, file d'attente.
- Réutilisation de la consigne (`cache_prompt`) et réponse en flux.
- Contrôles arithmétiques : une réponse douteuse est **signalée**. Le recours au professeur n'est
  ajouté que s'il améliore les reçus signalés sur la validation : il est moins bon que l'élève
  sur le test (37 % de reçus corrects contre 51 %) et enverrait le reçu à un tiers.
- Image construite dans GitHub Actions ; 2 vCPU et 4 Go au maximum sur Azure.

### Client de llama-server
- Le prompt est envoyé en texte et découpé par `llama-server` : ni `transformers` ni `torch` dans
  l'image. Tokens identiques à ceux de l'entraînement sur les 1 000 reçus de CORD
  (`scripts/verifier_moteur.py`).
- Les balises spéciales présentes dans un reçu sont neutralisées (`<|` devient `< |`) : un texte ne
  peut pas fermer son tour et ajouter des instructions.
- Réutilisation de la consigne : 134 tokens sur environ 215 ne sont plus relus ; réponses
  identiques sur les 20 reçus de validation comparés. Premier morceau de réponse après 2,8 s
  (médiane). Mesure faite sur batterie : le gain total est à remesurer sur secteur.
- Les kernels Kaggle installent désormais le paquet depuis `main`.

### Contrôles arithmétiques
- Trois contrôles (`service/controles.py`) : totaux (sous-total, remise, frais, total), articles
  (somme des lignes contre sous-total ou total), paiement (versé moins rendu contre total).
- Règles affinées sur les annotations du train : taxe parfois incluse, arrondis (tolérance de 1 %,
  100 roupies au moins), `autres_frais` souvent égal à un sous-total intermédiaire. Il reste
  44 alertes sur les 800 annotations du train et 3 sur les 100 de la validation.
- Sur les réponses de Q8_0 à la validation (100 reçus, 53 faux dont 39 à montant faux) :

| Contrôle | Signalés | Dont faux | Dont montant faux |
|---|---|---|---|
| Totaux | 7 | 7 | 7 |
| Articles | 9 | 9 | 8 |
| Paiement | 5 | 5 | 5 |
| Au moins un | 17 | 17 | 16 |

- Lecture : une alerte est fiable, mais l'absence d'alerte ne garantit rien ; les contrôles voient
  16 des 39 reçus à montant faux. Les erreurs de nom ou de quantité leur échappent.
- Écartés, car sans erreur détectée sur la validation : quantité x prix unitaire, total absent,
  valeur introuvable dans le texte (aucune : l'élève recopie toujours un texte du reçu).

### Repli vers le professeur (validation, 17 reçus signalés)
| Stratégie | Appels | Remplacés | Reçus corrects | Total correct |
|---|---|---|---|---|
| Toujours remplacer | 17 | 17 | +4 / -0 (p = 0,125) | +2 / -0 |
| Remplacer si le professeur passe les contrôles | 17 | 10 | +4 / -0 (p = 0,125) | +1 / -0 |

- Gain réel mais non significatif sur 17 reçus ; environ 1,2 s et 1 360 tokens par appel. Les
  reçus signalés étant tous faux, la colonne des pertes sur les reçus corrects est nulle par
  construction.
- **Décision : repli en option, désactivé par défaut.** Le texte d'un reçu ne quitte le service que
  si l'appelant le demande (`repli=true`) et si un contrôle échoue ; la réponse du professeur n'est
  retenue que si elle passe elle-même les contrôles, et `source` indique qui a répondu.

### API
- `POST /extraire` (réponse entière), `POST /extraire/flux` (Server-Sent Events : `morceau`, puis
  `resultat` ou `erreur`), `GET /sante` (503 tant que le modèle n'est pas chargé).
- La réponse contient le reçu normalisé (montants en nombres), les valeurs telles qu'écrites, la
  source, `a_verifier` et le détail des contrôles échoués.
- Une extraction à la fois, 4 requêtes admises au plus (`FILE_MAX`) : au-delà, 503 immédiat avec
  `Retry-After`, plutôt qu'une attente de plusieurs minutes.
- Texte limité à 2 000 caractères (le plus long reçu de CORD en compte 627). Le texte des reçus
  n'est pas journalisé, l'adresse du moteur n'apparaît pas dans les erreurs.
- Consigne du professeur embarquée dans le paquet (`ressources/`) : elle contient un reçu du train,
  absent de l'image ; un test vérifie qu'elle est identique à celle évaluée.
- Essai réel (20 reçus de validation) : extractions identiques à celles du J8, médiane 14,1 s sur
  batterie, premier morceau du flux après 1,9 s sur un reçu. Latence à remesurer sur secteur.
- Latence de l'API sur secteur, 20 reçus de validation : médiane 16,0 s, p95 22,4 s ; premier
  morceau après 2,8 s (p95 4,0 s). PC non isolé (autres tâches, moins de 2 Go de RAM libres) :
  ordre de grandeur local, la mesure de référence sera celle du conteneur.

### Page de démo
- Une page HTML servie par l'API (`GET /`), sans framework : exemples, texte modifiable, réponse au
  fil de l'eau, tableau des montants, alertes.
- L'API attend du texte, pas une image. La page lit les photos avec Tesseract.js **dans le
  navigateur** : la photo n'est pas envoyée, le serveur n'a pas de charge en plus. La bibliothèque
  vient d'un CDN, seulement si une photo est choisie, version et empreinte fixées.
- Limite affichée : modèle appris sur des reçus indonésiens, centimes arrondis. Les scores publiés
  sont mesurés sur le texte annoté de CORD, pas sur la sortie de cet OCR.
- Essayée avec le vrai modèle (exemples, image de reçu générée, mobile, thème sombre), pas encore
  avec une vraie photo.

## J10-J11 : modèle publié et image

### Décisions
- Modèle **dans l'image** plutôt que téléchargé au démarrage : le service s'éteint sans trafic, un
  réveil ne doit dépendre ni d'un téléchargement ni d'un site tiers, et le modèle reste assorti au
  code.
- GGUF Q8_0 publié sur Hugging Face (Apache 2.0, attribution de CORD en CC BY 4.0), avec une fiche
  versionnée ici (`huggingface/README.md`) : scores, limites, exemple exécuté avec le vrai serveur.
  SHA-256 du fichier : `6299c020c125fbe5f6b101b8fd9e3b413bda5e35ba7892b5394270b801ded5a5`.
- Formulation à respecter : aucune annotation humaine ne sert de **cible** d'entraînement, mais
  celles de CORD ont calibré le générateur synthétique, fourni l'exemple du professeur et servi à
  choisir le learning rate et l'epoch.

### Image Docker
- Un conteneur, deux processus : `llama-server` (écoute en local seulement) et l'API. Si l'un
  s'arrête, le conteneur s'arrête, pour être relancé plutôt que de rester à moitié en panne.
- Modèle, binaire de llama.cpp (`b12977`), image de base et uv à version fixée ; SHA-256 vérifiés
  pour le modèle et le binaire. Le binaire officiel choisit lui-même les instructions du processeur.
- Dépendances du seul service (groupe `service`, 21 Mo) : ni `torch`, ni `transformers`, ni
  `datasets`. Utilisateur non root, système de fichiers en lecture seule au test.
- Contexte de construction en liste blanche (`.dockerignore`) : `.env` et données exclus.
- GitHub Actions construit l'image sur chaque PR qui la concerne et la teste avec 2 vCPU et 4 Go
  (`scripts/tester_image.py`) ; publication sur ghcr.io depuis `main` seulement.
- Premières mesures dans l'image (GitHub Actions, 2 vCPU, 4 Go) : modèle prêt en 3,6 s, 4,9 à 8,5 s
  par reçu sur trois exemples, 1,97 Go de mémoire, image de 1,7 Go.

### Test de charge et coût
- Locust sur l'image publiée, 2 vCPU et 4 Go, paliers de 6 min à 1, 2 et 4 utilisateurs sans temps
  de réflexion (`charge/`, workflow « Charge ») ; 20 reçus tirés de la validation de CORD.
- Le service traite un reçu à la fois : le débit attendu est constant, la latence croît avec le
  nombre d'utilisateurs. On mesure le temps de calcul à part de l'attente.
- Coût Azure (Consumption, France Centre) : 2,4e-5 $ par vCPU-seconde et 3e-6 $ par Go-seconde ;
  180 000 vCPU-s et 360 000 Go-s gratuites par mois. Le temps de démarrage et le délai avant
  extinction sont facturés comme du calcul, donc un trafic rare coûte plus par reçu.
- Professeur chez Groq : 0,33 $ et 0,71 $ par million de tokens, 983 et 361 tokens en moyenne par
  reçu, soit 0,58 $ pour 1 000 reçus. Prix relevés le 12/12/2026.
- Premier passage (GitHub Actions, AMD EPYC 9V45 limité à 2 vCPU, 6 min par palier) :

  | Utilisateurs | Reçus | Latence p50 | Latence p95 | Calcul p50 | Reçus par heure |
  |---|---|---|---|---|---|
  | 1 | 86 | 4,2 s | 6,3 s | 4,2 s | 860 |
  | 2 | 91 | 7,4 s | 10,1 s | 4,1 s | 910 |
  | 4 | 90 | 15,4 s | 17,6 s | 3,9 s | 900 |

- Débit plafonné à environ 900 reçus par heure : au-delà d'un utilisateur, on n'ajoute que de
  l'attente. Le processeur d'Azure n'est pas garanti identique : à mesurer après déploiement.
- Coût : 0,24 $ pour 1 000 reçus si le service est occupé en continu (4,0 s de calcul par reçu),
  contre 0,58 $ chez Groq. Une seconde facturée coûte 6e-5 $, donc Azure n'est moins cher que sous
  9,7 s facturées par reçu : un reçu isolé, suivi de 300 s avant extinction, coûte environ 0,018 $,
  soit 30 fois le professeur. L'économie n'existe qu'avec un trafic soutenu (hors quota gratuit).

### Incident : le service calculait pour des clients partis
- Symptôme : 8 886 refus (503) au palier de 4 utilisateurs, alors que la file admet 4 requêtes.
  Tous au début du palier, pendant 7 s environ, aucun ensuite.
- Cause : les 2 requêtes coupées à la fin du palier précédent occupaient encore la file.
  `POST /extraire` allait au bout du calcul même sans client ; le flux, lui, s'arrêtait déjà.
- Correction : présence du client vérifiée toutes les 0,5 s, calcul annulé s'il est parti.
  Avec le vrai modèle, après 4 abandons, le client suivant recevait un 503 ; il est servi en
  12,1 s, comme sur un service au repos (13,2 s). Pause de 30 s ajoutée entre les paliers.

### Second passage du test de charge
- Même image avant correction, pause entre les paliers, mais un autre processeur (AMD EPYC 7763) :
  aucun refus, p50 de 6,3 s / 11,2 s / 23,2 s à 1, 2 et 4 utilisateurs, 540 à 580 reçus par heure,
  0,38 $ pour 1 000 reçus en continu.
- Le processeur attribué change donc la vitesse d'environ 1,5 fois. Fourchette à retenir : 580 à
  900 reçus par heure, 0,24 à 0,38 $ pour 1 000 reçus à pleine charge.

### Déploiement
- Azure Container Apps, Bicep (`infra/main.bicep`), environnement existant réutilisé, image
  désignée par le commit plutôt que par `latest` : on sait toujours ce qui tourne.
- 0 à 1 réplica : gratuit au repos, dépense bornée. Contrepartie : un réveil à mesurer.
- Pas de clé Groq en production : la démo publique n'envoie aucun reçu à un tiers, et un visiteur
  ne peut pas consommer le quota.
