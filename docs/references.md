# Distiller un extracteur de reçus : 45 références vérifiées

*Document de travail préparé le 5 décembre 2026. Toutes les références numérotées ont été ouvertes pendant la recherche. Les incertitudes sont signalées dans chaque fiche.*

Votre plan tient dans l'ensemble, mais il faut corriger cinq points avant le J1. **Le GPU P100 a été retiré de Kaggle le 15 septembre 2026** : il ne reste que le **T4 ×2** gratuit, sans bf16, donc il faut entraîner en fp16 et protéger la boucle LoRA contre les NaN ([Kaggle](https://www.kaggle.com/discussions/product-announcements/735239)). Le quota gratuit de Groq pour gpt-oss-120b est limité par **200 000 tokens par jour**, soit environ 200 reçus par jour : l'étiquetage par le professeur doit commencer dès le J2, pas au J4 ([Groq](https://console.groq.com/docs/rate-limits)). **CORD v2 ne contient ni nom de magasin ni date**, ses reçus sont indonésiens, et son test ne compte que 100 documents : l'intervalle de confiance d'une exactitude de 90 % fait environ ±6 points, donc la porte de CI doit être un test de non-infériorité avec une marge fixée à l'avance ([clovaai/cord](https://github.com/clovaai/cord)). Côté licences, tout est en ordre : Qwen2.5-1.5B et 0.5B sont sous Apache 2.0, gpt-oss-120b aussi, CORD est sous CC BY 4.0, et le contrat Groq dit que les sorties appartiennent au client. Ce n'est pas un avis juridique. Enfin, le décodage contraint rend le « taux de JSON valide » presque trivial en production : il faut le mesurer sans contrainte et déclencher le repli sur des contrôles arithmétiques. Le document contient **45 références** en neuf catégories, un parcours de lecture calé sur les 12 jours, les réponses aux cinq vérifications et la liste des choix à revoir.

---

## Tableau récapitulatif des 45 références

| N° | Titre court | Catégorie | Type | Priorité | Étapes |
|---|---|---|---|---|---|
| 1 | LoRA (Hu et al., 2021) | 1. LoRA | article | indispensable | J5–J6 |
| 2 | LoRA Without Regret (Thinking Machines, 2025) | 1. LoRA | article (billet de recherche) | indispensable | J5–J7 |
| 3 | LLMs-from-scratch, annexe E (Raschka) | 1. LoRA | dépôt | indispensable | J5–J6 |
| 4 | microsoft/LoRA, `loralib/layers.py` | 1. LoRA | dépôt | utile | J6 |
| 5 | PEFT, référence LoRA (v0.22.0) | 1. LoRA | documentation | indispensable | J1, J5–J7 |
| 6 | TRL, SFT Trainer (v1.19.0) | 1. LoRA | documentation | indispensable | J5–J7 |
| 7 | Transformers, Mixed precision + Debugging | 1. LoRA | documentation | indispensable | J1, J5 |
| 8 | Distilling Step-by-Step (2023) | 2. Distillation | article | indispensable | J1, J5–J7 |
| 9 | UniversalNER (2023) | 2. Distillation | article | indispensable | J1–J3, J5–J7 |
| 10 | Self-Instruct (2022) | 2. Distillation | article | utile | J2–J3 |
| 11 | OpenAI Cookbook, distillation (2024) | 2. Distillation | tutoriel | utile | J4–J7 |
| 12 | CORD, article + dépôt (2019) | 3. Extraction | article + dépôt | indispensable | J2–J3, J12 |
| 13 | naver-clova-ix/cord-v2 | 3. Extraction | jeu de données | indispensable | J2–J4 |
| 14 | Donut + `JSONParseEvaluator` (2021/2022) | 3. Extraction | article + dépôt | indispensable | J2–J4, J12 |
| 15 | LMDX (2023) | 3. Extraction | article | utile | J1, J4, J12 |
| 16 | DocILE (2023) | 3. Extraction | article + dépôt | utile | J4 |
| 17 | From Pixels to Pairs (2026) | 3. Extraction | article | pour aller plus loin | J4, J12 |
| 18 | Form Attacks (2021) | 4. Synthétique | article | indispensable | J2–J3, J8–J9 |
| 19 | FlexDoc (2025) | 4. Synthétique | article | utile | J2–J3, J5–J7 |
| 20 | nlpaug (OcrAug) | 4. Synthétique | dépôt | utile | J2–J3 |
| 21 | llama.cpp (dépôt) | 5. Quantification | dépôt | indispensable | J8–J10 |
| 22 | llama.cpp, `tools/quantize` | 5. Quantification | documentation | indispensable | J8 |
| 23 | llama.cpp, `tools/perplexity` (KLD) | 5. Quantification | documentation | utile | J8–J9 |
| 24 | Jin et al., stratégies de quantification (2024) | 5. Quantification | article | utile | J8 |
| 25 | Saying, Not Knowing (petits GGUF, 2026) | 5. Quantification | article | pour aller plus loin | J8–J9 |
| 26 | llama.cpp, GBNF + llguidance | 6. Décodage contraint | documentation | indispensable | J8 |
| 27 | Willard & Louf, Outlines (2023) | 6. Décodage contraint | article | utile | J8 |
| 28 | Let Me Speak Freely? (2024) | 6. Décodage contraint | article | utile | J8, J11 |
| 29 | Say What You Mean (.txt) | 6. Décodage contraint | article (blog primaire) | utile | J8 |
| 30 | JSONSchemaBench (2025) | 6. Décodage contraint | article | utile | J8–J10 |
| 31 | Dietterich (1998), McNemar | 7. Évaluation | article | indispensable | J4 |
| 32 | Miller (2024), Adding Error Bars to Evals | 7. Évaluation | article | indispensable | J4, J11 |
| 33 | SciPy `bootstrap` + statsmodels `mcnemar` | 7. Évaluation | documentation | indispensable | J4 |
| 34 | Sainz et al. (2023), contamination | 7. Évaluation | article | utile | J1, J4 |
| 35 | Tango (1998), non-infériorité appariée | 7. Évaluation | article | pour aller plus loin | J4, J11 |
| 36 | llama-server (README) | 8. Service/MLOps | documentation | indispensable | J9–J11 |
| 37 | FastAPI in Containers – Docker | 8. Service/MLOps | documentation | indispensable | J9–J10 |
| 38 | Locust | 8. Service/MLOps | documentation + dépôt | utile | J10 |
| 39 | MLflow : Model Registry + GenAI eval | 8. Service/MLOps | documentation | indispensable | J4, J11 |
| 40 | HF Hub : Model Cards + Upload (+ Mitchell 2019) | 8. Service/MLOps | documentation | indispensable | J11–J12 |
| 41 | Azure Container Apps (prix, limites, scaling, GitHub Actions) | 8. Service/MLOps | documentation | indispensable | J11 |
| 42 | Cartes Qwen2.5-1.5B/0.5B, Qwen3-1.7B | 9. Vérifications | documentation | indispensable | J1, J4 |
| 43 | Carte gpt-oss-120b + USAGE_POLICY | 9. Vérifications | documentation | indispensable | J1 |
| 44 | Groq : Services Agreement + Rate limits | 9. Vérifications | documentation | indispensable | J1–J4 |
| 45 | Kaggle : retrait du P100 + docs kaggle-cli | 9. Vérifications | documentation | indispensable | J1, J5–J7 |

**Total : 45 références numérotées** (7 + 4 + 6 + 3 + 5 + 5 + 5 + 6 + 4). Quelques pages officielles complémentaires sont citées en ligne dans les sections « Vérifications » et « Remises en cause ». Elles ne sont pas comptées : HF Spaces, Azure for Students, facturation GitHub Actions, GGUF officiel de Qwen, dépréciations Groq, source secondaire sur le quota Kaggle.

---

## 1. LoRA et fine-tuning efficace

**1. LoRA: Low-Rank Adaptation of Large Language Models** — Edward J. Hu, Yelong Shen, Phillip Wallis, Zeyuan Allen-Zhu, Yuanzhi Li, Shean Wang, Lu Wang, Weizhu Chen (Microsoft), 2021
- Lien : https://arxiv.org/abs/2106.09685
- Type : article
- L'article fondateur : les poids pré-entraînés restent gelés et l'on entraîne des matrices de rang faible injectées dans chaque couche. Sur GPT-3 175B, cela divise par 10 000 les paramètres entraînables et par 3 la mémoire GPU, avec une qualité égale ou supérieure au fine-tuning complet et sans latence d'inférence ajoutée. Pour vous, c'est la base mathématique de la couche maison (B initialisée à zéro, facteur α/r) et de la fusion W + BA avant l'export GGUF.
- Étapes : J5–J6 · Niveau : intermédiaire · Priorité : **indispensable**

**2. LoRA Without Regret** — John Schulman et Thinking Machines Lab, 29 septembre 2025
- Lien : https://thinkingmachines.ai/blog/lora/
- Type : article (billet de recherche d'un laboratoire, non relu par des pairs)
- Sur des jeux d'instructions petits ou moyens, LoRA égale le fine-tuning complet si les réglages sont bons. LoRA appliqué à l'attention seule fait moins bien que LoRA sur les MLP, donc il faut cibler toutes les couches linéaires. Le learning rate optimal vaut environ 10 fois celui du fine-tuning complet, et un α fixe (32) le rend presque indépendant du rang. C'est la référence la plus directement utile pour régler r, α, le LR, les modules cibles et la taille de batch (LoRA tolère mal les grands batchs, ce qui tombe bien sur un T4).
- Étapes : J5–J7 · Niveau : intermédiaire · Priorité : **indispensable**

**3. rasbt/LLMs-from-scratch — Appendix E: Parameter-efficient Finetuning with LoRA** — Sebastian Raschka, dépôt compagnon du livre *Build a Large Language Model (From Scratch)* (Manning, 2024)
- Lien : https://github.com/rasbt/LLMs-from-scratch/blob/main/appendix-E/01_main-chapter-code/appendix-E.ipynb
- Type : dépôt (notebook)
- Un notebook qui code LoRA de A à Z en PyTorch : `LoRALayer`, `LinearWithLoRA` et remplacement récursif des `nn.Linear`. C'est exactement le périmètre « LoRA codé à la main » de votre projet. Il faut l'adapter de GPT-2 à Qwen ; dans Qwen, toutes les projections ciblées sont des `nn.Linear` standard.
- Étapes : J5–J6 · Niveau : débutant à intermédiaire · Priorité : **indispensable**
- Activité : **actif**, dernier commit du dépôt le 2026-12-05 (vérifié par `git clone`). La date du dernier commit touchant `appendix-E/` n'a pas été extraite.

**4. microsoft/LoRA — `loralib/layers.py`** — Microsoft (auteurs de l'article LoRA), 2021–2024
- Lien : https://github.com/microsoft/LoRA/blob/main/loralib/layers.py
- Type : dépôt
- L'implémentation de référence des auteurs (`LoRALayer`, `Linear`, `MergedLinear`, `Embedding`, variantes Conv). La classe `Linear` montre la fusion et la défusion des poids au passage en mode évaluation, ainsi que l'initialisation. C'est utile pour comparer votre couche maison à la fois à l'original et à PEFT.
- Étapes : J6 · Niveau : intermédiaire · Priorité : utile
- Activité : **peu actif**, dernier commit le 2024-12-16 (vérifié par `git clone`). Le code est figé mais reste la référence canonique.

**5. PEFT — page de référence « LoRA » (doc v0.22.0)** — Hugging Face, 2026
- Lien : https://huggingface.co/docs/peft/package_reference/lora (dépôt : https://github.com/huggingface/peft)
- Type : documentation
- Elle documente `LoraConfig` : `r`, `lora_alpha`, `target_modules` (dont `'all-linear'`, qui exclut la couche de sortie), `lora_dropout`, et `use_rslora`, qui remplace α/r par α/√r (cf. rsLoRA, [arXiv 2312.03732](https://arxiv.org/abs/2312.03732)). Elle documente aussi `merge_and_unload()` : la méthode renvoie un nouveau modèle, à réaffecter. C'est votre point de comparaison : avec les mêmes r, α et modules, la couche maison et PEFT doivent donner le même nombre de paramètres et des courbes proches.
- Étapes : J1 (installation), J5–J7 · Niveau : intermédiaire · Priorité : **indispensable**
- Activité : **actif**, dernier commit le 2026-12-04, dernier tag v0.22.0 (vérifié par `git clone`)

**6. TRL — SFT Trainer (doc v1.19.0)** — Hugging Face, 2026
- Lien : https://huggingface.co/docs/trl/sft_trainer (templates : https://github.com/huggingface/trl/blob/main/docs/source/chat_templates.md)
- Type : documentation
- Sur un jeu au format prompt-completion, la perte ne porte par défaut que sur la complétion (`completion_only_loss=True`). Sur un jeu conversationnel, on utilise `assistant_only_loss=True`, qui exige un template avec balises `{% generation %}`. TRL patche ce template automatiquement pour Qwen2.5, Qwen3 et Qwen3.5. L'ancien `DataCollatorForCompletionOnlyLM` n'apparaît plus dans la doc. Le format prompt-completion reproduit exactement votre masquage maison (labels à −100 sur la consigne), ce qui donne une comparaison propre.
- Étapes : J5–J7 · Niveau : intermédiaire · Priorité : **indispensable**
- Activité : **actif**, dernier commit le 2026-12-05, dernier tag v1.19.0 (vérifié par `git clone`)

**7. Transformers — « Mixed precision training » et « Debugging »** — Hugging Face
- Liens : https://huggingface.co/docs/transformers/mixed_precision_training et https://huggingface.co/docs/transformers/debugging
- Type : documentation
- La première page recommande bf16 sur Ampere ou plus récent, et fp16 sur les cartes plus anciennes comme le T4. La seconde explique que des pertes NaN apparaissent souvent quand un modèle pré-entraîné en bf16 est utilisé en fp16. Comme le T4 est désormais le seul GPU gratuit de Kaggle, ces deux pages justifient votre réglage numérique : adaptateurs en fp32, `autocast` fp16 et `GradScaler`.
- Étapes : J1, J5 · Niveau : débutant · Priorité : **indispensable**

---

## 2. Distillation de LLM

**8. Distilling Step-by-Step! Outperforming Larger Language Models with Less Training Data and Smaller Model Sizes** — Cheng-Yu Hsieh, Chun-Liang Li, Chih-Kuan Yeh, Hootan Nakhost, Yasuhisa Fujii, Alexander Ratner, Ranjay Krishna, Chen-Yu Lee, Tomas Pfister (Univ. of Washington, Google), 2023
- Lien : https://arxiv.org/abs/2305.02301
- Type : article (publication à Findings of ACL 2023 non vérifiée)
- Un T5 de 770M, entraîné sur les sorties et les justifications d'un LLM, dépasse PaLM 540B en few-shot avec 80 % des données sur un benchmark. C'est l'argument scientifique central de votre projet : remplacer l'appel au grand modèle par un petit modèle spécialisé. Variante possible : demander au professeur une courte justification arithmétique comme supervision auxiliaire.
- Étapes : J1 (cadrage), J5–J7 · Niveau : intermédiaire · Priorité : **indispensable**

**9. UniversalNER: Targeted Distillation from Large Language Models for Open Named Entity Recognition** — Wenxuan Zhou, Sheng Zhang, Yu Gu, Muhao Chen, Hoifung Poon (USC, Microsoft Research), 2023
- Lien : https://arxiv.org/abs/2308.03279
- Type : article (publication à ICLR 2024 non vérifiée)
- Ce travail distille ChatGPT vers de petits modèles pour l'extraction d'entités. Sur 43 jeux de données, l'élève dépasse ChatGPT de 7 à 9 points de F1 en moyenne. C'est le précédent le plus proche de votre pipeline (professeur LLM → données d'extraction → élève spécialisé) : il montre que l'élève peut égaler, voire dépasser, son professeur sur la tâche ciblée.
- Étapes : J1, J2–J3, J5–J7 · Niveau : intermédiaire · Priorité : **indispensable**

**10. Self-Instruct: Aligning Language Models with Self-Generated Instructions** — Yizhong Wang, Yeganeh Kordi, Swaroop Mishra, Alisa Liu, Noah A. Smith, Daniel Khashabi, Hannaneh Hajishirzi, 2022
- Lien : https://arxiv.org/abs/2212.10560
- Type : article (publication à ACL 2023 non vérifiée)
- Le pipeline génère des données avec un LM, puis élimine les générations invalides ou trop similaires avant le fine-tuning. Il gagne 33 points absolus sur Super-NaturalInstructions par rapport à GPT-3 de base. C'est le précédent méthodologique de votre étape de filtrage des sorties du professeur : JSON invalide, doublons, incohérences.
- Étapes : J2–J3 · Niveau : débutant à intermédiaire · Priorité : utile

**11. Leveraging model distillation to fine-tune a model** — Pierre-Antoine Porte (OpenAI Cookbook), 16 octobre 2024
- Lien : https://developers.openai.com/cookbook/examples/leveraging_model_distillation_to_fine-tune_a_model
- Type : tutoriel (notebook, **marqué comme archivé**)
- Le notebook suit le protocole complet : baseline de l'élève, baseline du professeur, génération, fine-tuning, réévaluation. L'élève distillé atteint 79,33 % contre 79,67 % pour le professeur. Reprenez la méthode d'évaluation avant/après, pas le code, qui dépend de fonctions propriétaires d'OpenAI.
- Étapes : J4, J5–J7 · Niveau : débutant · Priorité : utile

---

## 3. Extraction d'informations de documents et reçus

**12. CORD: A Consolidated Receipt Dataset for Post-OCR Parsing** — Seunghyun Park, Seung Shin, Bado Lee, Junyeop Lee, Jaeheung Surh, Minjoon Seo, Hwalsuk Lee (Clova AI, NAVER), 2019, Document Intelligence Workshop @ NeurIPS 2019
- Liens : https://openreview.net/pdf?id=SJl3z659UH (article) et https://github.com/clovaai/cord (dépôt)
- Type : article + dépôt
- L'article définit la taxonomie des reçus et le format d'annotation (`valid_line`, `words`, `quad`, `row_id`, `group_id`). Il note aussi que l'ordre de sérialisation du texte OCR influe beaucoup sur le parsing. Le README du dépôt fait foi pour la licence (CC BY 4.0), la liste des 30 classes actives et le retrait des champs magasin et paiement. C'est la référence à citer pour votre jeu d'évaluation.
- Étapes : J2–J3, J12 · Niveau : débutant · Priorité : **indispensable**
- Activité du dépôt : **inactif** (dernière mise à jour annoncée le 2022-07-20 ; date exacte du dernier commit non vérifiée)

**13. naver-clova-ix/cord-v2** — NAVER Clova IX, 2022
- Lien : https://huggingface.co/datasets/naver-clova-ix/cord-v2
- Type : jeu de données
- La version Hugging Face de CORD v2 : 800/100/100 reçus en parquet, licence `cc-by-4.0`, colonne `ground_truth` contenant `gt_parse`. Le visualiseur HF était en erreur pendant la recherche : la structure exacte se vérifie au chargement. C'est votre source de données au J2.
- Étapes : J2–J4 · Niveau : débutant · Priorité : **indispensable**

**14. OCR-free Document Understanding Transformer (Donut) + `JSONParseEvaluator` + SynthDoG** — Geewook Kim, Teakgyu Hong, Moonbin Yim, Jeongyeon Nam, Jinyoung Park, Jinyeong Yim, Wonseok Hwang, Sangdoo Yun, Dongyoon Han, Seunghyun Park (NAVER Clova), 2021/2022 (ECCV 2022 selon le README)
- Liens : https://arxiv.org/abs/2111.15664 et https://github.com/clovaai/donut/blob/master/donut/util.py
- Type : article + dépôt
- Donut a fixé le protocole d'évaluation de référence sur CORD : exactitude fondée sur la distance d'édition d'arbre normalisée (TED) et F1 micro au niveau des champs. Les deux métriques sont codées dans la classe `JSONParseEvaluator` de `donut/util.py`, réutilisable telle quelle. Le README donne environ 91,3 de TED-acc et 84,1 de F1 sur CORD v2, mais Donut lit l'image, pas le texte OCR. Le dépôt contient aussi SynthDoG, un générateur de documents synthétiques dont la logique de randomisation peut vous inspirer.
- Étapes : J2–J3 (SynthDoG), J4, J12 · Niveau : intermédiaire · Priorité : **indispensable**
- Activité : **peu actif** (dernière actualité le 2023-06-15, licence MIT ; date du dernier commit non vérifiée)

**15. LMDX: Language Model-based Document Information Extraction and Localization** — Vincent Perot, Kai Kang, Florian Luisier, Guolong Su, Xiaoyu Sun, Ramya Sree Boppana, Zilong Wang, Zifeng Wang, Jiaqi Mu, Hao Zhang, Chen-Yu Lee, Nan Hua (Google), 2023
- Lien : https://arxiv.org/abs/2309.10952
- Type : article
- Un LLM (PaLM 2-S, Gemini Pro) adapté à l'extraction d'entités hiérarchiques comme les lignes d'articles, avec localisation de chaque valeur. Les auteurs revendiquent l'état de l'art sur VRDU et CORD. C'est le travail publié le plus proche de votre approche « LLM + texte OCR → JSON ». Son idée d'ancrage se transpose en un contrôle simple : rejeter toute valeur absente du texte OCR. Les chiffres sur CORD ne figurent pas dans le résumé : il faut lire le PDF.
- Étapes : J1, J4, J12 · Niveau : avancé · Priorité : utile

**16. DocILE Benchmark for Document Information Localization and Extraction** — Šimsa, Šulc, Uřičář, Patel, Hamdi, Kocián, Skalický, Matas, Doucet, Coustaty, Karatzas (Rossum, CTU, CVC…), 2023
- Liens : https://arxiv.org/abs/2302.05658 et https://github.com/rossumai/docile
- Type : article + dépôt
- Un benchmark de factures (6 700 documents annotés, 100 000 synthétiques) avec une tâche de reconnaissance des lignes d'articles. Les articles y sont appariés par l'appariement maximal qui maximise le nombre de champs correspondants. C'est la référence méthodologique de votre F1 sur les lignes d'articles. Les données exigent un token d'accès, le code est sous MIT.
- Étapes : J4 · Niveau : avancé · Priorité : utile
- Activité : 137 commits, compétition terminée en mai 2023 ; date du dernier commit non vérifiée, probablement peu actif

**17. From Pixels to Pairs: A Comprehensive Benchmark of LLM-Driven Key-Value Extraction in Noisy Document Settings** — Zahra Anvari, 2026 (v2 du 28 septembre 2026)
- Lien : https://arxiv.org/abs/2609.17538
- Type : article (préprint récent, non relu par des pairs)
- Ce benchmark évalue 5 LLM open-weight de 2 à 8B sur 3 jeux de données et 4 niveaux de qualité de texte. Les scores sur texte propre ne prédisent pas la robustesse au texte OCR bruité, et le classement des modèles change d'un niveau à l'autre. Pour vous, c'est l'argument pour évaluer aussi sur un OCR réel, et pas seulement sur le texte annoté de CORD.
- Étapes : J4, J12 · Niveau : intermédiaire · Priorité : pour aller plus loin

---

## 4. Génération de données synthétiques

**18. Robustness Evaluation of Transformer-based Form Field Extractors via Form Attacks** — Le Xue, Mingfei Gao, Zeyuan Chen, Caiming Xiong, Ran Xu (Salesforce Research), 2021
- Lien : https://arxiv.org/abs/2110.04413
- Type : article (préprint, sans venue indiquée)
- L'article définit 14 perturbations de formulaires et les teste sur de vraies factures et de vrais reçus. Les extracteurs de l'état de l'art perdent environ 15 % de F1 quand on mélange l'ordre du texte d'entrée, et environ 10 % quand on perturbe les mots voisins des valeurs. C'est la référence qui justifie de simuler aussi les erreurs d'ordre de lecture et de segmentation (lignes fusionnées, prix décalé), pas seulement les substitutions de caractères. Elle fournit aussi un protocole de robustesse.
- Étapes : J2–J3, J8–J9 · Niveau : intermédiaire · Priorité : **indispensable**

**19. FlexDoc: Parameterized Sampling for Diverse Multilingual Synthetic Documents for Training Document Understanding Models** — Karan Dua et al., 2025 (acceptation à EMNLP 2025 selon arXiv ; track et organisation non vérifiées)
- Lien : https://arxiv.org/abs/2510.02133
- Type : article
- Un générateur de documents fondé sur des schémas stochastiques et un échantillonnage paramétré. En complément de données réelles, il améliore le F1 d'extraction de jusqu'à 11 points et réduit l'effort d'annotation de plus de 90 %. Il justifie deux choix : mélanger réel et synthétique plutôt que remplacer le réel, et paramétrer votre générateur (nombre d'articles, présence de taxe et de service, formats de prix) plutôt que figer quelques modèles.
- Étapes : J2–J3, J5–J7 · Niveau : intermédiaire · Priorité : utile

**20. nlpaug (augmenteur `OcrAug`)** — Edward Ma
- Lien : https://github.com/makcedward/nlpaug
- Type : dépôt (bibliothèque, MIT)
- `OcrAug` simule des erreurs de moteur OCR par substitution de caractères (0↔O, 1↔l, 5↔S…). C'est le moyen le plus rapide d'ajouter du bruit au texte de vos reçus synthétiques. Une table de confusions maison, avec une probabilité par caractère, fait la même chose sans dépendance.
- Étapes : J2–J3 · Niveau : débutant · Priorité : utile
- Activité : **de fait non maintenu**. Dernière version PyPI : 1.1.11 du 7 juillet 2022. La page GitHub évoquait une version 2.0.0 qui contredit PyPI : à vérifier.

---

## 5. Quantification et inférence sur CPU

**21. llama.cpp** — ggml-org (anciennement ggerganov), 2023–
- Lien : https://github.com/ggml-org/llama.cpp
- Type : dépôt (MIT)
- Le moteur d'inférence CPU de votre chaîne. Il fournit `convert_hf_to_gguf.py` et `convert_lora_to_gguf.py` à la racine, plus `tools/quantize`, `tools/perplexity` et `tools/server`. Les architectures Qwen2, Qwen3 et Qwen3.5 sont prises en charge par le convertisseur. Le README mentionne une CLI unifiée `llama serve` à côté de `llama-server` : vérifiez-la sur la version que vous installez.
- Étapes : J8–J10 · Niveau : intermédiaire · Priorité : **indispensable**
- Activité : **très actif**, dernier commit le 2026-12-05 (vérifié par `git clone`)

**22. llama.cpp — `tools/quantize/README.md`** — ggml-org
- Lien : https://github.com/ggml-org/llama.cpp/blob/master/tools/quantize/README.md
- Type : documentation
- La recette complète : conversion HF → GGUF, `llama-quantize`, et option `--imatrix` (matrice d'importance) pour les quantifications agressives. Le tableau sur Llama-3.1-8B donne Q8_0 à 8,50 bits par poids et 50,9 tokens/s en génération, contre Q4_K_M à 4,89 bits et 71,9 tokens/s, soit environ +41 %. Le matériel de ce benchmark n'est pas précisé.
- Étapes : J8 · Niveau : intermédiaire · Priorité : **indispensable**

**23. llama.cpp — `tools/perplexity/README.md` (perplexité et divergence KL)** — ggml-org
- Lien : https://github.com/ggml-org/llama.cpp/blob/master/tools/perplexity/README.md
- Type : documentation
- La page décrit la mesure de divergence KL d'un modèle quantifié par rapport à sa base FP16. Sur LLaMA-3-8B, Q8_0 donne une KLD de 0,0014 contre 0,0313 pour Q4_K_M sans imatrix, et le token le plus probable est identique dans 97,7 % des cas contre 91,9 %. Vous pouvez lancer cette mesure sur vos propres textes OCR pour quantifier la dérive, en complément de l'exactitude par champ.
- Étapes : J8–J9 · Niveau : intermédiaire · Priorité : utile

**24. A Comprehensive Evaluation of Quantization Strategies for Large Language Models** — Jin et al., Findings of ACL 2024
- Lien : https://arxiv.org/abs/2402.16775
- Type : article
- Les modèles en 4 bits conservent des performances comparables aux modèles non quantifiés, et la perplexité sert de proxy sur la plupart des benchmarks. En revanche, la quantification économise la mémoire mais peut ralentir l'inférence. C'est le cadre général de votre comparaison 8 bits contre 4 bits.
- Étapes : J8 · Niveau : intermédiaire · Priorité : utile

**25. Saying, Not Knowing: Aggressively GGUF-Quantized Small Language Models Still Write Rare Words They Can No Longer Define** — Singh, Dadwhal, Vedak, 3 octobre 2026
- Lien : https://arxiv.org/abs/2610.04403
- Type : article (préprint récent, non relu par des pairs)
- L'étude porte sur 27 artefacts GGUF de 13 familles, de 0,35B à 14B. Q4_K_M reste propre sur le plan lexical dès 1B, mais les modèles de moins de 2B s'effondrent en Q2. Surtout, la perplexité sur WikiText-2 ne prédit pas de façon fiable quels artefacts gardent leurs capacités. C'est le résultat le plus proche de votre cas : chaque GGUF doit être validé sur la tâche elle-même.
- Étapes : J8–J9 · Niveau : intermédiaire · Priorité : pour aller plus loin

---

## 6. Décodage contraint et sorties structurées

**26. llama.cpp — `grammars/README.md` (GBNF, JSON Schema) et `docs/llguidance.md`** — ggml-org
- Liens : https://github.com/ggml-org/llama.cpp/blob/master/grammars/README.md et https://github.com/ggml-org/llama.cpp/blob/master/docs/llguidance.md
- Type : documentation
- La première page décrit la syntaxe GBNF et la conversion d'un **sous-ensemble** de JSON Schema (`-j`, `json_schema`, `response_format`). Les fonctions non prises en charge (`$ref` imbriqués, `prefixItems`, `minimum`/`maximum` hors entiers) sont ignorées silencieusement, `additionalProperties` vaut `false` par défaut, et le schéma n'est pas injecté dans le prompt. Elle signale aussi des pièges de performance : écrire `x{0,N}` plutôt que `x? x? …`. La seconde page présente llguidance, une option de compilation qui renvoie une erreur au lieu d'ignorer un mot-clé non pris en charge.
- Étapes : J8 · Niveau : intermédiaire (llguidance : avancé) · Priorité : **indispensable**

**27. Efficient Guided Generation for Large Language Models** — Willard, Louf, 2023
- Lien : https://arxiv.org/abs/2307.09702
- Type : article
- L'article modélise la génération guidée comme les transitions d'un automate fini, avec un index précalculé sur le vocabulaire, pour un surcoût faible. C'est la base de la bibliothèque Outlines. Il permet de comprendre comment un masque de tokens garantit un JSON valide.
- Étapes : J8 · Niveau : intermédiaire · Priorité : utile

**28. Let Me Speak Freely? A Study on the Impact of Format Restrictions on Performance of Large Language Models** — Tam, Wu, Tsai, Lin, Lee, Chen, 2024
- Lien : https://arxiv.org/abs/2408.02442
- Type : article (venue non indiquée sur arXiv)
- Imposer un format JSON ou XML dégrade le raisonnement, d'autant plus que la contrainte est stricte. C'est l'hypothèse à tester dans votre matrice « avec ou sans grammaire ».
- Étapes : J8, J11 · Niveau : intermédiaire · Priorité : utile

**29. Say What You Mean: A Response to « Let Me Speak Freely »** — Will Kurt (.txt, éditeur d'Outlines), date non affichée sur la page
- Lien : https://blog.dottxt.ai/say-what-you-mean.html
- Type : article de blog (source primaire, mais l'auteur est partie prenante)
- L'auteur attribue la baisse observée par Tam et al. à des prompts différents et à un parseur fondé sur un LLM. Avec des prompts alignés, la sortie structurée fait au moins aussi bien que la sortie libre (0,77 contre 0,73 sur Llama-3-8B-Instruct). À lire avec la référence 28 pour se faire un avis équilibré.
- Étapes : J8 · Niveau : débutant · Priorité : utile

**30. JSONSchemaBench: A Rigorous Benchmark of Structured Outputs for Language Models** — Geng, Cooper, Moskal, Jenkins, Berman, Ranchin, West, Horvitz, Nori, 2025
- Lien : https://arxiv.org/abs/2501.10868
- Type : article (+ benchmark ; la v1 portait un autre titre)
- Le benchmark compte 10 000 schémas réels. Il compare six moteurs (Guidance, Outlines, llama.cpp, XGrammar, OpenAI, Gemini) sur l'efficacité, la couverture et la qualité. Il permet de situer la couverture JSON Schema de llama.cpp. Seul le résumé a été lu, pas les chiffres détaillés.
- Étapes : J8–J10 · Niveau : intermédiaire · Priorité : utile

---

## 7. Évaluation et rigueur statistique

**31. Approximate Statistical Tests for Comparing Supervised Classification Learning Algorithms** — Thomas G. Dietterich, *Neural Computation* 10(7):1895–1923, 1998
- Lien : https://pubmed.ncbi.nlm.nih.gov/9744903/ (la page de l'éditeur n'a pas pu être chargée ; DOI 10.1162/089976698300017197)
- Type : article
- L'article montre que le test de McNemar a une erreur de type I faible et le recommande quand un algorithme ne peut être entraîné qu'une fois. Il déconseille fortement le test de deux proportions et le t-test apparié sur des découpages répétés. C'est la justification de McNemar dans votre projet, pour les issues binaires par document.
- Étapes : J4 · Niveau : intermédiaire · Priorité : **indispensable**

**32. Adding Error Bars to Evals: A Statistical Approach to Language Model Evaluations** — Evan Miller (Anthropic), 2024
- Liens : https://arxiv.org/abs/2411.00640 (billet compagnon : https://www.anthropic.com/research/statistical-approach-to-model-evals)
- Type : article
- Cinq recommandations : rapporter l'erreur-type et un IC à 95 % ; regrouper les erreurs-types par unité commune (sinon on peut les sous-estimer de plus de trois fois) ; réduire la variance intra-question ; analyser les différences appariées ; faire une analyse de puissance avant l'évaluation. Les champs d'un même reçu étant corrélés, l'unité de regroupement chez vous est le document.
- Étapes : J4, J11 · Niveau : intermédiaire · Priorité : **indispensable**

**33. `scipy.stats.bootstrap` (SciPy v1.18.0) et `statsmodels.stats.contingency_tables.mcnemar`** — SciPy, statsmodels
- Liens : https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.bootstrap.html et https://www.statsmodels.org/stable/generated/statsmodels.stats.contingency_tables.mcnemar.html
- Type : documentation
- `bootstrap(..., paired=True)` rééchantillonne un vecteur d'indices et l'applique à chaque tableau. Les méthodes disponibles sont `percentile`, `basic` et `BCa` (par défaut). `mcnemar(table)` prend une table 2×2 et utilise par défaut le test binomial exact. Ce sont les deux outils de votre J4.
- Étapes : J4 · Niveau : débutant à intermédiaire · Priorité : **indispensable**

**34. NLP Evaluation in trouble: On the Need to Measure LLM Data Contamination for each Benchmark** — Oscar Sainz, Jon Campos, Iker García-Ferrero, Julen Etxaniz, Oier Lopez de Lacalle, Eneko Agirre, Findings of EMNLP 2023
- Lien : https://aclanthology.org/2023.findings-emnlp.722/
- Type : article (position)
- La contamination (test présent dans les données de pré-entraînement) gonfle les scores et reste difficile à mesurer de l'extérieur. Les auteurs proposent des niveaux de contamination. CORD est public depuis 2019, donc le risque existe pour Qwen et surtout pour le professeur.
- Étapes : J1, J4 · Niveau : débutant à intermédiaire · Priorité : utile

**35. Equivalence test and confidence interval for the difference in proportions for the paired-sample design** — Toshiro Tango, *Statistics in Medicine* 17:891–908, 1998
- Lien : https://www.site.uottawa.ca/~nat/Courses/csi5388/Tango.paired.pdf (copie hébergée sur une page de cours de l'Université d'Ottawa, pas chez l'éditeur Wiley)
- Type : article
- Un test unilatéral de non-infériorité pour des proportions appariées, avec une marge Δ fixée à l'avance. Il se réduit au test de McNemar quand Δ = 0 et fournit un IC qui reste valable même avec des cases nulles. C'est le cadre formel de votre porte de CI « au moins aussi bon que la production ».
- Étapes : J4, J11 · Niveau : avancé · Priorité : pour aller plus loin

---

## 8. Service et MLOps des LLM

**36. llama.cpp — `tools/server/README.md` (llama-server)** — ggml-org
- Lien : https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md
- Type : documentation
- Un serveur HTTP en C/C++ avec des routes compatibles OpenAI. Il gère des slots parallèles (`-np`), le batching continu (activé par défaut), la contrainte par schéma (`-j/--json-schema`), des métriques Prometheus (`--metrics`) et le chargement d'adaptateurs LoRA (`--lora`). C'est le moteur à placer derrière votre FastAPI. La page dépasse 200 000 caractères : les sections `/health` et `response_format` n'ont pas été lues en entier.
- Étapes : J9–J11 · Niveau : intermédiaire · Priorité : **indispensable**

**37. FastAPI in Containers — Docker** — FastAPI (documentation officielle)
- Lien : https://fastapi.tiangolo.com/deployment/docker/
- Type : documentation (tutoriel)
- Les recommandations : partir de l'image Python officielle, installer `requirements.txt` avant de copier le code pour profiter du cache, écrire le `CMD` en forme exec, et lancer un seul processus par conteneur quand un orchestrateur gère la réplication. L'image `tiangolo/uvicorn-gunicorn-fastapi` est dépréciée. Cela s'applique directement à votre Dockerfile.
- Étapes : J9–J10 · Niveau : débutant · Priorité : **indispensable**

**38. Locust** — Locust
- Liens : https://docs.locust.io/en/stable/ et https://github.com/locustio/locust
- Type : documentation + dépôt (MIT)
- Des tests de charge écrits en Python, avec un mode headless et un export CSV, ce qui suffit pour calculer p50/p95 et le débit à 1, 2 et 4 utilisateurs simultanés.
- Étapes : J10 · Niveau : débutant · Priorité : utile
- Activité : **actif**, release 2.47.0 du 2026-10-21 (API GitHub)

**39. MLflow — Model Registry et « Evaluating LLMs and Agents with MLflow »** — MLflow (documentation « latest », MLflow 3)
- Liens : https://mlflow.org/docs/latest/ml/model-registry/ et https://mlflow.org/docs/latest/genai/eval-monitor/
- Type : documentation
- Le registre met en avant des alias modifiables (`models:/Nom@champion`) plutôt que les anciens stages. `mlflow.genai.evaluate` accepte des scorers codés à la main, sans juge LLM (par exemple `exact_match`). L'alias `@champion` est la « production » naturelle de votre porte de CI.
- Étapes : J4, J11 · Niveau : intermédiaire · Priorité : **indispensable**

**40. Hugging Face Hub — « Model Cards » et « Upload files to the Hub »** — Hugging Face ; complété par *Model Cards for Model Reporting* (Margaret Mitchell et al., FAT* 2019)
- Liens : https://huggingface.co/docs/hub/model-cards, https://huggingface.co/docs/huggingface_hub/guides/upload et https://arxiv.org/abs/1810.03993
- Type : documentation (+ article)
- Ces pages décrivent le contenu attendu d'une carte de modèle (usages, limites, données, résultats) et ses métadonnées YAML (`license`, `datasets`, `base_model`, `model-index`). Elles documentent aussi l'envoi de fichiers volumineux comme un GGUF via `hf upload` ou `upload_folder`, avec le stockage Xet. L'article de Mitchell et al. donne le cadre conceptuel de la carte.
- Étapes : J11–J12 · Niveau : débutant · Priorité : **indispensable**

**41. Azure Container Apps — tarification, conteneurs, mise à l'échelle, déploiement GitHub Actions** — Microsoft
- Liens : https://azure.microsoft.com/en-us/pricing/details/container-apps/, https://learn.microsoft.com/en-us/azure/container-apps/containers, https://learn.microsoft.com/en-us/azure/container-apps/scale-app et https://learn.microsoft.com/en-us/azure/container-apps/github-actions
- Type : documentation
- L'octroi gratuit mensuel est de 180 000 vCPU-secondes, 360 000 GiB-secondes et 2 millions de requêtes par abonnement. Une app est plafonnée à 4 vCPU / 8 Gi, mais à **2 vCPU / 4 Gi dans un environnement « Consumption only »**. Le nombre minimal de répliques vaut 0 par défaut, la règle HTTP est de 10 requêtes simultanées et le délai avant retour à zéro est de 300 s. Le tutoriel GitHub Actions utilise `azure/container-apps-deploy-action` avec un service principal et Azure Container Registry. Les prix unitaires n'ont pas pu être lus (page rendue dynamiquement).
- Étapes : J11 · Niveau : débutant à intermédiaire · Priorité : **indispensable**

---

## 9. Vérifications pratiques (références)

**42. Cartes de modèle Qwen2.5-1.5B-Instruct, Qwen2.5-0.5B-Instruct et Qwen3-1.7B** — Qwen (Alibaba), 2024–2025
- Liens : https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct, https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct et https://huggingface.co/Qwen/Qwen3-1.7B
- Type : documentation (cartes de modèle)
- Les trois cartes indiquent `apache-2.0`. Qwen2.5-1.5B : 1,54B paramètres, 28 couches, GQA 12/2, embeddings liés, contexte de 32K. Qwen3-1.7B : mode « thinking » activé par défaut, à couper avec `enable_thinking=False`. Ces pages servent au choix du modèle et à la section licence de votre carte.
- Étapes : J1, J4 · Niveau : débutant · Priorité : **indispensable**

**43. Carte de modèle gpt-oss-120b et fichier USAGE_POLICY** — OpenAI (année de publication non relevée pendant la vérification)
- Liens : https://huggingface.co/openai/gpt-oss-120b et https://huggingface.co/openai/gpt-oss-120b/blob/main/USAGE_POLICY
- Type : documentation
- La licence est Apache 2.0. La politique d'usage tient en deux phrases (usage sûr et responsable, respect de la loi applicable) et ne restreint ni l'usage des sorties ni la distillation.
- Étapes : J1 · Niveau : débutant · Priorité : **indispensable**

**44. Groq — Services Agreement et page « Rate limits »** — Groq, 2026
- Liens : https://console.groq.com/docs/legal/services-agreement et https://console.groq.com/docs/rate-limits (voir aussi https://console.groq.com/docs/model/openai/gpt-oss-120b)
- Type : documentation (contrat + quotas)
- Le contrat (dernière modification le 22 juin 2026) définit les sorties comme des données du client, qui en garde la propriété intellectuelle. La page des quotas donne pour `openai/gpt-oss-120b` : 30 requêtes/min, 1 000 requêtes/jour, 8 000 tokens/min et 200 000 tokens/jour. Ces deux pages tranchent les questions de droit d'usage et de débit d'étiquetage.
- Étapes : J1, J2–J4 · Niveau : débutant · Priorité : **indispensable**

**45. Kaggle — annonce de retrait du P100 et documentation de kaggle-cli** — Kaggle, 2026
- Liens : https://www.kaggle.com/discussions/product-announcements/735239, https://github.com/Kaggle/kaggle-cli/blob/main/docs/kernels.md, https://github.com/Kaggle/kaggle-cli/blob/main/CHANGELOG.md et https://github.com/Kaggle/kaggle-cli/blob/main/docs/kernels_metadata.md
- Type : documentation
- L'annonce officielle fixe le retrait du P100 au 15 septembre 2026. La doc de la CLI fait de « GPU T4 ×2 » l'accélérateur par défaut, précise que certains autres accélérateurs sont réservés à des compétitions ou aux administrateurs, désactive internet par défaut et fournit la commande `kaggle quota`.
- Étapes : J1, J5–J7 · Niveau : débutant · Priorité : **indispensable**

---

## Parcours de lecture calé sur les 12 jours

Le principe : lire en entier ce qui conditionne une décision du jour même, survoler ce qui sert d'argument dans le README, et garder le reste pour après la démo.

1. **Avant J1, à lire en premier (≈ 3 h).** Les vérifications 42–45 en entier : elles peuvent changer le plan, notamment Kaggle et le quota Groq. Ensuite le README de CORD (12) en entier, la carte du jeu cord-v2 (13), et le billet LoRA Without Regret (2) en entier. Survolez le résumé et la figure principale de Distilling Step-by-Step (8).
2. **J2–J3, données.** Lisez Form Attacks (18) en entier, car il fixe le type de bruit à simuler. Survolez FlexDoc (19) et Self-Instruct (10, section sur le filtrage), parcourez la doc d'`OcrAug` (20) et la méthode d'UniversalNER (9).
3. **J4, évaluation.** Lisez Miller (32) en entier : c'est la lecture la plus rentable du projet. Lisez ensuite le résumé de Dietterich (31), les docs SciPy et statsmodels (33), puis le code de `JSONParseEvaluator` (14) et la section métriques de DocILE (16). Survolez le Cookbook OpenAI (11) pour le protocole avant/après et Sainz (34) pour la contamination.
4. **J5–J7, LoRA.** Codez avec l'annexe E de Raschka (3) ouverte à côté, relisez la méthode de Hu et al. (1), puis comparez avec `loralib/layers.py` (4). Lisez la doc PEFT (5) et TRL (6) au moment de la comparaison, et la page Mixed precision/Debugging (7) avant le premier entraînement sur T4.
5. **J8, quantification et contrainte.** Lisez en entier `tools/quantize` (22) et `grammars/README.md` (26). Survolez `tools/perplexity` (23), le résumé de Jin (24) et celui de Singh (25). Lisez Tam (28) et Kurt (29) ensemble, puis survolez Willard & Louf (27) et le résumé de JSONSchemaBench (30).
6. **J9–J10, service.** Lisez la doc FastAPI Docker (37) en entier, puis les options de llama-server (36) : `-np`, `-t`, `-c`, `-j`, `--metrics`. Utilisez le quickstart de Locust (38).
7. **J11, CI et déploiement.** Lisez la doc MLflow sur les alias (39), les quatre pages ACA (41) et la doc HF sur les cartes et l'envoi de fichiers (40). Lisez Tango (35) seulement si vous voulez un test formel plutôt qu'un IC bootstrap.
8. **J12 et pour aller plus loin.** LMDX (15) et From Pixels to Pairs (17) pour situer le projet dans la littérature, le reste de la doc llguidance (26), rsLoRA via le paramètre `use_rslora` (5).

---

## Réponses aux vérifications (point 9)

### 9.1 Licences de Qwen2.5-1.5B-Instruct et Qwen2.5-0.5B-Instruct

**Réponse : Apache 2.0 pour les deux. Confiance élevée.** Les deux cartes affichent `License: apache-2.0` ([1.5B](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct), [0.5B](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct)). Qwen3-1.7B est aussi sous Apache 2.0 ([carte](https://huggingface.co/Qwen/Qwen3-1.7B)), de même que Qwen3.5-0.8B et 2B ([0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B), [2B](https://huggingface.co/Qwen/Qwen3.5-2B)). Vous pouvez donc publier l'adaptateur ou le modèle fusionné sur le Hub, à condition de garder le fichier LICENSE, de signaler vos modifications et de renseigner `license: apache-2.0` et `base_model` dans la carte. **Reste à vérifier :** les fichiers LICENSE n'ont pas pu être lus en brut (proxy), et seule la métadonnée de la carte a été vue. La licence de Qwen3-0.6B n'a pas été vérifiée directement.

### 9.2 Licence de gpt-oss-120b et usage des sorties Groq pour entraîner un autre modèle

**Réponse : usage qui paraît permis. Confiance moyenne à élevée sur la lecture des textes. Ceci n'est pas un avis juridique.** gpt-oss-120b est sous Apache 2.0, et son USAGE_POLICY se limite à demander un usage responsable et le respect de la loi, sans clause sur les sorties ni sur la distillation ([carte](https://huggingface.co/openai/gpt-oss-120b), [USAGE_POLICY](https://huggingface.co/openai/gpt-oss-120b/blob/main/USAGE_POLICY)). Le Services Agreement de Groq (dernière modification le 22 juin 2026) contient quatre éléments pertinents ([Groq](https://console.groq.com/docs/legal/services-agreement)) :

- Au §1, la définition des sorties précise : « Outputs are Customer Data ».
- Au §8.1, le client conserve tous les droits de propriété intellectuelle sur ses données, entrées et sorties comprises.
- Au §4.2, c'est **Groq** qui s'interdit d'utiliser les entrées et sorties pour entraîner des modèles. La restriction vise Groq, pas vous.
- Le §6.3(e) est la seule clause de non-concurrence : il interdit d'utiliser les services pour développer des offres similaires ou concurrentes **des services cloud de Groq eux-mêmes**, c'est-à-dire une plateforme d'inférence. Un petit extracteur de reçus publié en portfolio n'entre pas clairement dans cette catégorie, mais la formulation est large.

Par ailleurs, le §4.1 fait primer les conditions du développeur du modèle (ici Apache 2.0) pour l'usage de ce modèle. La politique d'usage acceptable de Groq ne dit rien sur la distillation ([Groq AI Policy](https://console.groq.com/docs/legal/ai-policy)). **Reste à vérifier :** la page « Policies & Notices » de Groq liée depuis la fiche gpt-oss n'a pas été lue, et le texte intégral du §6.3 n'a été vu qu'en partie (paraphrase de l'outil). Mentionnez dans votre carte de modèle que les étiquettes viennent de gpt-oss-120b (Apache 2.0) via Groq.

### 9.3 Licence de CORD v2 et champs exacts (nom du magasin ? date ?)

**Réponse : CC BY 4.0 ; ni nom de magasin, ni date. Confiance élevée.** La licence figure dans le README ([clovaai/cord](https://github.com/clovaai/cord)) et dans les métadonnées HF ([cord-v2](https://huggingface.co/datasets/naver-clova-ix/cord-v2)). Le dépôt n'a pas de fichier LICENSE séparé. La mise à jour du 12 décembre 2019 retire `store_info`, `payment_info` et `etc` « due to Indonesian legal issues ». Or la date appartenait à `payment_info` dans l'article d'origine ([OpenReview](https://openreview.net/pdf?id=SJl3z659UH)). Le jeu publié compte 1 000 reçus indonésiens (800 train, 100 validation, 100 test) et **30 classes actives** :

- `menu` (14) : `nm`, `num`, `unitprice`, `cnt`, `discountprice`, `price`, `itemsubtotal`, `vatyn`, `etc`, `sub_nm`, `sub_unitprice`, `sub_cnt`, `sub_price`, `sub_etc` ;
- `void_menu` (2) : `nm`, `price` ;
- `subtotal` (6) : `subtotal_price`, `discount_price`, `service_price`, `othersvc_price`, `tax_price`, `etc` ;
- `total` (8) : `total_price`, `total_etc`, `cashprice`, `changeprice`, `creditcardprice`, `emoneyprice`, `menutype_cnt`, `menuqty_cnt`.

Attention : dans `gt_parse`, la super-classe s'écrit **`sub_total`**, comme le montre l'exemple officiel de la doc Transformers pour Donut ([HF Donut](https://huggingface.co/docs/transformers/model_doc/donut)), alors que le README écrit `subtotal`. Dans cet exemple, `menu` est un dictionnaire pour un seul article et une liste pour plusieurs, et les montants sont des chaînes comme « 17,000 » ou « 1 x ». Votre schéma cible se mappe directement : `menu.nm/cnt/price`, `sub_total.subtotal_price/tax_price/service_price`, `total.total_price/cashprice/changeprice`. **Reste à vérifier au J2, en chargeant le jeu :** les clés exactes de `gt_parse` ; la présence de `valid_line`, `words` et `quad` dans le `ground_truth` HF (affirmée seulement par une source secondaire) ; le type de `sub_total.etc`, tantôt chaîne tantôt liste selon un jeu dérivé ([cord-v2-ocr](https://huggingface.co/datasets/christinamaria/cord-v2-ocr)) ; le séparateur des milliers (seules des virgules ont été observées, le point reste possible) ; enfin l'écart entre les « 42 sous-classes » annoncées et les 30 classes listées.

### 9.4 Quota GPU gratuit sur Kaggle et types de GPU

**Réponse : T4 ×2 uniquement ; le P100 n'existe plus. Confiance élevée sur le matériel, moyenne sur les heures.** Kaggle a officiellement retiré le P100 le **15 septembre 2026** ([annonce](https://www.kaggle.com/discussions/product-announcements/735239)). La doc de la CLI de septembre 2026 fait de « GPU T4 ×2 » l'accélérateur par défaut. Elle cite aussi L4, A100, H100 et RTX Pro 6000, en précisant que certains sont réservés à des compétitions ou aux administrateurs ([kernels.md](https://github.com/Kaggle/kaggle-cli/blob/main/docs/kernels.md)). Une demande de P100 est redirigée vers un remplaçant ([CHANGELOG](https://github.com/Kaggle/kaggle-cli/blob/main/CHANGELOG.md)). Internet est désactivé par défaut ([kernels_metadata.md](https://github.com/Kaggle/kaggle-cli/blob/main/docs/kernels_metadata.md)). Les chiffres d'**environ 30 h de GPU par semaine, 12 h par session et vérification par téléphone obligatoire pour le GPU et internet** viennent d'une **source secondaire** datée de novembre–décembre 2026, car les pages officielles de Kaggle n'ont pas pu être lues (rendu JavaScript) ([Fastero](https://fastero.com/blog/kaggle-gpu)). **Reste à vérifier :** lancez `kaggle quota` au J1.

### 9.5 Quota gratuit de Groq pour gpt-oss-120b

**Réponse : 30 req/min, 1 000 req/jour, 8 000 tokens/min et 200 000 tokens/jour. Le plafond qui limite est le quota de tokens par jour. Confiance moyenne.** Ces valeurs viennent de la page des quotas ([Groq rate limits](https://console.groq.com/docs/rate-limits)). Elle n'est pas datée, et son en-tête « Free Plan / Developer Plan » est ambigu. La lecture « offre gratuite » est déduite de la page des modèles, qui donne 250 000 tokens/min pour le plan Developer ([Groq models](https://console.groq.com/docs/models)). Le modèle est en « Production » et non déprécié : il remplace même llama-3.3-70b, retiré en août 2026 ([dépréciations](https://console.groq.com/docs/deprecations)). Il propose un mode JSON Schema ([fiche](https://console.groq.com/docs/model/openai/gpt-oss-120b)). Les tokens mis en cache ne comptent pas dans les quotas ([Groq rate limits](https://console.groq.com/docs/rate-limits)). Estimation, calculée par nos soins : à environ 900 tokens par reçu, on étiquette **environ 220 reçus par jour**, soit environ 5 jours pour 1 000 reçus. **Reste à vérifier :** gpt-oss est un modèle de raisonnement, et il n'est pas confirmé que ses tokens de raisonnement comptent dans les quotas (c'est probable). Mesurez `usage.total_tokens` sur 10 appels avec `reasoning_effort="low"` avant de planifier. Notez aussi que Groq peut modifier les quotas à tout moment (§3.5.a du contrat).

---

## Points qui remettent en cause vos choix

### Matériel et modèle

**1. Le P100 a disparu : planifiez sur T4 en fp16.** *Raison :* le retrait est officiel depuis le 15 septembre 2026 ([Kaggle](https://www.kaggle.com/discussions/product-announcements/735239)). Le T4 ne gère pas le bf16, et un modèle pré-entraîné en bf16 puis utilisé en fp16 produit souvent des pertes NaN ([HF Debugging](https://huggingface.co/docs/transformers/debugging)). *Recommandation :* chargez la base en fp16 gelée, gardez A et B en **fp32**, et utilisez `torch.autocast(dtype=torch.float16)` avec `GradScaler`. Si les adaptateurs sont en fp16, le scaler refuse de « dé-scaler » les gradients. Activez le gradient checkpointing, limitez les séquences à environ 1 024 tokens et surveillez les NaN. Plans B : calcul en fp32 (environ 6 Go de poids) ou passage au 0,5B. Un LoRA fp16 sur 1,5B tient sur un T4 de 16 Go, donc QLoRA ([arXiv 2305.14314](https://arxiv.org/abs/2305.14314)) n'est pas nécessaire. Ce choix vaut un paragraphe « pourquoi pas bf16 » dans le README.

**2. Qwen2.5-1.5B reste défendable, mais Qwen3-1.7B/0.6B demande le même effort.** *Raison :* Qwen2.5 date de septembre 2024. Qwen3 garde une architecture classique (des `nn.Linear` partout), sous Apache 2.0, gérée par TRL et llama.cpp, mais son mode thinking est activé par défaut ([carte Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B)). Qwen3.5-0.8B/2B repose sur une architecture hybride (Gated DeltaNet, encodeur vision), et sa carte signale que les petites tailles entrent plus facilement dans des boucles de réflexion ([Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B)). *Recommandation :* gardez Qwen2.5-1.5B contre 0.5B pour limiter le risque, ou passez à Qwen3-1.7B contre 0.6B avec `enable_thinking=False`, et vérifiez au J1 la licence de Qwen3-0.6B. Réservez Qwen3.5 à une ligne bonus via PEFT. TRL mentionne aussi des familles « Qwen3.6 » et « Qwen3.8 » ([TRL](https://github.com/huggingface/trl/blob/main/docs/source/chat_templates.md)) sans préciser leurs tailles : il reste à vérifier s'il en existe une petite version. Rendez le modèle de base configurable en une ligne : c'est en soi un argument de portfolio.

**3. Ciblez toutes les couches linéaires avec un LR environ 10 fois plus élevé.** *Raison :* LoRA sur l'attention seule fait moins bien, et le LR optimal de LoRA vaut environ 10 fois celui du fine-tuning complet ([Thinking Machines](https://thinkingmachines.ai/blog/lora/)). *Recommandation :* point de départ à valider par ablation, déduit des notes : q, k, v, o, gate, up et down, r = 16, α = 32, LR entre 1e-4 et 2e-4, petits batchs avec accumulation, 1 à 3 epochs avec early stopping sur la validation. Dans Qwen2, q, k et v ont un biais (connaissance de l'architecture, non revérifiée) : votre couche doit conserver le biais du `nn.Linear` gelé.

**4. N'utilisez plus `DataCollatorForCompletionOnlyLM`.** *Raison :* il n'apparaît plus dans la doc de TRL 1.x. Le masquage passe par `completion_only_loss`, actif par défaut, ou par `assistant_only_loss` ([TRL](https://huggingface.co/docs/trl/sft_trainer)). *Recommandation :* utilisez le format prompt-completion (consigne + texte OCR → JSON), identique à votre masquage maison. Méfiez-vous des tutoriels de 2023-2024.

### Données et distillation

**5. Le professeur est redondant là où la vérité est connue.** *Raison :* sur les reçus synthétiques, la vérité est construite. Sur CORD train, les annotations de référence existent. Entraîner sur les sorties du professeur n'ajoute donc que du bruit (déduction des notes). *Recommandation :* entraînez le synthétique sur la vérité construite. Faites étiqueter par le professeur le texte réel de CORD train et **mesurez son taux d'erreur contre l'annotation de référence**. Une ablation « étiquettes du professeur contre étiquettes de référence » donne un résultat original à présenter en entretien. Filtrez les sorties du professeur, dans l'esprit de Self-Instruct ([arXiv 2212.10560](https://arxiv.org/abs/2212.10560)) : JSON invalide, valeur absente du texte OCR, Σ(qté × prix) ≉ sous-total, sous-total + taxe + service ≉ total, espèces − total ≉ rendu. Journalisez le taux de rejet. La distillation reste « boîte noire » : Groq ne renvoie pas de logits, donc pas de distillation sur les distributions.

**6. Entraînez sur CORD train et gardez le test intact.** *Raison :* utiliser CORD uniquement pour l'évaluation laisse un écart synthétique-réel non comblé, et le synthétique aide surtout en *complément* du réel, avec jusqu'à +11 points de F1 ([FlexDoc](https://arxiv.org/abs/2510.02133)). *Recommandation :* mélangez CORD train (800) et le synthétique, sélectionnez le modèle sur la validation (100), et réservez le test (100) au rapport final et à la porte de CI.

**7. Le synthétique doit imiter le format indonésien de CORD, ordre de lecture compris.** *Raison :* CORD contient des reçus indonésiens, avec des montants en chaînes comme « 17,000 » et « 1 x » ([clovaai/cord](https://github.com/clovaai/cord), [HF Donut](https://huggingface.co/docs/transformers/model_doc/donut)). Désordonner le texte coûte environ 15 % de F1 aux extracteurs ([Form Attacks](https://arxiv.org/abs/2110.04413)). *Recommandation :* utilisez des noms de plats indonésiens, des montants entiers avec séparateur des milliers, des lignes TOTAL/CASH/CHANGE, une taxe et un service optionnels, des sous-articles. Bruitez à la fois les caractères (table de confusions) et la structure (lignes fusionnées, inversées, prix décalé). Sinon, vous mesurerez surtout un décalage de domaine.

**8. Démarrez l'étiquetage Groq dès le J2, pas au J4.** *Raison :* avec 200 000 tokens par jour, on traite environ 200 reçus par jour, voire moins si les tokens de raisonnement comptent ([Groq](https://console.groq.com/docs/rate-limits)). *Recommandation :* lancez un script quotidien depuis votre PC (pas besoin de GPU, et internet est coupé par défaut sur Kaggle). Utilisez `reasoning_effort="low"`, une consigne système fixe mise en cache et le mode JSON Schema, puis envoyez le jeu étiqueté sur Kaggle.

**9. Ne mettez ni le magasin ni la date dans le schéma évalué.** *Raison :* ces champs n'existent pas dans CORD v2 ([clovaai/cord](https://github.com/clovaai/cord)). *Recommandation :* limitez le schéma aux champs de CORD. Si vous tenez au magasin et à la date, évaluez-les uniquement sur le synthétique et dites-le. SROIE contient ces champs mais pas d'articles, et sa licence est incertaine ([arXiv 2103.10213](https://arxiv.org/abs/2103.10213)).

### Évaluation

**10. Le texte reconstruit depuis CORD est un OCR annoté, donc optimiste.** *Raison :* les lignes reconstituées à partir de `valid_line` sont corrigées à la main. Or la performance sur texte propre prédit mal la robustesse au texte OCR réel ([Anvari 2026](https://arxiv.org/abs/2609.17538)). *Recommandation :* écrivez-le dans le README. Si le temps le permet, ajoutez une évaluation sur un vrai OCR (Tesseract ou docTR sur les images CORD) ou sur le test bruité synthétiquement.

**11. Rapportez aussi le TED-acc et le F1 de Donut, et appariez explicitement les articles.** *Raison :* `JSONParseEvaluator` est le standard de comparaison sur CORD ([util.py](https://github.com/clovaai/donut/blob/master/donut/util.py)). Mais son F1 aplatit le JSON en paires (clé, valeur) et ne vérifie pas qu'un nom et un prix appartiennent au même article. *Recommandation :* convertissez vos sorties vers les clés CORD (`menu`, `sub_total`, `total`) pour calculer le TED-acc et le F1 de Donut. Pour le F1 des lignes d'articles, codez un appariement hongrois (`scipy.optimize.linear_sum_assignment`) sur la similarité des articles, dans l'esprit de l'appariement maximal de DocILE ([DocILE](https://github.com/rossumai/docile)). Ne présentez pas le F1 de LayoutLMv3 (environ 97, étiquetage de tokens) comme une cible comparable.

**12. Normalisez `gt_parse` avant toute métrique.** *Raison :* la structure varie (`menu` en dictionnaire ou en liste, `sub_total.etc` en chaîne ou en liste) et les montants sont des chaînes brutes. *Recommandation :* au J2, écrivez un script de mise en forme canonique (liste d'articles systématique, schéma Pydantic, montants convertis en entiers) et calculez l'exactitude sur la chaîne brute *et* sur la valeur normalisée.

**13. Avec 100 reçus de test, les intervalles sont larges.** *Raison :* pour une exactitude de 90 % sur 100 documents, l'IC à 95 % fait environ ±5,9 points (calcul binomial fait par nos soins). Un écart de 2 à 3 points entre petit et grand modèle ne sera probablement pas significatif ([Miller 2024](https://arxiv.org/abs/2411.00640)). *Recommandation :* annoncez cette limite et faites une analyse de puissance. Évaluez en décodage glouton (température 0) pour que la seule variance vienne de l'échantillon de documents.

**14. McNemar ne s'applique qu'aux issues binaires par document ; le reste passe par un bootstrap apparié.** *Raison :* McNemar compare des paires de résultats binaires ([Dietterich](https://pubmed.ncbi.nlm.nih.gov/9744903/)). Le F1 des lignes et l'exactitude moyenne ne sont pas binaires, et les champs d'un même reçu sont corrélés ([Miller](https://arxiv.org/abs/2411.00640)). *Recommandation :* utilisez McNemar pour « JSON valide oui/non », « reçu entièrement correct » ou « `total` correct ». Pour les autres métriques, faites un bootstrap apparié **par document** qui recalcule la *différence* entre modèles à chaque tirage (`paired=True`, ou un vecteur d'indices de documents, avec `percentile` en repli si BCa est instable) ([SciPy](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.bootstrap.html)). Mentionnez le problème des comparaisons multiples (Holm), faute de source vérifiée dans ce lot.

**15. La porte de CI doit être un test de non-infériorité.** *Raison :* exiger « nouveau ≥ production » sur l'estimation ponctuelle rejette des modèles équivalents à cause du bruit. À l'inverse, « McNemar non significatif » laisse passer de vraies régressions faute de puissance. Un résultat non significatif ne prouve pas l'égalité ([Tango](https://www.site.uottawa.ca/~nat/Courses/csi5388/Tango.paired.pdf)). *Recommandation :* fixez la marge Δ **avant** de voir les résultats (par exemple 2 points d'exactitude par champ). Déployez si la borne inférieure de l'IC bootstrap apparié unilatéral à 95 % de la différence (nouveau − production) dépasse −Δ. Ajoutez des seuils absolus (par exemple ≥ 99 % de JSON valide sans contrainte). La « production » est l'alias `@champion` de MLflow ([MLflow](https://mlflow.org/docs/latest/ml/model-registry/)), ou une révision HF stockée dans le dépôt si la CI ne peut pas joindre le serveur MLflow.

**16. La contamination par CORD est plausible, surtout pour le professeur.** *Raison :* CORD est public depuis 2019 sur GitHub et sur HF, et la contamination gonfle les scores sans pouvoir se mesurer facilement de l'extérieur ([Sainz 2023](https://aclanthology.org/2023.findings-emnlp.722/)). Si le professeur a vu le test, la baseline « grand modèle » est surévaluée. *Recommandation :* faites un test de mémorisation simple (donner le début d'un reçu de test et voir si le modèle complète le reste mot pour mot) et signalez la limite dans la carte de modèle. Le remède classique, un petit test privé de 30 à 50 reçus, **contredit votre règle « aucune annotation manuelle »**. À vous d'arbitrer : une heure d'annotation renforcerait nettement la crédibilité des résultats.

### Optimisation et service

**17. Q8_0 par défaut ; Q4_K_M avec imatrix, à valider sur l'exactitude par champ.** *Raison :* Q8_0 est quasiment sans perte (KLD de 0,0014 sur LLaMA-3-8B), Q4_K_M nettement moins (0,0313) ([perplexity](https://github.com/ggml-org/llama.cpp/blob/master/tools/perplexity/README.md)). Les modèles de moins de 2B sont plus fragiles, et la perplexité ne prédit pas la conservation des capacités ([Singh 2026](https://arxiv.org/abs/2610.04403)). Les GGUF officiels de Qwen2.5-1.5B pèsent 1,89 Go en q8_0 et 1,12 Go en q4_K_M ([Qwen GGUF](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF)) : la RAM n'est pas le problème. *Recommandation :* calculez l'imatrix sur des reçus du domaine, pas sur WikiText. Comparez F16, Q8_0, Q5_K_M et Q4_K_M sur l'exactitude par champ, en particulier les montants.

**18. Le GBNF ne gère qu'un sous-ensemble de JSON Schema, ignore le reste en silence et impose l'ordre des clés.** *Raison :* les fonctions non prises en charge sont ignorées sans message, `additionalProperties` vaut `false` et le schéma n'est pas injecté dans le prompt ([grammars](https://github.com/ggml-org/llama.cpp/blob/master/grammars/README.md)). *Recommandation :* gardez un schéma simple, sans `$ref` imbriqués ni `minimum` sur des décimaux. Utilisez **le même ordre de clés** dans les données d'entraînement et dans le schéma (sinon la grammaire force un ordre que le modèle n'a pas appris ; mécanisme déduit, non mesuré), et le même prompt à l'entraînement et à l'inférence. Testez llguidance si vous voulez des erreurs explicites.

**19. Mesurez le taux de JSON valide sans contrainte, et fondez le repli sur des contrôles sémantiques.** *Raison :* avec `--json-schema`, la sortie est presque toujours syntaxiquement valide ([llama-server](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md)), donc un repli déclenché par une « sortie invalide » ne servira presque jamais. Une grammaire garantit la forme, pas la justesse : un Q4 peut produire un JSON valide avec un total faux. *Recommandation :* construisez une matrice {avec, sans grammaire} × {niveaux de quantification} sur l'exactitude, le taux de JSON valide et la latence. En production, déclenchez le repli sur la validation Pydantic et la cohérence arithmétique. Comptez le taux de repli dans le coût pour 1 000 documents. Le repli vers Groq gratuit est lui aussi soumis au quota journalier.

**20. Le grand modèle n'est pas cher en dollars : fondez l'argument sur autre chose.** *Raison :* au tarif payant de Groq (0,33 $ par million de tokens en entrée, 0,71 $ en sortie, [Groq models](https://console.groq.com/docs/models)), 1 000 reçus à 600 tokens d'entrée et 300 de sortie coûtent environ **0,41 $** hors tokens de raisonnement (calcul fait par nos soins). *Recommandation :* présentez le gain du petit modèle en latence, en indépendance vis-à-vis d'un fournisseur et de ses quotas, en confidentialité (les reçus restent en interne) et en coût marginal sur une infrastructure déjà payée. Gardez le chiffre en dollars honnête : c'est un bon point d'entretien.

### Déploiement

**21. L'octroi gratuit d'Azure Container Apps représente environ 25 heures actives par mois, et le démarrage à froid se mesure à part.** *Raison :* 180 000 vCPU-s et 360 000 GiB-s par mois ([Azure pricing](https://azure.microsoft.com/en-us/pricing/details/container-apps/)) donnent environ 25 h actives à 2 vCPU / 4 GiB, et environ 12,5 h à 4 vCPU / 8 GiB (calcul fait par nos soins). Un environnement « Consumption only » plafonne à 2 vCPU / 4 Gi ([Learn](https://learn.microsoft.com/en-us/azure/container-apps/containers)). La règle HTTP par défaut est de 10 requêtes simultanées, et la documentation ne dit rien de la latence au démarrage à froid ([Learn](https://learn.microsoft.com/en-us/azure/container-apps/scale-app)). *Recommandation :* gardez `minReplicas = 0`. Mesurez la latence à froid **séparément** du p50/p95 à chaud. Alignez `concurrentRequests` sur `--parallel` (par exemple 2). Faites tourner le test de charge Locust brièvement. Le tutoriel officiel passe par Azure Container Registry, dont le coût n'a pas été vérifié : une image publique sur ghcr.io est une piste à confirmer. Estimez le coût pour 1 000 documents ainsi : latence moyenne × vCPU alloués → vCPU-secondes → part de l'octroi gratuit.

**22. HF Spaces n'est plus une solution gratuite pour une API Docker, et Azure for Students exige d'être étudiant à temps plein.** *Raison :* la doc actuelle réserve la création de Spaces Gradio et Docker aux plans payants ([HF Spaces](https://huggingface.co/docs/hub/spaces-overview)). Azure for Students (100 $ sans carte bancaire) est réservé aux étudiants à temps plein inscrits avec une adresse de leur établissement ([Azure for Students](https://azure.microsoft.com/en-us/free/students)). *Recommandation :* vérifiez votre éligibilité avant le J11. Sinon, prévoyez le compte Azure standard, qui demande en général une carte bancaire (non vérifié), et gardez le Hub HF comme vitrine du modèle, pas de l'API. Laissez le dépôt GitHub **public** : les runners standards y sont gratuits ([GitHub Docs](https://docs.github.com/en/billing/managing-billing-for-your-products/managing-billing-for-github-actions/about-billing-for-github-actions)). Mettez en cache le GGUF dans la CI pour que la porte d'évaluation reste rapide.

---

## Limites de cette recherche

Le proxy de l'environnement bloquait l'accès direct à huggingface.co, à l'API GitHub et aux pages Kaggle rendues en JavaScript. Plusieurs pages ont donc été lues via des copies en cache datées de septembre à décembre 2026, et aucune ligne réelle de CORD v2 n'a pu être inspectée. **Les dates de dernier commit ne sont vérifiées par `git clone` que pour PEFT, TRL, LLMs-from-scratch, microsoft/LoRA et llama.cpp.** Celle de Locust vient de l'API GitHub. Pour clovaai/cord, clovaai/donut, rossumai/docile et nlpaug, l'activité est estimée d'après les README, les nombres de commits ou PyPI. Les chiffres Kaggle de 30 h par semaine et 12 h par session viennent d'une source secondaire. La page des quotas Groq n'est pas datée, et la prise en compte des tokens de raisonnement n'est pas confirmée. Certaines venues de publication (Findings ACL 2023, ICLR 2024, ACL 2023, ECCV 2022) sont indiquées de mémoire par les chercheurs et signalées comme telles. La référence 35 (Tango) pointe vers une copie hébergée sur un site de cours. Les préprints de 2026 (17, 25) ne sont pas relus par des pairs. Plusieurs références candidates ont été écartées faute d'avoir été ouvertes : MiniLLM, distilabel, spécification GGUF, Berg-Kirkpatrick et al. 2012 (contenu non vérifié). La lecture des conditions Groq est une interprétation, pas un avis juridique.

## Conclusion

La recherche déplace le centre de gravité du projet. Le plus difficile n'est pas l'entraînement mais la **mesure** : avec 100 reçus de test, un format indonésien, un texte OCR annoté et une contamination plausible du professeur, la valeur démonstrative tient à l'honnêteté du protocole. Cela passe par une porte de non-infériorité avec Δ fixé d'avance, un bootstrap par document, un appariement explicite des articles, un taux de JSON valide mesuré sans grammaire et une mesure du bruit du professeur contre l'annotation de référence. Un recruteur ML Engineer retiendra davantage un tableau d'IC bien construit qu'un gain d'exactitude non significatif.

Deux constats changent aussi le récit du README. D'abord, le grand modèle coûte environ 0,41 $ pour 1 000 reçus au tarif payant de Groq : l'argument « coût » doit céder la place à la latence, à l'indépendance vis-à-vis des quotas et à la confidentialité. Ensuite, la distillation est surtout démonstrative là où une vérité existe déjà. Sa vraie valeur apparaît quand on quantifie ce que coûte un professeur imparfait. Présenté ainsi, le projet ne dit plus seulement « j'ai remplacé un LLM », mais « je sais quand et à quel prix on peut le remplacer ».
