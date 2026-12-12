# Références

Sources utilisées dans le projet, et ce que chacune y a apporté. Les « ref N » du
[journal des décisions](decisions.md) renvoient à ces numéros.

## Modèles et données
1. **CORD**, Park et al., 2019. [Article](https://openreview.net/pdf?id=SJl3z659UH),
   [CORD v2](https://huggingface.co/datasets/naver-clova-ix/cord-v2). Reçus indonésiens annotés :
   données réelles et jeux de validation et de test.
2. **Qwen2.5-1.5B-Instruct**, Qwen. [Modèle](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct).
   L'élève.
3. **gpt-oss-120b**, OpenAI. [Modèle](https://huggingface.co/openai/gpt-oss-120b). Le professeur,
   appelé chez Groq.

## Distillation et données d'entraînement
4. **Distilling Step-by-Step**, Hsieh et al., 2023. [Article](https://arxiv.org/abs/2305.02301).
   Un petit modèle spécialisé peut dépasser un grand modèle sur une tâche ciblée.
5. **UniversalNER**, Zhou et al., 2023. [Article](https://arxiv.org/abs/2308.03279). Même démarche
   pour l'extraction d'entités : étiquetage par un LLM, puis fine-tuning d'un petit modèle.
6. **Form Attacks**, Xue et al., 2021. [Article](https://arxiv.org/abs/2110.04413). Perturbations
   qui dégradent l'extraction de champs, dont l'ordre du texte : types de bruit simulés.
7. **From Pixels to Pairs**, Anvari, 2026. [Article](https://arxiv.org/abs/2609.17538). Un bon score
   sur texte propre prédit mal la tenue sur un texte d'OCR réel : test bruité à part.
8. **NLP Evaluation in Trouble**, Sainz et al., 2023.
   [Article](https://aclanthology.org/2023.findings-emnlp.722/). Contamination des benchmarks : test
   de mémorisation sur le modèle de base.

## LoRA et entraînement
9. **LoRA**, Hu et al., 2021. [Article](https://arxiv.org/abs/2106.09685). Principe de l'adapter
   codé à la main : A aléatoire, B à zéro, mise à l'échelle alpha / r.
10. **LoRA Without Regret**, Schulman et Thinking Machines, 2025.
    [Billet](https://thinkingmachines.ai/blog/lora/). Cibler toutes les couches linéaires, learning
    rate plus élevé qu'en fine-tuning complet.
11. **Mixed precision training**, Hugging Face.
    [Documentation](https://huggingface.co/docs/transformers/mixed_precision_training). fp16 sur un
    GPU T4, qui ne gère pas bf16.
12. **Retrait du P100**, Kaggle, 2026.
    [Annonce](https://www.kaggle.com/discussions/product-announcements/735239). Choix du T4.
13. **Rate limits**, Groq. [Documentation](https://console.groq.com/docs/rate-limits). Rythme de
    l'étiquetage par le professeur.

## Évaluation
14. **Donut**, Kim et al., 2021. [Article](https://arxiv.org/abs/2111.15664),
    [code](https://github.com/clovaai/donut/blob/master/donut/util.py). F1 et TED-acc, réécrits et
    comparés à l'original.
15. **Approximate Statistical Tests**, Dietterich, 1998.
    [Article](https://pubmed.ncbi.nlm.nih.gov/9744903/). Test de McNemar sur les reçus corrects.
16. **scipy.stats.bootstrap**, SciPy.
    [Documentation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.bootstrap.html).
    Intervalles de confiance.

## Quantification et service
17. **llama.cpp**, ggml-org. [Quantification](https://github.com/ggml-org/llama.cpp/blob/master/tools/quantize/README.md),
    [grammaires](https://github.com/ggml-org/llama.cpp/blob/master/grammars/README.md),
    [serveur](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md). Export GGUF,
    décodage contraint par un JSON Schema et exécution sur CPU.
18. **FastAPI**. [Documentation](https://fastapi.tiangolo.com/). L'API.
19. **Tesseract.js**. [Dépôt](https://github.com/naptha/tesseract.js). Lecture des photos dans le
    navigateur, pour la page de démo.
20. **Locust**. [Documentation](https://docs.locust.io/en/stable/). Test de charge.
21. **Azure Container Apps**, Microsoft.
    [Mise à l'échelle](https://learn.microsoft.com/en-us/azure/container-apps/scale-app). Déploiement
    de 0 à 1 réplica.
