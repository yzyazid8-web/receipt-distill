import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell
def _():
    import random
    from collections import Counter

    import altair as alt
    import marimo as mo
    import pandas as pd

    from receipt_distill.donnees.cord import charger
    from receipt_distill.donnees.exploration import controles
    from receipt_distill.donnees.normalisation import CHAMPS_CORD, depuis_cord
    from receipt_distill.donnees.vocabulaire import disposition, style_montant

    return (
        CHAMPS_CORD,
        Counter,
        alt,
        charger,
        controles,
        depuis_cord,
        disposition,
        mo,
        pd,
        random,
        style_montant,
    )


@app.cell
def _(mo):
    mo.md(r"""
    # Controle des reçus synthétiques

    Les reçus synthétiques ressemblent-ils aux vrais ? On compare **CORD train** (réel) et le
    **synthétique**, puis on regarde de près ce que fait le **bruit**. Ce notebook constate :
    un écart net donnera lieu à une correction du générateur, décidée à part.

    Les données viennent de `uv run poe extraire-cord` et `uv run poe synthetique`.
    """)
    return


@app.cell
def _(charger, depuis_cord, mo):
    # chargement : réel, synthétique et copies bruitées
    racine = mo.notebook_dir().parent / "data"
    sources = {
        "CORD train": charger(racine / "cord", "train"),
        "synthétique": charger(racine / "synthetique", "synthetique"),
        "CORD train bruité": charger(racine / "synthetique", "cord_train_bruite"),
        "synthétique bruité": charger(racine / "synthetique", "synthetique_bruite"),
    }
    # extraction brute attendue de chaque reçu (cible du modèle)
    bruts = {nom: [depuis_cord(r["gt_parse"])[0] for r in recs] for nom, recs in sources.items()}
    reel, synth = "CORD train", "synthétique"
    mo.md(" ; ".join(f"**{nom}** : {len(recs)} reçus" for nom, recs in sources.items()))
    return bruts, reel, sources, synth


@app.cell
def _(mo):
    mo.md(r"""
    ## 1. Quelle longueur en tokens ?

    Texte d'entrée et cible (JSON compact de l'extraction brute), avec le tokenizer de
    Qwen2.5. La consigne (environ 150 tokens) s'ajoute à la séquence. La limite fixée pour
    l'entraînement est de **1 024 tokens**.
    """)
    return


@app.cell
def _(alt, bruts, mo, pd, sources):
    from transformers import AutoTokenizer

    # le tokenizer seul (déjà en cache depuis l'EDA), sans le modèle
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct")
    longueurs = pd.DataFrame(
        [
            {
                "source": nom,
                "entree": len(tok(r["texte"])["input_ids"]),
                "cible": len(tok(b.model_dump_json())["input_ids"]),
            }
            for nom, recs in sources.items()
            for r, b in zip(recs, bruts[nom], strict=True)
        ]
    )
    longueurs["sequence"] = longueurs["entree"] + longueurs["cible"] + 150
    resume_longueurs = (
        longueurs.groupby("source", sort=False)["sequence"]
        .describe(percentiles=[0.5, 0.99])[["50%", "99%", "max"]]
        .round(0)
        .assign(
            **{
                "plus de 1 024": longueurs.groupby("source", sort=False)["sequence"].apply(
                    lambda s: f"{(s > 1024).mean():.1%}"
                )
            }
        )
    )
    mo.vstack(
        [
            resume_longueurs,
            alt.Chart(longueurs)
            .transform_density("sequence", groupby=["source"], as_=["sequence", "densite"])
            .mark_line()
            .encode(
                x=alt.X("sequence:Q", title="Tokens par séquence"),
                y=alt.Y("densite:Q", title=None, axis=None),
                color=alt.Color("source:N", title=None),
            )
            .properties(height=220),
        ]
    )
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 2. Les champs ont-ils les bonnes fréquences ?

    Part des reçus où chaque champ est présent, plus les sous-articles et les prix
    unitaires imprimés (part des articles).
    """)
    return


@app.cell
def _(CHAMPS_CORD, bruts, pd, reel, synth):
    def frequences(liste):
        """Part des reçus où chaque champ est présent, et part des articles avec prix unitaire."""
        n = len(liste)
        articles = [a for b in liste for a in b.articles]
        lignes = {c: sum(getattr(b, c) is not None for b in liste) / n for c in CHAMPS_CORD}
        lignes["sous-articles (reçus)"] = (
            sum(any(a.sous_articles for a in b.articles) for b in liste) / n
        )
        lignes["prix unitaire (articles)"] = sum(
            a.prix_unitaire is not None for a in articles
        ) / len(articles)
        return pd.Series(lignes)

    presence = pd.DataFrame({reel: frequences(bruts[reel]), synth: frequences(bruts[synth])})
    presence["écart (points)"] = (presence[synth] - presence[reel]) * 100
    presence.style.format({reel: "{:.1%}", synth: "{:.1%}", "écart (points)": "{:+.1f}"})
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 3. Combien d'articles par reçu ?
    """)
    return


@app.cell
def _(alt, bruts, mo, pd, reel, synth):
    nombres = pd.DataFrame(
        [{"source": nom, "articles": len(b.articles)} for nom in (reel, synth) for b in bruts[nom]]
    )
    mo.vstack(
        [
            nombres.groupby("source", sort=False)["articles"]
            .describe(percentiles=[0.5, 0.9])[["mean", "50%", "90%", "max"]]
            .round(1),
            alt.Chart(nombres)
            .mark_bar(opacity=0.7)
            .encode(
                x=alt.X("articles:O", title="Nombre d'articles"),
                y=alt.Y("count():Q", title="Reçus", stack=None),
                color=alt.Color("source:N", title=None),
                xOffset="source:N",
            )
            .properties(height=220),
        ]
    )
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 4. Dispositions des articles et styles des montants

    La disposition d'un reçu est la plus fréquente parmi ses articles ; le style est celui
    du total (mêmes fonctions que le vocabulaire).
    """)
    return


@app.cell
def _(Counter, bruts, disposition, pd, reel, sources, style_montant, synth):
    def repartition(nom, mesure):
        """Répartition d'une mesure par reçu, en part des reçus où elle est définie."""
        valeurs = Counter(
            v for r, b in zip(sources[nom], bruts[nom], strict=True) if (v := mesure(r, b))
        )
        return pd.Series(valeurs) / sum(valeurs.values())

    def dispo(r, b):
        lignes = r["texte"].split("\n")
        trouvees = Counter(d for a in b.articles if (d := disposition(lignes, a)))
        return trouvees.most_common(1)[0][0] if trouvees else None

    def style(r, b):
        return style_montant(b.total)

    tableaux = {
        titre: pd.DataFrame({nom: repartition(nom, f) for nom in (reel, synth)})
        .fillna(0)
        .sort_values(reel, ascending=False)
        .style.format("{:.1%}")
        for titre, f in (("disposition", dispo), ("style du total", style))
    }
    tableaux["disposition"]
    return (tableaux,)


@app.cell
def _(tableaux):
    tableaux["style du total"]
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 5. Cohérence arithmétique

    Le réel est cohérent à environ 90 % (remises par article, prix TTC…) ; le synthétique doit
    l'être à 100 %, hors sous-articles payants que `controles` ne compte pas. **Écart voulu** :
    les incohérences réelles viennent des 800 reçus de CORD.
    """)
    return


@app.cell
def _(controles, pd, reel, sources, synth):
    pd.DataFrame(
        {
            nom: pd.DataFrame([controles(r["gt_parse"]) for r in sources[nom]]).apply(
                lambda s: f"{s.dropna().mean():.1%} sur {s.notna().sum()}"
            )
            for nom in (reel, synth)
        }
    )
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 6. Le bruit, vu de près

    Sur les copies gardées (les copies restées identiques sont écartées) : opérations par
    reçu, remplacements de mots les plus fréquents, puis trois exemples côte à côte.
    """)
    return


@app.cell
def _(Counter, mo, pd, sources):
    bruitees = ("CORD train bruité", "synthétique bruité")
    operations = pd.DataFrame(
        [
            {
                "source": nom,
                "mots": len(r["bruit"]["mots"]),
                "coupures": r["bruit"]["coupures"],
                "fusions": r["bruit"]["fusions"],
                "inversions": r["bruit"]["inversions"],
            }
            for nom in bruitees
            for r in sources[nom]
        ]
    )
    remplacements = Counter(
        f"{mot} → {abime}"
        for nom in bruitees
        for r in sources[nom]
        for mot, abime in r["bruit"]["mots"].items()
    )
    mo.vstack(
        [
            mo.md("**Opérations moyennes par copie gardée :**"),
            operations.groupby("source").mean().round(2),
            mo.md("**Remplacements de mots les plus fréquents :**"),
            pd.Series(dict(remplacements.most_common(10)), name="occurrences").to_frame(),
        ]
    )
    return


@app.cell
def _(mo, random, sources):
    # trois copies bruitées de CORD train, tirées avec une graine fixe, à côté de leur original
    originaux = {r["id"]: r for r in sources["CORD train"]}
    exemples = random.Random(0).sample(sources["CORD train bruité"], 3)

    def bloc(titre, texte):
        return mo.md(f"**{titre}**\n\n```\n{texte}\n```")

    mo.vstack(
        [
            mo.hstack(
                [
                    bloc(
                        r["id"].removesuffix("-b"), originaux[r["id"].removesuffix("-b")]["texte"]
                    ),
                    bloc(r["id"], r["texte"]),
                ],
                widths="equal",
            )
            for r in exemples
        ]
    )
    return


if __name__ == "__main__":
    app.run()
