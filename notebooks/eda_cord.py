import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell
def _():
    import json
    from collections import Counter

    import altair as alt
    import marimo as mo
    import pandas as pd

    from receipt_distill.donnees.cord import charger
    from receipt_distill.donnees.exploration import (
        CHAMPS_TOTAUX,
        articles,
        cause_ecart_articles,
        controles,
        feuilles,
        motif,
        valeur,
    )

    return (
        CHAMPS_TOTAUX,
        Counter,
        alt,
        articles,
        cause_ecart_articles,
        charger,
        controles,
        feuilles,
        json,
        mo,
        motif,
        pd,
        valeur,
    )


@app.cell
def _(mo):
    mo.md(r"""
    # Exploration de CORD

    Chaque section répond à une question qui guide une décision : schéma, normalisation,
    contrôles arithmétiques, longueur des séquences. On explore **train** et **validation** ;
    du **test**, on ne regarde que la taille, pour qu'il reste un juge neutre.

    Les données viennent de `uv run poe extraire-cord` (dossier `data/cord/`).
    """)
    return


@app.cell
def _(charger, mo):
    # chargement des parties explorées
    dossier = mo.notebook_dir().parent / "data" / "cord"
    parties = {p: charger(dossier, p) for p in ("train", "validation")}
    n_test = len(charger(dossier, "test"))
    mo.md(
        f"**Reçus** : train {len(parties['train'])}, validation {len(parties['validation'])}, "
        f"test {n_test}"
    )
    return (parties,)


@app.cell
def _(mo):
    mo.md(r"""
    ## 1. Quels champs sont présents ?

    Part des reçus où chaque champ apparaît. Un champ rare dans le test (100 reçus) ne se
    mesure pas sérieusement : il reste dans le schéma, mais on ne le met pas en avant.
    """)
    return


@app.cell
def _(CHAMPS_TOTAUX, alt, parties, pd, valeur):
    # présence de chaque champ, par partie
    presence = pd.DataFrame(
        {
            p: {
                c: sum(valeur(r["gt_parse"], c) is not None for r in recs) / len(recs)
                for c in CHAMPS_TOTAUX
            }
            for p, recs in parties.items()
        }
    )
    presence_long = presence.reset_index(names="champ").melt(
        "champ", var_name="partie", value_name="part"
    )
    alt.Chart(presence_long).mark_bar().encode(
        x=alt.X("part:Q", axis=alt.Axis(format="%"), title="Part des reçus"),
        y=alt.Y("champ:N", sort="-x", title=None),
        color=alt.Color("partie:N", title=None),
        yOffset="partie:N",
    ).properties(height=420)
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 2. Combien d'articles par reçu, et sous quelle forme ?

    `menu` est une liste quand le reçu a plusieurs articles, un objet seul sinon.
    La normalisation devra toujours produire une liste.
    """)
    return


@app.cell
def _(alt, articles, mo, parties, pd):
    # distribution du nombre d'articles et forme de `menu`
    lignes = []
    for p, recs in parties.items():
        for r in recs:
            lignes.append(
                {
                    "partie": p,
                    "articles": len(articles(r["gt_parse"])),
                    "menu_en_liste": isinstance(r["gt_parse"].get("menu"), list),
                    "sous_articles": sum("sub" in a for a in articles(r["gt_parse"])),
                }
            )
    stats_articles = pd.DataFrame(lignes)
    resume = stats_articles.groupby("partie").agg(
        moyenne=("articles", "mean"),
        mediane=("articles", "median"),
        maximum=("articles", "max"),
        part_menu_en_liste=("menu_en_liste", "mean"),
        part_avec_sous_articles=("sous_articles", lambda s: (s > 0).mean()),
    )
    graphique = (
        alt.Chart(stats_articles)
        .mark_bar()
        .encode(
            x=alt.X("articles:O", title="Nombre d'articles"),
            y=alt.Y("count():Q", title="Reçus"),
            color=alt.Color("partie:N", title=None),
            xOffset="partie:N",
        )
    )
    mo.vstack([resume.round(2), graphique])
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 3. Sous quelle forme sont écrits les montants et les quantités ?

    La **forme** d'une valeur remplace les chiffres par `9` et les lettres par `a`.
    Elle révèle les séparateurs (virgule ou point), les centimes, les signes et préfixes
    (« Rp »), qui fixent les règles de normalisation.
    """)
    return


@app.cell
def _(Counter, feuilles, mo, motif, parties, pd):
    # formes les plus fréquentes, sur l'entraînement
    recs_train = parties["train"]
    formes_montants = Counter(
        motif(v) for r in recs_train for c, v in feuilles(r["gt_parse"]) if c.endswith("price")
    )
    formes_quantites = Counter(
        motif(v)
        for r in recs_train
        for c, v in feuilles(r["gt_parse"])
        if c.startswith("menu") and c.endswith("cnt")
    )

    def table(compteur, nom):
        total = sum(compteur.values())
        df = pd.DataFrame(compteur.most_common(15), columns=[nom, "occurrences"])
        df["part"] = (df["occurrences"] / total).round(3)
        return df

    mo.hstack(
        [
            table(formes_montants, "forme du montant"),
            table(formes_quantites, "forme de la quantité"),
        ]
    )
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 4. La vérité humaine est-elle cohérente ?

    Trois contrôles arithmétiques (lecture naïve des montants) :
    somme des articles = sous-total ; sous-total + taxe + service − remise = total ;
    espèces − total = rendu. Le filtre appliqué au professeur ne peut pas être plus strict
    que la vérité elle-même.
    """)
    return


@app.cell
def _(Counter, cause_ecart_articles, controles, mo, parties, pd):
    # taux de réussite des contrôles et causes des écarts
    taux = pd.DataFrame(
        {
            p: pd.DataFrame([controles(r["gt_parse"]) for r in recs]).apply(
                lambda s: f"{s.dropna().mean():.1%} sur {s.notna().sum()}"
            )
            for p, recs in parties.items()
        }
    )
    causes = Counter(
        c for r in parties["train"] if (c := cause_ecart_articles(r["gt_parse"])) is not None
    )
    mo.vstack(
        [
            taux,
            mo.md("**Écarts « articles ≠ sous-total » sur l'entraînement, par cause :**"),
            pd.Series(causes, name="reçus").to_frame(),
        ]
    )
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 5. Les valeurs à extraire sont-elles dans le texte ?

    Une valeur de la vérité absente du texte OCR ne peut pas être extraite :
    c'est le plafond atteignable par n'importe quel modèle.
    """)
    return


@app.cell
def _(feuilles, parties, pd):
    # part des valeurs présentes mot pour mot dans le texte reconstruit
    pd.Series(
        {
            p: f"{pd.Series([v in r['texte'] for r in recs for _, v in feuilles(r['gt_parse'])]).mean():.1%}"
            for p, recs in parties.items()
        },
        name="valeurs présentes dans le texte",
    ).to_frame()
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 6. Quelle longueur en tokens ?

    Longueur, avec le tokenizer de Qwen2.5, du texte d'entrée et de la cible (JSON compact) :
    elle fixe la longueur maximale des séquences à l'entraînement, et donc la mémoire du T4.
    La consigne (environ 150 tokens) s'y ajoute.
    """)
    return


@app.cell
def _(json, mo, parties, pd):
    from transformers import AutoTokenizer

    # le tokenizer seul (quelques Mo), sans le modèle ni PyTorch
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct")
    longueurs = pd.DataFrame(
        [
            {
                "partie": p,
                "entree": len(tok(r["texte"])["input_ids"]),
                "cible": len(
                    tok(json.dumps(r["gt_parse"], ensure_ascii=False, separators=(",", ":")))[
                        "input_ids"
                    ]
                ),
            }
            for p, recs in parties.items()
            for r in recs
        ]
    )
    longueurs["sequence"] = longueurs["entree"] + longueurs["cible"] + 150
    mo.vstack(
        [
            longueurs.groupby("partie")[["entree", "cible", "sequence"]]
            .describe(percentiles=[0.5, 0.95, 0.99])
            .round(0),
            mo.md(
                f"Séquences de plus de 1 024 tokens : **{(longueurs['sequence'] > 1024).mean():.1%}**"
            ),
        ]
    )
    return


if __name__ == "__main__":
    app.run()
