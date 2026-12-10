import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell
def _():
    import json
    import math

    import altair as alt
    import marimo as mo
    import pandas as pd
    from transformers import AutoTokenizer

    from receipt_distill.donnees.cord import charger
    from receipt_distill.eleve import CONSIGNE
    from receipt_distill.professeur import messages
    from receipt_distill.schema import ExtractionBrute

    return (
        AutoTokenizer,
        CONSIGNE,
        ExtractionBrute,
        alt,
        charger,
        json,
        math,
        messages,
        mo,
        pd,
    )


@app.cell
def _(mo):
    mo.md(r"""
    # Contrôle du jeu d'entraînement

    Dernier regard sur les données avant de dépenser du quota Kaggle : de quoi est fait le jeu,
    quelle longueur font les séquences, en quoi les deux variantes diffèrent, et ce que la
    décontamination a retiré. Ce notebook constate ; toute correction se décide à part.

    Les données viennent de `uv run poe entrainement-donnees`.
    """)
    return


@app.cell
def _(charger, json, mo):
    # chargement : les deux variantes, la validation et le manifeste
    racine = mo.notebook_dir().parent / "data"
    dossier = racine / "entrainement"

    def lire(chemin):
        """Lit un fichier JSONL."""
        return [json.loads(ligne) for ligne in chemin.read_text(encoding="utf-8").splitlines()]

    jeux = {
        nom: lire(dossier / f"{nom}.jsonl") for nom in ("distillation", "reference", "validation")
    }
    manifeste = json.loads((dossier / "manifeste.json").read_text(encoding="utf-8"))

    # textes d'origine, pour revoir les paires retirées
    textes = {
        r["id"]: r["texte"]
        for p in ("train", "validation", "test")
        for r in charger(racine / "cord", p)
    }
    textes |= {r["id"]: r["texte"] for r in lire(racine / "synthetique" / "synthetique.jsonl")}
    mo.md(", ".join(f"**{nom}** : {len(e)} exemples" for nom, e in jeux.items()))
    return jeux, manifeste, textes


@app.cell
def _(mo):
    mo.md(r"""
    ## 1. De quoi est fait le jeu ?

    Objectif décidé : environ moitié réel (CORD étiqueté par le professeur et ses copies
    bruitées), moitié synthétique. Les deux variantes ont les mêmes textes : seules les cibles
    du réel changent.
    """)
    return


@app.cell
def _(alt, jeux, manifeste, mo, pd):
    # effectifs par source, après décontamination
    effectifs = pd.DataFrame(
        [
            {"variante": nom, "source": e["source"]}
            for nom in ("distillation", "reference")
            for e in jeux[nom]
        ]
    )
    part_reel = (
        effectifs.query("variante == 'distillation'")["source"].str.startswith("reel").mean()
    )
    retires = manifeste["bilan"]["decontamination"]["exemples_retires"]
    mo.vstack(
        [
            alt.Chart(effectifs)
            .mark_bar()
            .encode(
                x=alt.X("count():Q", title="Exemples"),
                y=alt.Y("variante:N", title=None),
                color=alt.Color("source:N", title=None),
            )
            .properties(width=560, height=90),
            mo.md(
                f"Part du réel : **{part_reel:.0%}**. Retirés par la décontamination : "
                + ", ".join(f"{n} {s}" for s, n in retires.items())
                + "."
            ),
        ]
    )
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 2. Quelle longueur font les séquences ?

    Longueur en tokens Qwen d'une séquence complète, telle que le modèle la verra :
    chat template, consigne, texte du reçu, réponse et `<|im_end|>` final.
    La longueur maximale décidée est **1 024 tokens** ; les exemples plus longs seront exclus
    par le script d'entraînement, jamais tronqués. Le guide de référence conseille de la
    placer au-dessus du p95 des données.
    """)
    return


@app.cell
def _(AutoTokenizer, CONSIGNE, jeux, messages, pd):
    # tokenisation avec le chat template de Qwen (tokenizer lu dans le cache local)
    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct")
    longueur_consigne = len(tokenizer(CONSIGNE)["input_ids"])

    def longueurs(exemple):
        """Tokens de la séquence complète et de la seule réponse."""
        conversation = messages(CONSIGNE, exemple["texte"]) + [
            {"role": "assistant", "content": exemple["cible"]}
        ]
        sequence = tokenizer.apply_chat_template(conversation, tokenize=True)
        if not isinstance(sequence, list):  # selon la version, un dictionnaire de tenseurs
            sequence = sequence["input_ids"]
        return len(sequence), len(tokenizer(exemple["cible"])["input_ids"])

    tailles = pd.DataFrame(
        [
            {
                "variante": nom,
                "id": e["id"],
                "source": e["source"],
                **dict(zip(("sequence", "reponse"), longueurs(e), strict=True)),
            }
            for nom, exemples in jeux.items()
            for e in exemples
        ]
    )
    return longueur_consigne, tailles


@app.cell
def _(longueur_consigne, mo, tailles):
    # résumé : quantiles et exemples au-delà de 1 024 tokens
    resume = (
        tailles.groupby(["variante", "source"])["sequence"]
        .describe(percentiles=[0.5, 0.95])[["count", "50%", "95%", "max"]]
        .astype(int)
        .rename(columns={"count": "exemples", "50%": "p50", "95%": "p95"})
    )
    resume["> 1024"] = (
        tailles.assign(long=tailles["sequence"] > 1024)
        .groupby(["variante", "source"])["long"]
        .sum()
    )
    mo.vstack(
        [
            mo.md(f"Consigne seule : **{longueur_consigne} tokens**."),
            mo.ui.table(resume.reset_index(), selection=None),
        ]
    )
    return


@app.cell
def _(alt, tailles):
    # distribution des longueurs, limite de 1 024 tokens en rouge
    distillation_seule = tailles.query("variante == 'distillation'")
    histogramme = (
        alt.Chart(distillation_seule)
        .mark_bar(opacity=0.7)
        .encode(
            x=alt.X(
                "sequence:Q",
                bin=alt.Bin(step=32),
                title="Tokens par séquence (variante distillation)",
            ),
            y=alt.Y("count():Q", title="Exemples", stack=True),
            color=alt.Color("source:N", title=None),
        )
    )
    limite = alt.Chart().mark_rule(color="red", strokeDash=[4, 4]).encode(x=alt.datum(1024))
    (histogramme + limite).properties(width=600, height=260)
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 3. En quoi le professeur s'écarte-t-il de la référence ?

    Sur la partie réelle, chaque texte a deux cibles : celle du professeur (variante
    distillation) et celle de l'annotation CORD (variante référence). L'ablation mesurera
    l'effet de ces écarts ; voici où ils se trouvent. Un écart n'est pas forcément une erreur
    du professeur : CORD a ses propres conventions et quelques fautes d'annotation.
    """)
    return


@app.cell
def _(ExtractionBrute, alt, jeux, mo, pd):
    # comparaison champ par champ des deux cibles d'un même texte
    def aspects(x):
        """Valeurs comparées : champs de totaux, puis articles vus sous plusieurs angles."""
        champs = x.model_dump(exclude={"articles"})
        return champs | {
            "articles : nombre": len(x.articles),
            "articles : noms": sorted(a.nom or "" for a in x.articles),
            "articles : prix": sorted(a.prix or "" for a in x.articles),
            "articles : quantités": sorted(a.quantite or "" for a in x.articles),
            "articles : sous-articles": sorted(len(a.sous_articles) for a in x.articles),
        }

    reference_par_id = {e["id"]: e for e in jeux["reference"]}
    lignes_ecarts = []
    for _e in jeux["distillation"]:
        if not _e["source"].startswith("reel"):
            continue
        _prof = aspects(ExtractionBrute.model_validate_json(_e["cible"]))
        _ref = aspects(ExtractionBrute.model_validate_json(reference_par_id[_e["id"]]["cible"]))
        lignes_ecarts += [
            {"id": _e["id"], "source": _e["source"], "aspect": a, "ecart": _prof[a] != _ref[a]}
            for a in _prof
        ]
    ecarts = pd.DataFrame(lignes_ecarts)
    identiques = 1 - ecarts.groupby("id")["ecart"].any().mean()
    mo.vstack(
        [
            mo.md(f"Exemples réels dont les deux cibles sont identiques : **{identiques:.0%}**."),
            alt.Chart(ecarts.groupby("aspect", as_index=False)["ecart"].mean())
            .mark_bar()
            .encode(
                x=alt.X(
                    "ecart:Q",
                    title="Part des exemples réels où les cibles diffèrent",
                    axis=alt.Axis(format="%"),
                ),
                y=alt.Y("aspect:N", title=None, sort="-x"),
            )
            .properties(width=480),
        ]
    )
    return ecarts, reference_par_id


@app.cell
def _(ecarts, mo):
    # choix d'un exemple pour voir les deux cibles côte à côte
    choix_ecart = mo.ui.dropdown(
        sorted(ecarts.loc[ecarts["ecart"], "id"].unique()), label="Exemple où les cibles diffèrent"
    )
    mo.output.replace(choix_ecart)
    return (choix_ecart,)


@app.cell
def _(choix_ecart, jeux, json, mo, reference_par_id):
    # texte du reçu, cible du professeur et cible de référence
    def jolie(cible):
        """Cible indentée, pour la lecture."""
        return mo.md(f"```json\n{json.dumps(json.loads(cible), indent=1, ensure_ascii=False)}\n```")

    if choix_ecart.value is None:
        _vue = mo.md("_Choisir un exemple._")
    else:
        _d = next(e for e in jeux["distillation"] if e["id"] == choix_ecart.value)
        _vue = mo.hstack(
            [
                mo.vstack([mo.md("**Texte**"), mo.md(f"```\n{_d['texte']}\n```")]),
                mo.vstack([mo.md("**Professeur**"), jolie(_d["cible"])]),
                mo.vstack(
                    [mo.md("**Référence CORD**"), jolie(reference_par_id[_d["id"]]["cible"])]
                ),
            ],
            widths="equal",
        )
    mo.output.replace(_vue)
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 4. Qu'a retiré la décontamination ?

    Une paire = un reçu de validation ou de test et un reçu d'entraînement de même commande :
    mêmes montants, noms d'articles similaires à 90 % au moins. La similarité des textes,
    elle, n'a pas servi à décider : elle montre seulement que la plupart des paires sont
    le même ticket, relu à l'identique ou presque.
    """)
    return


@app.cell
def _(alt, manifeste, mo, pd):
    # paires détectées : similarité des noms et des textes
    paires = pd.DataFrame(manifeste["bilan"]["decontamination"]["paires"])
    paires["partie"] = paires["evaluation"].str.split("-").str[0]
    mo.vstack(
        [
            alt.Chart(paires)
            .mark_circle(size=70, opacity=0.7)
            .encode(
                x=alt.X("texte:Q", title="Similarité des textes", scale=alt.Scale(zero=False)),
                y=alt.Y(
                    "noms:Q", title="Similarité des noms d'articles", scale=alt.Scale(zero=False)
                ),
                color=alt.Color("partie:N", title=None),
                tooltip=["evaluation", "entrainement", "noms", "texte"],
            )
            .properties(width=480, height=260),
            mo.ui.table(paires.sort_values("texte", ascending=False), selection=None, page_size=10),
        ]
    )
    return (paires,)


@app.cell
def _(mo, paires):
    # choix d'une paire à revoir
    choix_paire = mo.ui.dropdown(
        {
            f"{p.evaluation} / {p.entrainement} (texte {p.texte})": i
            for i, p in enumerate(paires.itertuples())
        },
        label="Paire",
    )
    mo.output.replace(choix_paire)
    return (choix_paire,)


@app.cell
def _(choix_paire, mo, paires, textes):
    # les deux textes côte à côte ; une copie bruitée est montrée par son original
    if choix_paire.value is None:
        _vue = mo.md("_Choisir une paire._")
    else:
        _p = paires.iloc[choix_paire.value]
        _origine = _p["entrainement"].removesuffix("-b")
        _note = " (original de la copie bruitée)" if _origine != _p["entrainement"] else ""
        _vue = mo.hstack(
            [
                mo.vstack(
                    [
                        mo.md(f"**{_p['evaluation']}**"),
                        mo.md(f"```\n{textes[_p['evaluation']]}\n```"),
                    ]
                ),
                mo.vstack(
                    [mo.md(f"**{_origine}**{_note}"), mo.md(f"```\n{textes[_origine]}\n```")]
                ),
            ],
            widths="equal",
        )
    mo.output.replace(_vue)
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 5. À quoi ressemblera le learning rate ?

    Aperçu du schedule avec le vrai nombre de steps : warmup linéaire, puis décroissance
    en cosinus. Les valeurs par défaut sont celles envisagées pour le LoRA (pic de 2e-4,
    batch effectif de 16, 3 epochs, 5 % de warmup) ; elles seront fixées avec les
    décisions du LoRA, et ce calcul sera remplacé par celui du script d'entraînement.
    """)
    return


@app.cell
def _(mo):
    # réglages du schedule
    pic = mo.ui.dropdown({"1e-4": 1e-4, "2e-4": 2e-4, "4e-4": 4e-4}, value="2e-4", label="Pic")
    lot = mo.ui.slider(4, 64, step=4, value=16, label="Batch effectif")
    epoques = mo.ui.slider(1, 5, value=3, label="Epochs")
    echauffement = mo.ui.slider(0, 20, value=5, label="Warmup (%)")
    mo.hstack([pic, lot, epoques, echauffement])
    return echauffement, epoques, lot, pic


@app.cell
def _(alt, echauffement, epoques, lot, math, mo, pd, pic, tailles):
    # steps d'optimisation, calculés sur les exemples gardés (1 024 tokens au plus)
    gardes = int((tailles.query("variante == 'distillation'")["sequence"] <= 1024).sum())
    pas_par_epoque = math.ceil(gardes / lot.value)
    total = pas_par_epoque * epoques.value
    pas_echauffement = max(1, round(total * echauffement.value / 100))

    def taux(pas):
        """Warmup linéaire, puis cosinus jusqu'à zéro."""
        if pas < pas_echauffement:
            return pic.value * (pas + 1) / pas_echauffement
        avance = (pas - pas_echauffement) / max(1, total - pas_echauffement)
        return pic.value * 0.5 * (1 + math.cos(math.pi * avance))

    calendrier = pd.DataFrame({"pas": range(total), "taux": [taux(p) for p in range(total)]})
    mo.vstack(
        [
            mo.md(
                f"**{gardes}** exemples gardés, **{pas_par_epoque}** steps par epoch, "
                f"**{total}** steps au total, dont **{pas_echauffement}** de warmup."
            ),
            alt.Chart(calendrier)
            .mark_line()
            .encode(
                x=alt.X("pas:Q", title="Steps d'optimisation"),
                y=alt.Y("taux:Q", title="Learning rate", axis=alt.Axis(format=".0e")),
            )
            .properties(width=600, height=220),
        ]
    )
    return


if __name__ == "__main__":
    app.run()
