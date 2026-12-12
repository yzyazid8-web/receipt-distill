import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell
def _():
    import math

    import altair as alt
    import marimo as mo
    import pandas as pd

    from receipt_distill.journal import lire, par_type

    return alt, lire, math, mo, par_type, pd


@app.cell
def _(mo):
    mo.md(r"""
    # Courbes d'entraînement

    Lecture des journaux des runs Kaggle (`journal.jsonl`, un événement validé par ligne).
    Les sorties d'un kernel se téléchargent dans `data/kaggle/entrainement/` ; chaque run y a
    son dossier. Ce notebook constate : le choix du learning rate et du checkpoint se décide
    à part, sur la validation.

    **Comment lire les courbes** :
    - loss d'entraînement qui baisse et loss de validation qui remonte : overfitting, le
      meilleur checkpoint est avant ;
    - les deux loss plates dès le début : learning rate trop bas ;
    - pics de loss, norme du gradient qui explose, steps sautés en série : learning rate trop
      haut, ou instabilité du fp16 ;
    - la loss de validation ne dit pas tout : le checkpoint se choisit sur la F1 Donut.
    """)
    return


@app.cell
def _(lire, mo, par_type):
    # chargement : un dossier par run, contenant journal.jsonl
    dossier = mo.notebook_dir().parent / "data" / "kaggle" / "entrainement"
    journaux = sorted(dossier.glob("*/journal.jsonl")) if dossier.exists() else []
    mo.stop(not journaux, mo.md(f"_Aucun journal dans `{dossier}`._"))
    runs = {j.parent.name: par_type(lire(j)) for j in journaux}
    choix = mo.ui.multiselect(list(runs), value=list(runs), label="Runs affichés")
    mo.output.replace(choix)
    return choix, runs


@app.cell
def _(choix, math, mo, pd, runs):
    # tables par type d'événement, tous runs confondus, avec le nom du run
    mo.stop(not choix.value, mo.md("_Choisir au moins un run._"))

    def table(type_evenement):
        """Événements d'un type, pour les runs choisis."""
        lignes = [{"run": r, **e} for r in choix.value for e in runs[r].get(type_evenement, [])]
        return pd.DataFrame(lignes)

    pas, evals, epoques = table("pas"), table("eval"), table("epoque")
    # valeurs infinies (step sauté) : non tracées, mais signalées
    if not pas.empty:
        pas["norme_trace"] = pas["norme_grad"].where(pas["norme_grad"].map(math.isfinite))
    return epoques, evals, pas


@app.cell
def _(choix, mo, pd, runs):
    # fiche de chaque run : de quoi le refaire, et son résultat
    fiches = []
    for _r in choix.value:
        _d = runs[_r]["debut"][0]
        _f = (runs[_r].get("fin") or [{}])[0]
        _c = _d["config"]
        fiches.append(
            {
                "run": _r,
                "variante": _c.get("variante"),
                "lr": _c.get("lr"),
                "steps": _c.get("steps"),
                "exemples": _d["exemples"],
                "exclues": len(_d["exclues"]),
                "gpu": _d["gpu"],
                "code": _d["code"][:7],
                "révision modèle": _d["revision"][:7],
                "durée (min)": round(_f["duree_s"] / 60, 1) if _f else None,
                "meilleure epoch": _f.get("meilleure_epoque"),
                "meilleure F1 Donut": _f.get("meilleure_f1"),
                "terminé": bool(_f),
            }
        )
    mo.vstack([mo.md("## Runs"), mo.ui.table(pd.DataFrame(fiches), selection=None)])
    return


@app.cell
def _(mo):
    axe = mo.ui.radio({"steps": "pas", "epochs": "epoque"}, value="steps", label="Abscisse")
    mo.output.replace(axe)
    return (axe,)


@app.cell
def _(alt, axe, epoques, evals, mo, pas):
    # 1. loss : entraînement (ligne), validation (points), meilleur checkpoint (trait vertical)
    _x = alt.X(f"{axe.value}:Q", title={"pas": "Steps", "epoque": "Epochs"}[axe.value])
    _train = (
        alt.Chart(pas)
        .mark_line()
        .encode(x=_x, y=alt.Y("perte:Q", title="Loss", scale=alt.Scale(zero=False)), color="run:N")
    )
    _val = (
        alt.Chart(evals)
        .mark_line(strokeDash=[4, 3], point=True)
        .encode(x=_x, y="perte_val:Q", color="run:N")
    )
    _meilleurs = epoques[epoques["meilleur"]] if not epoques.empty else epoques
    _graphe = _train + _val
    if not _meilleurs.empty:
        _graphe += (
            alt.Chart(_meilleurs)
            .mark_rule(opacity=0.4)
            .encode(x=alt.X(f"{axe.value}:Q"), color="run:N")
        )
    mo.vstack(
        [
            mo.md(
                "## 1. Loss\nTrait plein : entraînement (moyenne sur la fenêtre de journalisation). "
                "Pointillés : validation. Traits verticaux : fins d'epoch qui ont amélioré la F1 Donut."
            ),
            _graphe.properties(width=620, height=280),
        ]
    )
    return


@app.cell
def _(alt, axe, mo, pas):
    # 2. learning rate et 3. norme du gradient avant clipping
    _x = alt.X(f"{axe.value}:Q", title={"pas": "Steps", "epoque": "Epochs"}[axe.value])
    _lr = (
        alt.Chart(pas)
        .mark_line()
        .encode(
            x=_x, y=alt.Y("lr:Q", title="Learning rate", axis=alt.Axis(format=".0e")), color="run:N"
        )
        .properties(width=300, height=200)
    )
    _norme = (
        alt.Chart(pas)
        .mark_line(point=True)
        .encode(
            x=_x,
            y=alt.Y(
                "norme_trace:Q",
                title="Norme du gradient (avant clipping)",
                scale=alt.Scale(type="log"),
            ),
            color="run:N",
        )
    )
    _clip = alt.Chart().mark_rule(color="red", strokeDash=[4, 4]).encode(y=alt.datum(1.0))
    mo.vstack(
        [
            mo.md(
                "## 2. Learning rate et gradient\nÀ droite, la ligne rouge marque le seuil de "
                "clipping (1,0) : au-dessus, le gradient est ramené à cette norme."
            ),
            mo.hstack([_lr, (_norme + _clip).properties(width=300, height=200)]),
        ]
    )
    return


@app.cell
def _(alt, axe, mo, pas):
    # 4. GradScaler : scale et steps sautés (propre au fp16 sur T4)
    _x = alt.X(f"{axe.value}:Q", title={"pas": "Steps", "epoque": "Epochs"}[axe.value])
    _echelle = (
        alt.Chart(pas)
        .mark_line(point=True)
        .encode(
            x=_x,
            y=alt.Y("echelle:Q", title="Scale du GradScaler", scale=alt.Scale(type="log", base=2)),
            color="run:N",
        )
        .properties(width=620, height=200)
    )
    _sautes = pas.groupby("run")["saute"].sum().astype(int).to_dict()
    mo.vstack(
        [
            mo.md(
                "## 3. Stabilité du fp16\nLe GradScaler multiplie la loss pour que les petits "
                "gradients ne s'annulent pas en fp16. Un gradient infini fait sauter le step et "
                "divise le scale par 2 ; quelques sauts au début sont normaux, des sauts répétés "
                "ne le sont pas. Steps sautés parmi les steps journalisés : "
                + ", ".join(f"**{r}** {n}" for r, n in _sautes.items())
            ),
            _echelle,
        ]
    )
    return


@app.cell
def _(alt, axe, mo, pas):
    # 5. débit et mémoire
    _x = alt.X(f"{axe.value}:Q", title={"pas": "Steps", "epoque": "Epochs"}[axe.value])
    _debit = (
        alt.Chart(pas)
        .mark_line()
        .encode(x=_x, y=alt.Y("tokens_s:Q", title="Tokens / s"), color="run:N")
        .properties(width=300, height=200)
    )
    _memoire = (
        alt.Chart(pas)
        .mark_line()
        .encode(x=_x, y=alt.Y("memoire_max:Q", title="Mémoire GPU max (Go)"), color="run:N")
    )
    _limite = alt.Chart().mark_rule(color="red", strokeDash=[4, 4]).encode(y=alt.datum(15.0))
    mo.vstack(
        [
            mo.md(
                "## 4. Débit et mémoire\nLigne rouge : mémoire d'un T4 (environ 15 Go utilisables). "
                "Loin en dessous, le gradient checkpointing est inutile ; tout près, il faut l'activer."
            ),
            mo.hstack([_debit, (_memoire + _limite).properties(width=300, height=200)]),
        ]
    )
    return


@app.cell
def _(alt, epoques, mo, pd):
    # 6. métriques de la tâche à chaque fin d'epoch
    mo.stop(epoques.empty, mo.md("## 5. Métriques par epoch\n_Aucune fin d'epoch journalisée._"))
    _metriques = pd.json_normalize(epoques.to_dict("records"), sep="_")
    _metriques.columns = [c.removeprefix("metriques_") for c in _metriques.columns]
    _longues = _metriques.melt(
        id_vars=["run", "epoque", "meilleur"],
        value_vars=["f1_donut", "json_valide", "f1_champs", "f1_articles", "total_correct"],
        var_name="metrique",
        value_name="valeur",
    )
    _graphe = (
        alt.Chart(_longues)
        .mark_line(point=True)
        .encode(
            x=alt.X("epoque:O", title="Epoch"),
            y=alt.Y("valeur:Q", title=None, axis=alt.Axis(format="%")),
            color="run:N",
            facet=alt.Facet("metrique:N", columns=3, title=None),
        )
        .properties(width=180, height=140)
    )
    mo.vstack(
        [
            mo.md(
                "## 5. Métriques par epoch (validation, génération)\nC'est la F1 Donut qui "
                "désigne le checkpoint gardé (colonne `meilleur`)."
            ),
            _graphe,
            mo.ui.table(_metriques.drop(columns=["pas"]).round(4), selection=None, page_size=12),
        ]
    )
    return


@app.cell
def _(choix, evals, mo, pd, runs):
    # 7. comparaison des runs : ce qui sert à choisir le learning rate et à lire l'ablation
    _lignes = []
    for _r in choix.value:
        _f = (runs[_r].get("fin") or [{}])[0]
        _v = evals[evals["run"] == _r]
        _lignes.append(
            {
                "run": _r,
                "lr": runs[_r]["debut"][0]["config"].get("lr"),
                "meilleure F1 Donut": _f.get("meilleure_f1"),
                "à l'epoch": _f.get("meilleure_epoque"),
                "loss validation finale": _v["perte_val"].iloc[-1] if not _v.empty else None,
                "loss validation min": _v["perte_val"].min() if not _v.empty else None,
            }
        )
    mo.vstack(
        [
            mo.md("## 6. Comparaison des runs"),
            mo.ui.table(
                pd.DataFrame(_lignes).sort_values("meilleure F1 Donut", ascending=False),
                selection=None,
            ),
        ]
    )
    return


if __name__ == "__main__":
    app.run()
