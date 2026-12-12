"""Format de conversation commun au professeur et à l'élève."""


def messages(systeme: str, texte: str) -> list[dict[str, str]]:
    """Messages envoyés au modèle : consigne, puis texte du reçu."""
    return [{"role": "system", "content": systeme}, {"role": "user", "content": texte}]
