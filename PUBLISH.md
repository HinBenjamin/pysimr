# Publier pysimr

Le paquet est construit et vérifié : `dist/pysimr-0.1.0-py3-none-any.whl` et
`dist/pysimr-0.1.0.tar.gz` passent `twine check`, et le wheel installé dans un
environnement propre fonctionne.

Il ne reste que deux connexions à faire par toi (compte + 2FA).

## 1. GitHub

```bash
gh auth login                 # choisis GitHub.com → HTTPS → Login with a web browser
gh repo create pysimr --public --source=. --push
```

## 2. PyPI

1. Crée un compte sur https://pypi.org/account/register/ (vérifie l'e-mail).
2. Active la 2FA.
3. Crée un token : https://pypi.org/manage/account/token/ — portée « Entire account »
   pour le premier envoi, puis « Project: pysimr » pour les suivants.
4. Envoie :

```bash
source .venv/bin/activate
export TWINE_USERNAME=__token__
export TWINE_PASSWORD=pypi-...        # le token, jamais commité

twine upload --repository testpypi dist/*
pip install -i https://test.pypi.org/simple --extra-index-url https://pypi.org/simple pysimr
twine upload dist/*                   # publication réelle
```

Un nom ou une version déjà publiés ne peuvent pas être réécrits : pour corriger,
incrémente la version dans `pyproject.toml` et `src/pysimr/__init__.py`, puis
reconstruis (`python -m build`).

## 3. Après la première publication

- Ajoute le badge CI dans le README.
- Crée une release GitHub taguée `v0.1.0` (le tag doit correspondre à la version).
- Optionnel : Zenodo pour un DOI citable.
