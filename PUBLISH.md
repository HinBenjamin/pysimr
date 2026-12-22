# Publier pysimr

GitHub Actions publie sur PyPI à chaque tag `v*` (« trusted publishing ») :
aucun token à créer ni à stocker.

## Une seule fois

1. Crée un compte sur https://pypi.org/account/register/ et active la 2FA.
2. Sur https://pypi.org/manage/account/publishing/, ajoute un « pending publisher » GitHub :
   - PyPI Project Name : `pysimr`
   - Owner : `HinBenjamin`
   - Repository name : `pysimr`
   - Workflow name : `release.yml`
   - Environment name : `pypi`

## À chaque version

1. Change la version dans `Cargo.toml` et fusionne dans `main`.
2. Pousse le tag correspondant :

```bash
git switch main && git pull && git tag v0.2.0 && git push origin v0.2.0
```

Le workflow lance les tests, construit et teste les wheels (Linux, macOS, Windows), vérifie que le tag correspond à
la version, puis publie. Une version publiée ne peut pas être remplacée : pour
corriger, publie une nouvelle version.
