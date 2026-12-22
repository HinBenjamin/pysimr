# Conception : publication PyPI et moteur Rust

**But :** publier `pysimr` sur PyPI, puis rendre `power_sim` nettement plus rapide
sans changer son usage ni ses résultats.

## Constat

Le temps part dans l'ajustement `statsmodels` refait à chaque simulation
(146 ms à 2,4 s de CPU par simulation selon le modèle). Notre propre boucle est négligeable.

## Approches

1. **Retenue : ajustement complet en Rust, simulations en parallèle.** Gain maximal,
   mais l'équivalence avec `statsmodels` doit être prouvée par des tests.
2. Écartée : Rust pour l'algèbre seulement. L'optimiseur `statsmodels` reste le goulot.

## 0.1.2 (Python)

- README : formule correcte (`y ~ treatment` avec `groups="subject"`).
- `release.yml` : un tag `v*` lance les tests, construit et publie par « trusted
  publishing » (environnement `pypi`), sans token.

## 0.2.0 (Rust)

- Même signature de `power_sim`, mêmes tirages NumPy pour un même `seed`.
- `exog_vc` reste sur `statsmodels`.
- Tests : p-values des deux moteurs comparées, en ML et en REML.
- Wheels Linux, macOS, Windows ; Python >= 3.10.

## Hors périmètre

Courbe de puissance, effets croisés en Rust, option pour choisir le moteur.
