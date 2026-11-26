# Code report — tomographie tronquée

Rapport de la session du 24/11/2026 : modifications de code depuis le commit `0a022cc`, résultats,
commandes de lancement. Le bilan scientifique complet (interprétation, visualisation, pistes) est
dans `trunc_method.md`.

## Contexte

- Projet : **otrec** — reconstruction tomographique par transport optimal (2D/3D), PyTorch + sdot.
- Répertoire de travail : `~/Projects/sdot_general/sd_multi` (dépôt git : `sd_multi/otrec`).
- Runs de référence : `jean-zay-H100` (Slurm, `errand run`) ; runs locaux de vérification : CPU,
  conda env `cuda_recons`.
- Commits sur la base `0a022cc` : `11f101c` (les deux expériences), `fc3ede6` (comparaison finale,
  refactoring `Scan.py`, notes), `6121bde` (bilan final + GIF).

## Objectif

Gérer la **tomographie tronquée** : l'objet est plus grand que le champ d'observation. Comparer
trois stratégies de compensation :

- `none` — pas de compensation (baseline : la masse se pile sur le bord du champ, anneau du FBP) ;
- `removed` — `Scan.outside_removed(1)` + `Scan.moments_matched()` + `Scan.clipped()` ; les shapes
  restent dans le champ ;
- `outer` — `Scan.outside_removed(outer)` + `Reconstruction(outer=)` ; les shapes peuvent vivre
  dans l'annulus 1 → outer.

## Fichiers modifiés

| fichier | type | contenu |
| --- | --- | --- |
| `src/otrec/Scan.py` | **modifié** | refactoring de `outside_removed` (sans changement de comportement) |
| `experiments/exp_2d_trunc.py` | **ajouté** | l'expérience comparative `none` / `removed` / `outer` (celle du bilan) |
| `experiments/exp_2d_truncated.py` | **ajouté** | première version, exploratoire (supersédée par `exp_2d_trunc.py`) |
| `experiments/trunc_method.md` | **ajouté** | bilan de l'expérience (résultats, interprétation, visualisation) |
| `experiments/readme_truncated_tomo.md` | **modifié** | + une ligne (repère de session `tau`) |
| `experiments/*treatment-{none,outer}.gif` | **ajoutés** | les deux animations de la section visualisation |

Aucune autre bibliothèque n'est touchée : `Reconstruction.py`, `Model.py`, `metrics.py`,
`projection.py`, `shapes/sized.py` sont utilisés tels quels.

## `src/otrec/Scan.py` — refactoring de `outside_removed`

La logique d'interpolation et de soustraction de l'estimateur extérieur a été **extraite** de
`Scan.outside_removed` dans une nouvelle méthode privée, pour pouvoir être réutilisée par d'autres
traitements du sinogramme :

- **`Scan._outside_subtracted( outside, sino, nb_bins )`** — *nouvelle, privée*. Prend
  l'estimateur de la matière extérieure `outside` (`[ nb_views, nb_bins ]`, sur des vues
  sous-échantillonnées), l'interpole sur les vues du scan (périodique sur demi-tour, avec miroir en
  `t + pi`, linéaire en angle et en position sur le détecteur) et la soustrait des valeurs du scan.
  Retourne le tableau de valeurs corrigées, sans en faire un `Scan`.
- **`Scan.outside_removed( radius )`** — *modifiée, comportement inchangé* (vérifié bit-à-bit).
  Fin du calcul de la matière dans le disque (projection d'une image nulle dans le disque), puis
  `return self._with( self._outside_subtracted( ... ) )`.

Note : une méthode `outside_estimated` (extension itérative de la matière perdue) a été prototypée
puis **supprimée** — aucune trace en reste. Le bilan des essais est dans `trunc_method.md`,
section *Pistes de suite*.

## `experiments/exp_2d_trunc.py` — l'expérience comparative (entrée errand `::trunc`)

Compare trois traitements du manque d'observation sur la même vérité et les mêmes données.

### Fonction principale

- **`trunc`** — *nouvelle*. Génère la vérité ( `ball_packing` de rayon `object` ), la projette en
  sinogramme complet puis la troncature à la fenêtre du champ par interpolation des cumuls,
  applique le traitement choisi, lance le solveur (même stratégie que `exp_2d_real.solve` ) et
  écrit la page HTML de reconstruction.

### Métriques (enregistrées sur le `Recorder`)

- **`field`** — `metrics.make_image_error` sur la vérité recadrée au champ : écart L1 dans le
  disque de rayon 1 seulement, la comparaison équitable entre traitements.
- **`image`** — `metrics.make_image_error` sur toute la vérité : écart sur l'objet entier ; son
  plancher est la masse de l'annulus que le traitement abandonne.
- **`residual`** — `metrics.sinogram_residual` : écart entre le sinogramme de la reconstruction et
  les données tronquées.

### Paramètres réglables (via `errand`)

| paramètre | défaut | rôle |
| --- | --- | --- |
| `object` | 1.3 | rayon de la vérité, en rayons du champ ( 1 = pas de troncature ) |
| `treatment` | `"none"` | `none` / `removed` / `outer` |
| `outer` | 1.2 | pour `outer` : rayon jusqu'où les shapes peuvent vivre |
| `views` | 720 | nombre de vues |
| `bins` | 512 | pixels du détecteur sur la fenêtre du champ |
| `n` | 5000 | nombre de shapes à la fin, dans le champ ( mis à l'échelle pour `outer` ) |
| `nb_splits` | 1 | nombre de splits ×4 ( raffinement du nuage ) |
| `x_tol` | 0.1 | tolérance de déplacement d'un stade de centres |
| `record_every` | 20 | fréquence d'enregistrement du `Recorder` |
| `seed` | 0 | aléa du `ball_packing` |
| `ellipses` | false | stade final : covariance par shape ( le profil de la boule, étiré ) |
| `device` | `"default"` | `cpu`, `cuda`, ou le défaut de loom |

### Valeurs fixées dans le code (non réglables)

| valeur | pourquoi                                                |
| --- |---------------------------------------------------------|
| résolution de la vérité : 512 px sur `2 × object` | résolution de l'image de vérité                         |
| rayons des boules : `0.05 × R` à `0.1 × R`, gap `0.025` | caractéristique de l'objet test ( empilement de trous ) |
| rayon de départ des shapes : `data.h` ( la taille d'un bin ) | stratégie de `exp_2d_real`                              |
| division des splits : ×4, `noise_ratio = 0.5` | idem                                                    |
| `remove_isolated( 1.5 )` en fin de course ( toujours ) | retire les shapes isolés                         |
| rayon de `outside_removed` : `1.0` pour `removed`, `outer` pour `outer` | définition des traitements                              |
| recadrage de `field` : carré de côté 2 au centre | le champ est le disque de rayon 1                       |
| image FBP de référence : 512 px | page HTML                                               |

## `experiments/exp_2d_truncated.py` — version exploratoire (supersédée)

Première approche du problème, module sans `errand` ( tout est fixé dans les constantes du haut ),
trois runs : ( a ) données complètes ( référence ), ( b ) tronqué avec `outer = object`,
( b' ) tronqué + complétion heuristique des rayons manquants. Les fonctions `truncated_sino`,
`complete_sino`, `masked_error`, `run` ont été écrites ici et ont servi de socle à `exp_2d_trunc.py`
( la troncature par cumuls est reprise telle quelle ; `complete_sino` est l'ancêtre de
`Scan.outside_removed` ). Conservée pour l'historique ; **`exp_2d_trunc.py` est l'expérience de
référence** et la seule citée dans `trunc_method.md`.

### Paramètres fixés dans ce module

| paramètre | valeur |
| --- | --- |
| `extent` / champ | 2.0 ( disque de rayon 1 ) |
| `R_obj` | 1.3 |
| `gap` | 0.025 |
| `device` | `"cuda"` |
| `seed` | 0 |
| `truth_nb` | 512 |
| `n_start` / `n` | 1250 / 15000 |
| `division` | 4 |
| `views` / `bins` | 600 / 1024 |
| `move_tol` | 0.01 |
| `record_every` | 20 |
| `sigma` | 0.02 ( flou du premier stade du run tronqué ) |



## Erreurs corrigées en cours de session

- `Scan.outside_removed` produit des valeurs négatives : `Scan.clipped()` est obligatoire avant
  `sinogram()`, le transport 1D `w2_diracs_vs_bins` échouant sur les cumuls non monotones.
- Style du projet : espaces dans les accolades de f-string (`{ x :.4f }`), ce qui casse la
  spécification de format Python → `{x:.4f}` sans espace avant `}`.
- Run local : `PYTHONPATH` doit inclure `sd_multi/loom/src` et `sd_multi/sdot/src` ( la copie de
  `nsdot/` n'a pas `resolved_device` ).
- Le shim local d'`errand` n'avait pas `errand.view` → `def view( path ): return False` ajouté au
  shim.

## Commandes de lancement

Depuis `~/Projects/sdot_general/sd_multi` :

```bash
# Série A ( référence )
for t in none removed outer; do
  errand run --env jean-zay-H100 -o 'otrec/experiments/exp_2d_trunc.py::trunc' \
      --treatment=$t --n=5000 --nb_splits=1 --views=720 --bins=512
done

# Série B ( plus de shapes, tolérance serrée )
for t in none removed outer; do
  errand run --env jean-zay-H100 -o 'otrec/experiments/exp_2d_trunc.py::trunc' \
      --treatment=$t --n=20000 --nb_splits=2 --views=720 --bins=512 --x_tol=0.01
done

# Série C ( troncature plus sévère )
for t in none removed outer; do
  errand run --env jean-zay-H100 -o 'otrec/experiments/exp_2d_trunc.py::trunc' \
      --treatment=$t --object=1.6 --n=5000 --nb_splits=1 --views=720 --bins=512
done

# Série D ( ellipses + remove_isolated )
for t in removed outer; do
  errand run --env jean-zay-H100 -o 'otrec/experiments/exp_2d_trunc.py::trunc' \
      --treatment=$t --n=5000 --nb_splits=1 --views=720 --bins=512 --ellipses=true
done
```

Run local CPU ( sans `errand`, via un shim minimal `experiment` / `Param` / `view` ) :

```bash
cd ~/Projects/sdot_general/sd_multi/otrec/experiments
export PYTHONPATH=/tmp/otrec_shim:$PWD/../src:~/Projects/sdot_general/sd_multi/loom/src:~/Projects/sdot_general/sd_multi/sdot/src
PY=/home/hcourtei/miniconda3/envs/cuda_recons/bin/python
ERRAND_OVERRIDES='{"n":200,"nb_splits":0,"views":180,"bins":128,"treatment":"outer","record_every":5}' \
ERRAND_OUT=/tmp/otrec_out $PY exp_2d_trunc.py
```

## Pistes de suite (état)

1. **Meilleur prolongement dans `Scan.outside_removed`** — *testé, écarté*. Point fixe FBP et
   Richardson divergent ( le filtre ramp n'est pas l'adjoint de la projection ) ; LSQR/Tikhonov
   converge mais à ~16 s par projection, hors de portée dans la pile numpy. Une reprise passerait
   par une itération Kak-Slaney sur GPU avec variation totale.
2. **Recette multirésolution outer-aware** — *testée, écartée*. Taille entre splits : résultats
   identiques. Démarrage concentré dans le champ : pire ( 0.8115 contre 0.7652 ). `outer` qui
   s'élargit entre stades : écarté ( `Model.pad` figé à la construction, gain borné par la
   sous-détermination ).
3. **Objet plus lisse** ( gros trous ou sans trous ) : abaisser le plancher de représentation pour
   isoler la sous-détermination pure — benchmark plus net.

## Fichiers non commités

`debug_output/` et `experiments/debug_output/` : sorties de debug des runs locaux ( images
`ball_packing` en cache `.npy`, pages HTML intermédiaires des runs exploratoires ). À ignorer ou à
mettre dans un `.gitignore`.
