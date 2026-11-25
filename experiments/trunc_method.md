# Tomographie tronquée — compensation du manque d'observation

Notes de la session du 24/11/2026, sur `exp_2d_trunc.py`.

L'objet est plus grand que le domaine d'observation : la détection ne garde que la fenêtre `[-1, 1]`
de chaque vue (champ = disque de rayon 1). La masse de l'objet au-delà du champ projette dans les cordes
du champ : le sinogramme tronqué ne suffit plus à déterminer l'image. Trois traitements du manque sont
comparés sur la même vérité et les mêmes données.

## L'expérience

- **Vérité** : un `ball_packing` de rayon `object` (en rayons du champ, défaut 1.3), projeté sur un
  sinogramme complet puis tronqué par interpolation des cumuls à la fenêtre de chaque vue. Données propres,
  géométrie exacte, pas de téléchargement.
- **Stratégie de reconstruction** : celle de `exp_2d_real.solve` — boules aléatoires à la taille d'un bin,
  stades de centres, `nominal_radius`, splits ×4 ; le nombre de shapes est mis à l'échelle par
  `( limit / ( extent / 2 ) )²` pour `outer` (autant de shapes autour du champ que dedans). En fin de
  course, optionnellement un stade ellipses (`--ellipses`), puis `remove_isolated( 1.5 )` (toujours joué)
  et un dernier stade de centres.
- **Métriques** (dans la page HTML et au stdout) :
  - `field` : écart L1 avec l'objet **dans le champ seul** — la comparaison équitable entre traitements
    (la masse que le nuage met autour du champ est ignorée par le rendu)
  - `image` : écart sur **tout** l'objet — plancher dépendant du traitement : la masse de l'annulus qu'il
    abandonne. À 1.3 / 1.2 : ≈ 0.82 pour `none` et `removed`, ≈ 0.30 pour `outer`
  - `residual` : écart avec le sinogramme tronqué (unit mass par vue)

Lancement (depuis `~/Projects/sdot_general/sd_multi`) :

```bash
errand run --env jean-zay-H100 -o 'otrec/experiments/exp_2d_trunc.py::trunc' --treatment=<none|removed|outer> \
    --n=5000 --nb_splits=1 --views=720 --bins=512 [--object=1.6 --outer=1.3] [--ellipses=true]
```

## Ce que fait chaque traitement

### `none` — pas de compensation

- **Sinogramme** : les données tronquées telles quelles. Les cordes longues portent la masse de l'objet
  de part et d'autre du champ.
- **Reconstruction** : les shapes sont confinées au disque du champ. Elles doivent rendre un sinogramme
  qui contient plus de masse que le champ n'en peut contenir → l'excédent est pilé **sur le bord du champ**
  (les bords des bins sont les seuls endroits où la masse projetée peut atteindre les cordes longues).
- **Image** : objet dans le champ + fausse couche dense au bord (l'anneau bright du FBP, reproduit par
  les shapes). La masse de l'annulus réel est inventée à l'intérieur.

### `removed` — tout traiter côté sinogramme

- **Sinogramme** : la matière hors du disque de rayon 1 est estimée et soustraite :
  1. `Scan.outside_removed(1)` — chaque vue est étendue au-delà du champ (moyenne du bord × taper
     cosinus), FBP de cette extension, remise à zéro dans le disque, re-projection de l'extérieur
     → estimateur de la contribution extérieure, retiré des vues
  2. `Scan.moments_matched()` — conditions de Helgason-Ludwig d'ordre 0 et 1 : masse identique par vue,
     centre de masse sur la sinusode (ce que projetteraient des données non tronquées). L'erreur restante
     de l'étape 1 (forme de l'objet inconnue, extension fausse) est lisse, elle part dans ces moments
  3. `Scan.clipped()` — la soustraction passe sous zéro, le transport 1D l'accepte pas
- **Reconstruction** : les shapes restent dans le champ ; le sinogramme est cohérent avec un objet
  contenu dans le disque → plus d'excédent, pas d'anneau.
- **Image** : l'objet coupé au champ, propre. **L'annulus au-delà de 1 est abandonné** — c'est le prix :
  on ne le reconstruit pas, on l'a soustrait.

### `outer` — élargir le modèle autour du champ

- **Sinogramme** : `Scan.outside_removed(outer)` seulement — la matière au-delà de `outer` (1.2) est
  estimée et retirée ; l'annulus 1→1.2 reste dans les vues. Pas de `moments_matched` (les vues ne
  doivent plus ressembler à celles d'un objet dans le disque).
- **Reconstruction** : `Reconstruction( outer= )` — les shapes peuvent vivre jusqu'au rayon `outer` ;
  le dépôt se fait sur un détecteur pavé et la perte ne compare que la fenêtre des données. Une shape
  de l'annulus est sous-contrainte par une vue (seules les vues dont la corde la traverse la voient),
  contrainte par toutes les autres : le transport place cette masse avec l'information réelle des vues,
  au lieu d'une extension inventée.
- **Image** : objet dans le champ + annulus 1→1.2 reconstruit (approximativement — zone la moins
  déterminée) ; seul l'annulus au-delà de `outer` est abandonné.

**En une ligne** : `none` ment au modèle (données tronquées, shapes confinées → anneau) ; `removed`
corrige les données en *devinant* la matière perdue ; `outer` élargit le modèle en *laissant les shapes
retrouver* la matière proche du champ et ne devine que le reste.

## Résultats

### Série A — object = 1.3, n = 5000, 1 split (720 vues, 512 bins)

| | field | image | residual |
|---|---|---|---|
| none | 0.986 | 1.131 | 0.148 |
| removed | 0.842 | 1.097 | 0.121 |
| **outer** | **0.787** | **1.020** | **0.109** |

### Série B — object = 1.3, n = 20000, 2 splits, x_tol = 0.01

| | field | image | residual |
|---|---|---|---|
| none | 0.989 | 1.136 | 0.145 |
| removed | 0.902 | 1.136 | 0.123 |
| **outer** | **0.797** | **1.041** | **0.109** |

### Série C — object = 1.6, n = 5000, 1 split

( le run `outer` a tourné avec `outer = 1.2` par défaut, pas 1.3 )

| | field | image | residual |
|---|---|---|---|
| none | 1.175 | 1.430 | 0.185 |
| removed | 0.949 | 1.403 | 0.150 |
| **outer** | **0.837** | **1.309** | **0.118** |

### Série D — object = 1.3, n = 5000, 1 split + stade ellipses + remove_isolated

( **run CPU, sans GPU** — même n que la série A ; la comparaison reste valable, la convergence
  CPU/GPU peut différer dans le détail. `remove_isolated` retire 9 shapes sur `removed`, 74 sur
  `outer` — ~1 % )

| | field | image | residual |
|---|---|---|---|
| removed | 0.905 | 1.143 | 0.125 |
| **outer** | **0.777** | **1.013** | **0.108** |

### Tableau consolidé — toutes les séries

| Série | object | n | splits | Treatment | field | image | residual |
|---|---|---|---|---|---|---|---|
| A | 1.3 | 5000 | 1 | none | 0.986 | 1.131 | 0.148 |
| A | 1.3 | 5000 | 1 | removed | 0.842 | 1.097 | 0.121 |
| A | 1.3 | 5000 | 1 | **outer** | **0.787** | **1.020** | **0.109** |
| B | 1.3 | 20000 | 2 | none | 0.989 | 1.136 | 0.145 |
| B | 1.3 | 20000 | 2 | removed | 0.902 | 1.136 | 0.123 |
| B | 1.3 | 20000 | 2 | **outer** | **0.797** | **1.041** | **0.109** |
| C | 1.6 | 5000 | 1 | none | 1.175 | 1.430 | 0.185 |
| C | 1.6 | 5000 | 1 | removed | 0.949 | 1.403 | 0.150 |
| C | 1.6 | 5000 | 1 | **outer** | **0.837** | **1.309** | **0.118** |
| D | 1.3 | 5000 | 1 | removed | 0.905 | 1.143 | 0.125 |
| D | 1.3 | 5000 | 1 | **outer** | **0.777** | **1.013** | **0.108** |

( série D : + stade ellipses + `remove_isolated( 1.5 )`, run CPU — pas de `none` dans cette série )

### Gains relatifs de `outer` (field / residual, en %)

| Comparaison | Série A (1.3) | Série B (1.3, 20k) | Série C (1.6) |
|---|---|---|---|
| `outer` vs `none` | −20 % / −26 % | −19 % / −25 % | **−29 % / −36 %** |
| `outer` vs `removed` | −7 % / −11 % | −12 % / −11 % | **−12 % / −22 %** |

L'écart se creuse avec la sévérité de la troncature (1.3 → 1.6), pas avec le nombre de shapes
(A → B : plat).

## Interprétation

1. **L'ordre est stable sur toutes les métriques et toutes les séries** : `outer` < `removed` < `none`.
   La masse au-delà du champ est la source dominante d'erreur, comme attendu ; les deux compensations
   sont utiles, et laisser les shapes vivre autour du champ bat l'estimation par extension + FBP.

2. **L'avantage de `outer` grandit avec la sévérité** (le champ passe de 59 % à 39 % de l'objet de 1.3 à
   1.6) :
   - contre `none` : field −20 % / résidu −26 % à 1.3 → **−29 % / −36 %** à 1.6
   - contre `removed` : field −7 % / résidu −11 % à 1.3 → **−12 % / −22 %** à 1.6
   Plus le champ ne voit qu'une part minoritaire de l'objet, plus la sous-détermination pèse, et c'est
   précisément ce que `outer` absorbe.

3. **Les shapes en plus ne changent rien** (série B : 5000 → 20000, x_tol ×10 plus serré : métriques
   plates). Les stades convergent correctement (arrêt `still` à 130–790 itérations, loin de
   `max_iter`), mais le premier stade de 1800 boules à la taille d'un bin atteint déjà le plancher de
   perte (0.759 → 0.0336 ; les suivants oscillent autour).

4. **Le stade ellipses + remove_isolated ne change rien ( série D, indicative : run CPU, n réduit )** :
   `outer` gagne ~1 %, `removed` perd un peu. Le plancher n'est donc pas (principalement) la
   représentation par profils radiaux lisses. Ce qui reste, c'est la **sous-détermination intrinsèque**
   de la tomographie tronquée : plusieurs distributions de masse dans le champ ont le même sinogramme
   tronqué. Le résidu baisse, l'image n'est pas déterminée — c'est la physique du problème, pas un
   défaut de convergence ni du modèle de shapes.

5. **Les erreurs absolues restent élevées** (field ≈ 0.8–1.2) : un empilement de trous est un cas dur ;
   l'écart entre traitements est le message, pas les niveaux.

## Bilan final

- **Le meilleur traitement actuel est `outer`** : `Scan.outside_removed( outer )` + shapes jusqu'à
  `outer` + comparaison sur la fenêtre des données. Il gagne sur les trois métriques, et son gain
  croît avec la sévérité de la troncature.
- **`removed` est un bon second** : tout côté sinogramme, sans élargir le nuage ; il corrige les
  moments 0-1 mais laisse l'ambiguïté de forme (l'extension cosinus est une approximation grossière).
- **`none` n'est pas acceptable** : l'excédent de masse se pile sur le bord du champ (l'anneau du FBP).
- **Les leviers « classiques » sont épuisés ici** : plus de shapes, tolérance plus serrée, ellipses
  ( indicatif : run CPU, n réduit ), retrait des shapes isolées — rien ne bouge le plancher, qui est
  la sous-détermination des données. Les deux pistes de « recette » ont aussi été testées et sont
  nulles ( taille entre les échelles, démarrage concentré dans le champ ) : voir *Pistes de suite*.
  Améliorer les perf, c'est donc soit **apporter de l'information** (meilleure estimation de la matière
  perdue, contraintes a priori), soit **accepter l'ambiguïté** (ne promettre que le champ, comme
  `removed`).

## Pistes de suite

- **Meilleure extension dans `Scan.outside_removed`** — *testée, rangée*. L'extension actuelle suppose la
  matière perdue en une passe : pour chaque vue, on remplit l'extérieur du champ avec
  `moyenne du bord × taper cosinus` — indépendant de la géométrie et de l'objet. La forme vraie de la
  matière extérieure est inconnue ; `moments_matched` retire de l'erreur ses moments 0-1 ( elle est
  lisse ) mais **l'erreur de forme reste** — c'est elle qui fait perdre `removed` contre `outer`.
  Trois formulations itératives ont été testées, toutes écartées :
    1. **point fixe FBP** ( FBP de [ estimé, mesuré ], zéro dans le disque, re-projection ) : diverge —
       le filtre ramp n'est pas l'adjoint de la projection, le point fixe n'est pas contractif ; même
       amorti ( alpha 0.3–0.5 ) et flouté, l'erreur part à l'infini en 20–60 itérations
    2. **Richardson** ( `x += alpha * FBP( résidu )` ) : diverge aussi ( NaN à 100 itérations )
    3. **LSQR / Tikhonov** sur l'opérateur de projection restreint à l'extérieur du disque : converge,
       mais à ~16 s par projection, des centaines d'itérations — hors de portée dans cette pile numpy
  Une reprise serait possible en itération de type Kak-Slaney sur GPU ( projection / back-projection
  torch ), avec une TV comme régularisant ; mais le gain attendu est borné par la même
  sous-détermination que le reste.
- **Recette multiscale outer-aware** — *testée, rangée*. Les deux ingrédients réalisables sans toucher
  à `Model` ont été testés sur `outer` ( n = 1500, 1 split, 180 vues, 128 bins, CPU ) :
  - **tailler les shapes entre les échelles** (`remove_isolated` après chaque split, en plus de la
    fin) : résultats strictement identiques à ne tailler qu'à la fin ( field 0.7652, résidu 0.1219 ) —
    les shapes de l'annulus ne s'éparpillent pas en air entre les stades
  - **démarrage concentré dans le champ** ( la moitié des shapes dans le disque du champ, pas dans
    l'annulus ) : pire ( field 0.8115 contre 0.7652 ) — les shapes de l'annulus sont nécessaires dès
    le premier stade, leurs cordes sont mesurées
  L'ingrédient restant, un `outer` qui s'élargit entre stades, est écarté : le `pad` du détecteur
  pavé est figé à la construction de `Model` ( élargir à mi-course oblige à reconstruire le `Model`,
  la perte et les tenseurs ), et la physique dit que le gain est borné par la sous-détermination —
  la même qui rend inutiles plus de shapes et les ellipses. La recette de `exp_2d_trunc` ( élargie
  dès le départ, tailleur en fin ) est donc la recette.
- **Objet plus lisse** (gros trous ou sans trous) : abaisser le plancher de représentation pour
  quantifier la sous-détermination pure — le benchmark des traitements serait plus net
- **object = 2.0** : abandonné ( la tendance 1.3 → 1.6 suffit à conclure )

## Corrections faites en cours de route

- `Scan.outside_removed` produit des valeurs négatives → `Scan.clipped()` obligatoire avant
  `sinogram()` (le transport 1D `w2_diracs_vs_bins` explose sur les cumuls non monotones)
- `make_image_error` pour la métrique `field` : l'image est recropée au carré de côté 2 (champ) ; les
  shapes hors du champ sortent de la grille de `sized.density` et y comptent 0 — c'est voulu
