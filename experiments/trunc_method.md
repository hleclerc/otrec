# Tomographie tronquée — compenser le manque d'observation

Bilan de l'expérience `exp_2d_trunc.py` (session du 24/11/2026).

L'objet est plus grand que le domaine observé : le détecteur ne garde que la fenêtre [-1, 1] de chaque vue (le champ est le disque de rayon 1). La masse de l'objet hors du champ se projette sur les cordes du champ, et le sinogramme tronqué ne détermine plus l'image. Trois traitements du manque sont comparés sur la même vérité et les mêmes données.

## L'expérience

- **Vérité.** Un `ball_packing` de rayon `object` (en rayons du champ, 1.3 par défaut), projeté en sinogramme complet puis tronqué par interpolation des cumuls sur la fenêtre de chaque vue. Données propres, géométrie exacte, pas de téléchargement.
- **Reconstruction.** Celle de `exp_2d_real.solve` : boules aléatoires à la taille d'un bin, stades de centres, `nominal_radius`, splits ×4. Pour `outer`, le nombre de shapes est multiplié par `(limit / (extent / 2))²` (autant de shapes autour du champ que dedans). En fin de course, stade ellipses optionnel (`--ellipses`), puis `remove_isolated(1.5)` (toujours), puis un dernier stade de centres.
- **Métriques** (page HTML et stdout) :
  - `field` : « la reconstruction est-elle juste là où on a des    
    données ? »                                                         
    On ne compare l'image reconstruite avec la vérité que dans      
    le disque de rayon 1 (le champ). C'est le seul regard           
    équitable entre traitements : les trois traitements ont les     
    mêmes données, sur la même zone, donc la comparaison est        
    juste. C'est elle qu'il faut regarder pour choisir entre        
    none, removed et outer.  
  - `image` :                                                  
    Même écart, mais sur tout l'objet, rayon 1.3. Le problème :     
    les traitements ne reconstruisent pas tous la même chose.       
    none et removed ne mettent rien au-delà du champ — donc la      
    masse tout entière de l'annulus 1→1.3 manque, et ça compte      
    comme erreur, quelle que soit la qualité du reste. C'est ce     
    qu'on appelle le plancher (≈ 0.82 pour none/removed, ≈ 0.30     
    pour outer qui reconstruit l'annulus jusqu'à 1.2). Cette        
    métrique est donc biaisée par le traitement : elle dit «        
    qu'est-ce que je perds si je n'affiche que l'objet entier »,    
    pas « qui reconstruit le mieux ».
    
  - `residual` :« la reconstruction explique-t-elle les           
    données ? »                                                     
                                                                    
    On ne regarde même plus la vérité. On re-projette la            
    reconstruction, on la compare au sinogramme tronqué mesuré :    
    est-ce que les cordes produites correspondent aux cordes        
    mesurées ? C'est une mesure de fidélité aux données,            
    indépendante du traitement choisi pour comparer les images. 
    
                                                                                   
    | métrique | question | défaut |
|----------|----------|--------|
| field    | bien dans le champ ? | ignore ce qu'on fait autour |
| image    | bien sur tout l'objet ? | biaisée par la masse abandonnée (plancher différent) |
| residual | fidèle aux mesures ? | ne dit rien sur l'image elle-même (plusieurs images expliquent le même sinogramme tronqué — c'est précisément la sous-détermination) |

Lancement (depuis `~/Projects/sdot_general/sd_multi`) :

```bash
errand run --env jean-zay-H100 -o 'otrec/experiments/exp_2d_trunc.py::trunc' \
    --treatment=<none|removed|outer> --n=5000 --nb_splits=1 --views=720 --bins=512 \
    [--object=1.6 --outer=1.3] [--ellipses=true]
```

## Ce que fait chaque traitement

### `none` — pas de compensation

- **Sinogramme** : les données tronquées telles quelles. Les cordes longues portent la masse de l'objet de part et d'autre du champ.
- **Reconstruction** : les shapes sont confinées au disque du champ, alors qu'elles doivent rendre un sinogramme qui contient plus de masse que le champ n'en peut contenir. L'excédent se pile **sur le bord du champ** : les bords de bin sont les seuls endroits où la masse projetée peut atteindre les cordes longues.
- **Image** : l'objet dans le champ, plus une fausse couche dense au bord (l'anneau du FBP, reproduit par les shapes). La masse de l'annulus réel est inventée à l'intérieur.

### `removed` — tout corriger côté sinogramme

- **Sinogramme** : la matière hors du disque de rayon 1 est estimée puis soustraite, en trois étapes :
  1. `Scan.outside_removed(1)` prolonge chaque vue au-delà du champ (moyenne du bord × décroissance cosinus), en fait le FBP, remet à zéro dans le disque, et re-projectionne l'extérieur : un estimateur de la contribution extérieure, retiré des vues.
  2. `Scan.moments_matched()` impose les conditions de Helgason-Ludwig d'ordre 0 et 1 : masse identique par vue, centre de masse sur la sinusode, ce que projetteraient des données non tronquées. L'erreur résiduelle de l'étape 1 est lisse, elle part dans ces moments.
  3. `Scan.clipped()` ramène la soustraction au-dessus de zéro, que le transport 1D exige.
- **Reconstruction** : les shapes restent dans le champ ; le sinogramme est cohérent avec un objet contenu dans le disque, donc plus d'excédent et pas d'anneau.
- **Image** : l'objet coupé au champ, propre. **L'annulus au-delà de 1 est abandonné** : c'est le prix, on ne le reconstruit pas, on l'a soustrait.

### `outer` — élargir le modèle autour du champ

- **Sinogramme** : seulement `Scan.outside_removed(outer)`. La matière au-delà de `outer` (1.2) est estimée et retirée ; l'annulus 1 → 1.2 reste dans les vues. Pas de `moments_matched` : les vues ne doivent plus ressembler à celles d'un objet contenu dans le disque.
- **Reconstruction** : `Reconstruction(outer=)` autorise les shapes jusqu'au rayon `outer` ; le dépôt se fait sur un détecteur élargi et la perte ne compare que la fenêtre des données. Une shape de l'annulus n'est vue que par les vues dont la corde la traverse, mais elle est contrainte par toutes les autres : le transport la place avec l'information réelle des vues, au lieu d'un prolongement inventé.
- **Image** : l'objet dans le champ, plus l'annulus 1 → 1.2 reconstruit approximativement (la zone la moins déterminée). Seul l'annulus au-delà de `outer` est abandonné.

**En une ligne** : `none` impose un modèle incohérent (données tronquées, shapes confinées, d'où l'anneau) ; `removed` corrige les données en *devinant* la matière perdue ; `outer` élargit le modèle pour *laisser les shapes retrouver* la matière proche du champ, et ne devine que le reste.

## Résultats

### Série A — object = 1.3, n = 5000, 1 split (720 vues, 512 bins)

| traitement | field     | image     | residual  |
| ---------- | --------- | --------- | --------- |
| none       | 0.986     | 1.131     | 0.148     |
| removed    | 0.842     | 1.097     | 0.121     |
| **outer**  | **0.787** | **1.020** | **0.109** |

### Série B — object = 1.3, n = 20000, 2 splits, x_tol = 0.01

| traitement | field     | image     | residual  |
| ---------- | --------- | --------- | --------- |
| none       | 0.989     | 1.136     | 0.145     |
| removed    | 0.902     | 1.136     | 0.123     |
| **outer**  | **0.797** | **1.041** | **0.109** |

### Série C — object = 1.6, n = 5000, 1 split

(le run `outer` a tourné avec `outer = 1.2`, sa valeur par défaut, et non 1.3)

| traitement | field     | image     | residual  |
| ---------- | --------- | --------- | --------- |
| none       | 1.175     | 1.430     | 0.185     |
| removed    | 0.949     | 1.403     | 0.150     |
| **outer**  | **0.837** | **1.309** | **0.118** |

### Série D — object = 1.3, n = 5000, 1 split + stade ellipses + remove_isolated

(run CPU, même n que la série A ; la comparaison reste valable, même si la convergence CPU/GPU peut différer dans le détail. `remove_isolated` retire 9 shapes sur `removed`, 74 sur `outer`, soit environ 1 %)

| traitement | field     | image     | residual  |
| ---------- | --------- | --------- | --------- |
| removed    | 0.905     | 1.143     | 0.125     |
| **outer**  | **0.777** | **1.013** | **0.108** |

### Tableau consolidé

| série | object | n     | splits | traitement | field     | image     | residual  |
| ----- | ------ | ----- | ------ | ---------- | --------- | --------- | --------- |
| A     | 1.3    | 5000  | 1      | none       | 0.986     | 1.131     | 0.148     |
| A     | 1.3    | 5000  | 1      | removed    | 0.842     | 1.097     | 0.121     |
| A     | 1.3    | 5000  | 1      | **outer**  | **0.787** | **1.020** | **0.109** |
| B     | 1.3    | 20000 | 2      | none       | 0.989     | 1.136     | 0.145     |
| B     | 1.3    | 20000 | 2      | removed    | 0.902     | 1.136     | 0.123     |
| B     | 1.3    | 20000 | 2      | **outer**  | **0.797** | **1.041** | **0.109** |
| C     | 1.6    | 5000  | 1      | none       | 1.175     | 1.430     | 0.185     |
| C     | 1.6    | 5000  | 1      | removed    | 0.949     | 1.403     | 0.150     |
| C     | 1.6    | 5000  | 1      | **outer**  | **0.837** | **1.309** | **0.118** |
| D     | 1.3    | 5000  | 1      | removed    | 0.905     | 1.143     | 0.125     |
| D     | 1.3    | 5000  | 1      | **outer**  | **0.777** | **1.013** | **0.108** |

### Gains relatifs de `outer` (field / residual, en %)

| comparaison          | série A (1.3) | série B (1.3, 20k) | série C (1.6)     |
| -------------------- | ------------- | ------------------ | ----------------- |
| `outer` vs `none`    | −20 % / −26 % | −19 % / −25 %      | **−29 % / −36 %** |
| `outer` vs `removed` | −7 % / −11 %  | −12 % / −11 %      | **−12 % / −22 %** |

L'écart se creuse avec la sévérité de la troncature (1.3 → 1.6), pas avec le nombre de shapes (A → B : plat).

## Interprétation

1. **L'ordre est stable sur toutes les métriques et toutes les séries** : `outer` < `removed` < `none`. La masse hors du champ est bien la source dominante d'erreur ; les deux compensations sont utiles, et laisser les shapes vivre autour du champ bat l'estimation par prolongement + FBP.

2. **L'avantage de `outer` grandit avec la sévérité** (le champ passe de 59 % à 39 % de l'objet en allant de 1.3 à 1.6) :

   - contre `none` : field −20 % / residual −26 % à 1.3, **−29 % / −36 %** à 1.6 ;
   - contre `removed` : field −7 % / residual −11 % à 1.3, **−12 % / −22 %** à 1.6.

   Plus le champ ne voit qu'une part minoritaire de l'objet, plus la sous-détermination pèse, et c'est précisément ce que `outer` absorbe.

3. **Ajouter des shapes ne change rien** (série B : 5000 → 20000, tolérance 10× plus serrée : métriques plates). Les splits convergent correctement (arrêt `still` à 130–790 itérations, loin de `max_iter`), mais le premier split, 1800 boules à la taille d'un bin, atteint déjà le plancher de perte (0.759 → 0.0336 ; les suivants oscillent autour).

4. **Le stade ellipses + `remove_isolated` ne change rien** (série D, indicative, run CPU) : `outer` gagne environ 1 %, `removed` perd un peu. Le plancher n'est donc pas (principalement) la représentation par profils radiaux lisses. Ce qui reste, c'est la **sous-détermination intrinsèque** de la tomographie tronquée : plusieurs distributions de masse dans le champ ont le même sinogramme tronqué. Le résidu baisse, l'image n'est pas déterminée ; c'est la physique du problème, pas un défaut de convergence ni de la représentation.

5. **Les erreurs absolues restent élevées** (field ≈ 0.8–1.2) : un empilement de trous est un cas difficile. C'est l'écart entre traitements qui est le message, pas les niveaux.

## Bilan

- **Le meilleur traitement est `outer`** : `Scan.outside_removed(outer)`, shapes jusqu'à `outer`, perte restreinte à la fenêtre des données. Il gagne sur les trois métriques, et son gain croît avec la sévérité de la troncature.
- **`removed` est un bon second** : entièrement côté sinogramme, sans élargir le nuage. Il corrige les moments 0–1, mais laisse l'ambiguïté de forme, le prolongement cosinus étant une approximation grossière.
- **`none` n'est pas acceptable** : l'excédent de masse se pile sur le bord du champ (l'anneau du FBP).
- **Les leviers classiques sont épuisés ici** : plus de shapes, tolérance plus serrée, ellipses, retrait des shapes isolées, rien ne bouge le plancher, qui est la sous-détermination des données. Les deux recettes testées en plus (taille entre splits, démarrage concentré dans le champ) sont également nulles ; voir *Pistes de suite*. Pour aller plus loin, il faut soit **apporter de l'information** (meilleure estimation de la matière perdue, contraintes a priori), soit **accepter l'ambiguïté** (ne promettre que le champ, comme `removed`).

## Pistes de suite

- **Meilleur prolongement dans `Scan.outside_removed`** — *testé, écarté*. Le prolongement actuel suppose la matière perdue en une passe : pour chaque vue, l'extérieur du champ est rempli avec `moyenne du bord × décroissance cosinus`, indépendamment de la géométrie et de l'objet. La forme vraie de la matière extérieure est inconnue ; `moments_matched` retire les moments 0–1 de l'erreur (lisse), mais **l'erreur de forme reste**, et c'est elle qui fait perdre `removed` contre `outer`. Trois formulations itératives ont été testées, toutes écartées :

  1. *Point fixe FBP* (FBP de [estimé, mesuré], remis à zéro dans le disque, re-projection) : diverge. Le filtre ramp n'est pas l'adjoint de la projection, le point fixe n'est pas contractif ; même amorti (alpha 0.3–0.5) et flouté, l'erreur diverge en 20–60 itérations.
  2. *Richardson* (`x += alpha * FBP(résidu)`) : diverge aussi (NaN à 100 itérations).
  3. *LSQR / Tikhonov* sur l'opérateur de projection restreint à l'extérieur du disque : converge, mais à environ 16 s par projection pour des centaines d'itérations, hors de portée dans cette pile numpy.

  Une reprise pourrait passer par une itération de type Kak-Slaney sur GPU (projection / rétro-projection torch) avec une variation totale comme régularisant ; le gain attendu resterait borné par la même sous-détermination.

- **Recette multirésolution outer-aware** — *testée, écartée*. Les deux ingrédients réalisables sans toucher à `Model` ont été testés sur `outer` (n = 1500, 1 split, 180 vues, 128 bins, CPU) :

  - *Taille des shapes entre les échelles* (`remove_isolated` après chaque split, en plus de la fin) : résultats strictement identiques à ne tailler qu'à la fin (field 0.7652, residual 0.1219). Les shapes de l'annulus ne s'éparpillent pas dans le vide entre les splits.
  - *Démarrage concentré dans le champ* (la moitié des shapes dans le disque du champ, pas dans l'annulus) : pire (field 0.8115 contre 0.7652). Les shapes de l'annulus sont nécessaires dès le premier split, leurs cordes sont mesurées.

  L'ingrédient restant, un `outer` qui s'élargit entre splits, est écarté : la marge du détecteur élargi est fixée à la construction de `Model` (l'élargir à mi-course obligerait à reconstruire le `Model`, la perte et les tenseurs), et le gain serait borné par la sous-détermination, la même qui rend inutiles plus de shapes et les ellipses. La recette de `exp_2d_trunc` (nuage élargi dès le départ, taille en fin de course) est donc la bonne.

- **Objet plus lisse** (gros trous ou sans trous) : abaisser le plancher de représentation pour isoler la sous-détermination pure ; le benchmark des traitements serait plus net.

- **object = 2.0** : abandonné, la tendance 1.3 → 1.6 suffit à conclure.

## Corrections faites en cours de route

- `Scan.outside_removed` produit des valeurs négatives : `Scan.clipped()` est obligatoire avant `sinogram()`, le transport 1D `w2_diracs_vs_bins` échouant sur les cumuls non monotones.
- Métrique `field` : l'image est recadrée au carré de côté 2 (le champ) ; les shapes hors du champ sortent de la grille de `sized.density` et y comptent pour 0, ce qui est voulu.

## Visualisation — les deux cas de référence (object = 1.3, n = 5000, 1 split, 720 vues, 512 bins)

Deux reconstructions animées (splits successifs du solveur), même vérité, mêmes données : la base sans compensation et la meilleure configuration. Le champ est le disque de rayon 1 ; l'objet va jusqu'à 1.3.

### Base sans compensation — `none`

<img title="" src="otrec-2D-truncated----an-object-of-radius-1-3-in-the-field-treatment-none.gif" alt="" width="400" data-align="center" />

Sinogramme tronqué tel quel, shapes confinées au disque du champ. Ce qu'on observe :

- **L'anneau lumineux sur le bord du champ** : les cordes longues portent la masse de l'objet de part et d'autre du champ, et les shapes confinées ne peuvent l'atteindre qu'en s'accumulant sur les bords des bins, seul endroit où la masse projetée touche les cordes longues. L'excédent se concentre donc en une fausse couche dense le long du bord du champ : l'anneau classique du FBP, reproduit par le solveur de shapes.
- **La matière de l'annulus réel (1 → 1.3) est inventée à l'intérieur du champ** : pour rendre les cordes longues, le solveur place de la masse là où il n'y en a pas.
- **Le pire des trois traitements sur les trois métriques** (field 0.986, image 1.131, residual 0.148) : le modèle est incohérent avec les données (données tronquées, shapes confinées).

### Meilleure configuration — `outer`

<img title="" src="otrec-2D-truncated----an-object-of-radius-1-3-in-the-field-treatment-outer.gif" alt="" width="400" data-align="center" />

`Scan.outside_removed(1.2)` sur le sinogramme (seule la matière au-delà de 1.2 est estimée et retirée), shapes autorisées jusqu'au rayon 1.2, perte restreinte à la fenêtre des données. Ce qu'on observe :

- **Pas d'anneau au bord du champ** : la masse de l'annulus 1 → 1.2 est portée par des shapes qui vivent réellement dans l'annulus. Une shape de l'annulus n'est vue que par les vues dont la corde la traverse, mais elle est contrainte par toutes les autres ; le transport la place avec l'information réelle des vues, au lieu d'un prolongement inventé.
- **L'annulus 1 → 1.2 est reconstruit approximativement** : c'est la zone la moins déterminée de l'image (chaque shape n'est vue que par une partie des vues), mais c'est de la masse réelle au bon endroit, pas de la masse inventée.
- **Seul l'annulus au-delà de 1.2 est abandonné** (estimé et retiré du sinogramme) ; le champ est propre.
- **Le meilleur des trois traitements sur les trois métriques** (field 0.787, image 1.020, residual 0.109), et l'écart avec `none` grandit quand l'objet grossit (−29 % / −36 % à object = 1.6).

NB: 
en tomographie classique : librairies python pour 
- https://astra-toolbox.com/docs/geom2d.html (version gpu)
- https://github.com/matteo-ronchetti/torch-radon (version gpu)
 