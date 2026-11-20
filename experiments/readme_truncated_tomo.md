TOMOGRAPHIE : lib python pour 
https://astra-toolbox.com/docs/geom2d.html
version en GPU
https://github.com/matteo-ronchetti/torch-radon
version GPU 

dans src/otrec/metrics.py           image error, residual of the sinogram

troncature est-elle latérale (l'objet dépasse le champ du détecteur) ou angulaire (il manque des angles de projection)

les corrections physiques du détecteur (dark/flat, beam hardening, anneaux)
et les opérations qui supposent que l'objet est entièrement visible dans le champ (alignement, centrage, masse totale constante).
