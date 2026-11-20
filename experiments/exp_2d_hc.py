import time
from pathlib import Path
from otrec import Reconstruction, Recorder, Sinogram, ball_packing, viz, metrics
import numpy as np
from tools import plot, astro_reconstruc

#data
extent=2.0
radius=1.3
device="cuda"
#sdot reconstruction
n_start=1250 #help = "shapes of the first stage, about" ),
n=15000 # "shapes at the end" ),
division=4 # "each shape is divided in that many between two stages" ),
views=600
bins=1024
move_tol=0.01 #on"a stage stops when the shapes move less than that fraction of their radius in 10 iterations" )
record_every=20
seed=0


out_dir=Path("debug_output")

out_dir = Path(out_dir)
out_dir.mkdir(parents=True, exist_ok=True)
cache_file = out_dir / f"ball_packing_{seed}_{extent}_{radius}.npy"
if cache_file.exists():
    image = np.load(cache_file)
    print("image loaded from cache: ", cache_file)

else:
    image = ball_packing(nb=2*bins, seed=seed, gap=0.025, extent=2.0, radius=1.3)
    np.save(cache_file, image)
    print("image generated with sinogram")

sino = Sinogram.from_image(image, views, bins)
start_astra = time.time()
print(f'-> start astra reconstruction image shape', image.shape)

reconstruction = astro_reconstruc(image.shape[0],sino)
print(f'astra reconstruction in {int(time.time()-start_astra)} seconds')
# plot(image, sino, reconstruction)

"----------------------------------------------------------------"
start_sdot = time.time()
print(f'-> start sdot reconstruction image shape', image.shape)

rec = Reconstruction(sino, device=device, recorder=Recorder(record_every, verbose=True))
# BREAKPOINT HERE
rec.multiscale(n_start, n,division, x_tol=move_tol,)
rec.recorder.write_html(out_dir / "cloud.html",
    title=f"otrec 2D -- a packing of balls, {rec.nb_points} shapes, random start",
    truth_edges=viz.contours(image, sino.extent),
)
print(f'sdot reconstruction in {int(time.time()-start_sdot)} seconds')
image_error = metrics.make_image_error(image, sino.extent, rec)

# # tentative from IA
#
# # -- Étape 1 : structure globale (centres, comme avant) --
# rec2 = Reconstruction(sino, device=None if device == "default" else device,
#                      recorder=Recorder(record_every, verbose=True), )
#
# rec2.multiscale(n_start, n, division, x_tol=move_tol)
# # -- Étape 2 : compensation de densité --
# #    Les formes à la frontière du FOV grossissent pour "absorber" la masse
# #    de l'objet qui déborde. Les formes au centre restent à leur taille.
# rec2.adjust_parameters(centers=True, radii=True, x_tol=move_tol, max_iter=2000)
#
# # -- Étape 3 : compensation de forme --
# #    Les formes à la frontière deviennent des ellipses allongées vers
# #    l'intérieur du FOV : une bien meilleure approximation de "l'objet
# #    coupé par le bord" qu'un disque.
# rec2.adjust_parameters(centers=True, cov_matrices=True, x_tol=move_tol, max_iter=2000)
#
# # -- Étape 4 : ré-ajustement final --
# #    Les centres se replacent maintenant que les rayons/ellipses sont fixés.
# rec2.adjust_parameters(centers=True, radii=True, x_tol=move_tol / 2, max_iter=1000)
#
# rec.recorder.write_html(out_dir / "cloud2.html",
#     title=f"otrec 2D -- a packing of balls, {rec.nb_points} shapes, random start",
#     truth_edges=viz.contours(image, sino.extent),
# )