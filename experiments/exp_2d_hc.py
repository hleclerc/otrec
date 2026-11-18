
from pathlib import Path
from otrec import Reconstruction, Recorder, Sinogram, ball_packing, viz
import astra
import numpy as np
from tools import plot


n_start=1000 #help = "shapes of the first stage, about" ),
n=40000 # "shapes at the end" ),
division=4 # "each shape is divided in that many between two stages" ),
views=600
bins=1024
move_tol=0.01 #on"a stage stops when the shapes move less than that fraction of their radius in 10 iterations" )
record_every=20
seed=0
device="gpu"
out_dir=Path("debug_output")

out_dir = Path(out_dir)
out_dir.mkdir(parents=True, exist_ok=True)
image = ball_packing(nb=2 * bins,  seed=seed,  gap=0.025,  extent=2.0, radius=1.3,)
sino = Sinogram.from_image(image, views, bins)


'--------- debut astra ------------------- '
sino_data = np.asarray(sino.values, dtype=np.float32)
n = image.shape[0]
# Pas des détecteurs
detector_spacing = sino.h
# Angles utilisés dans Sinogram.default_axes
angles = np.arctan2(sino.axes[:, 0, 1], sino.axes[:, 0, 0],)
# Géométrie parallèle
proj_geom = astra.create_proj_geom("parallel", detector_spacing, sino.nb_bins,  angles,)
# Géométrie du volume
# L'image est supposée définie sur un carré de côté extent
vol_geom = astra.create_vol_geom(n, n, -sino.extent / 2,  sino.extent / 2, -sino.extent / 2, sino.extent / 2,)
# --------------------------------------------------
# 3. Reconstruction FBP
# --------------------------------------------------

projector_id = astra.create_projector("linear",proj_geom,vol_geom,)
sinogram_id = astra.data2d.create("-sino",proj_geom,sino_data,)
reconstruction_id = astra.data2d.create("-vol", vol_geom,)

cfg = astra.astra_dict("FBP")
cfg["ProjectorId"] = projector_id
cfg["ProjectionDataId"] = sinogram_id
cfg["ReconstructionDataId"] = reconstruction_id

algorithm_id = astra.algorithm.create(cfg)
astra.algorithm.run(algorithm_id)

reconstruction = astra.data2d.get(reconstruction_id)

# --------------------------------------------------
# 4. Visualisation
# --------------------------------------------------
plot(image, sino, reconstruction, sino_data)
# --------------------------------------------------
# 5. Nettoyage
# --------------------------------------------------

astra.algorithm.delete(algorithm_id)
astra.data2d.delete([sinogram_id, reconstruction_id])
astra.projector.delete(projector_id)

# --------------------------------------------------
# 5. Nettoyage ASTRA
# --------------------------------------------------

astra.algorithm.delete(algorithm_id)
astra.data2d.delete([sinogram_id, reconstruction_id])
astra.projector.delete(projector_id)

"----------------------------------------------------------------"



rec = Reconstruction(sino, device=None if device == "default" else device, recorder=Recorder(record_every, verbose=True),)
# BREAKPOINT HERE
rec.multiscale(n_start, n,division, x_tol=move_tol,)

rec.recorder.write_html(out_dir / "cloud.html",
    title=f"otrec 2D -- a packing of balls, {rec.nb_points} shapes, random start",
    truth_edges=viz.contours(image, sino.extent),
)
# tentative from IA

# -- Étape 1 : structure globale (centres, comme avant) --
rec2 = Reconstruction(sino, device=None if device == "default" else device,
                     recorder=Recorder(record_every, verbose=True), )

rec2.multiscale(n_start, n, division, x_tol=move_tol)
# -- Étape 2 : compensation de densité --
#    Les formes à la frontière du FOV grossissent pour "absorber" la masse
#    de l'objet qui déborde. Les formes au centre restent à leur taille.
rec2.adjust_parameters(centers=True, radii=True, x_tol=move_tol, max_iter=2000)

# -- Étape 3 : compensation de forme --
#    Les formes à la frontière deviennent des ellipses allongées vers
#    l'intérieur du FOV : une bien meilleure approximation de "l'objet
#    coupé par le bord" qu'un disque.
rec2.adjust_parameters(centers=True, cov_matrices=True, x_tol=move_tol, max_iter=2000)

# -- Étape 4 : ré-ajustement final --
#    Les centres se replacent maintenant que les rayons/ellipses sont fixés.
rec2.adjust_parameters(centers=True, radii=True, x_tol=move_tol / 2, max_iter=1000)

rec.recorder.write_html(out_dir / "cloud2.html",
    title=f"otrec 2D -- a packing of balls, {rec.nb_points} shapes, random start",
    truth_edges=viz.contours(image, sino.extent),
)