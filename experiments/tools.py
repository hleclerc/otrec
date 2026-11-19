import matplotlib.pyplot as plt
import numpy as np

def astro_reconstruc(shape_image, sino):
    import astra

    sino_data = np.asarray(sino.values, dtype=np.float32)
    n = shape_image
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
    astra.algorithm.delete(algorithm_id)
    astra.data2d.delete([sinogram_id, reconstruction_id])
    astra.projector.delete(projector_id)
    return reconstruction

def plot(image, sino, reconstruction):
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    sino_data = np.asarray(sino.values, dtype=np.float32)
    axes[0].imshow(
        image,
        cmap="gray",
        extent=[
            -sino.extent / 2, sino.extent / 2,
            -sino.extent / 2, sino.extent / 2,
        ],
    )
    axes[0].set_title("Image originale")

    axes[1].imshow(sino_data, cmap="gray", aspect="auto",)
    axes[1].set_title("Sinogramme")
    axes[1].set_xlabel("Détecteur")
    axes[1].set_ylabel("Vue")

    axes[2].imshow(
        reconstruction,
        cmap="gray",
        extent=[
            -sino.extent / 2, sino.extent / 2,
            -sino.extent / 2, sino.extent / 2,
        ],
    )
    axes[2].set_title("Reconstruction ASTRA - FBP")

    for ax in axes:
        ax.set_aspect("equal")

    plt.tight_layout()
    plt.show()
