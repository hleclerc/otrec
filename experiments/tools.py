import matplotlib.pyplot as plt

def plot(image, sino, reconstruction, sino_data):
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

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
