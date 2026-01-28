import os

import matplotlib.colors
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import torch


def get_mean_node_activations(input_dict: dict) -> dict:
    output_dict = {}
    with torch.no_grad():
        for kk, activations in input_dict.items():
            mean_activations = activations.mean(dim = 0)
            output_dict[kk] = mean_activations.detach().cpu().tolist()
    return output_dict


def dict_to_square_matrix(input_dict: dict) -> np.array:
    """Function changes an input dictionary into a square np.array. Adds NaNs when the dimension of a dict key is less than of the final square matrix.

    Args:
        input_dict (dict)

    Returns:
        square_matrix (np.array)
    """
    means_dict = get_mean_node_activations(input_dict)
    max_number_of_nodes = max(len(v) for v in means_dict.values())
    number_of_layers = len(input_dict)
    square_matrix = np.full(
        (number_of_layers,max_number_of_nodes),
        np.nan
    )
    for idx, layer_key in enumerate(means_dict):
        layer = np.array(means_dict[layer_key])
        square_matrix[idx, :len(layer)] = layer

    return square_matrix


def plot(data: np.array, output_path: str) -> None:

    assert data.ndim == 2,"Diagnostics input must be a 2-D array"

    plt.ioff()
    nodes_numbers = np.array([0, 50, 100, 200])
    fig, ax = plt.subplots()
    NAP = ax.imshow(
        data.T,
        cmap="RdBu_r",
        interpolation="nearest",
        aspect="auto",
        origin="lower",
        norm=matplotlib.colors.CenteredNorm(),
    )
    colorbar = plt.colorbar(NAP)
    colorbar.set_label("Activation")
    ax.set_title("Neural Activation Pattern")
    ax.set_xlabel("Layers")
    ax.set_ylabel("Number of nodes")
    xtick_loc = ax.get_xticks().tolist()
    ax.xaxis.set_major_locator(matplotlib.ticker.FixedLocator(xtick_loc))
    ax.set_xticklabels(["", "en1", "en2", "en3", "de1", "de2", "de3", ""])
    ax.set_yticks(nodes_numbers)
    ax.figure.savefig(os.path.join(output_path, "diagnostics.pdf"))


def diagnose(input_path: str, output_path: str) -> None:
    data = np.load(input_path)
    if isinstance(data, np.lib.npyio.NpzFile):
        data = data[list(data.keys())[0]]
    plot(input, output_path)
    print(
        "Diagnostics saved as diagnostics.pdf in the diagnostics folder of your project."
    )
