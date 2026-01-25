# import matplotlib.pyplot as plt
# import numpy as np
# from tqdm import trange

# def plot_mnist_results(project_path, config):
#     """Plots MNIST results in a grid showing original, reconstructed, and difference."""
#     print("=== Plotting MNIST Results ===")
    
#     # Load data
#     data = np.load(config.input_path)["data"]
#     data_decompressed = np.load(project_path + "/decompressed_output/decompressed.npz")["data"]
    
#     # Determine number of samples to plot
#     n_samples = min(getattr(config, 'max_plot_samples', 100), len(data))
#     n_rows = min(10, n_samples)
#     n_cols = 3  # Original, Reconstructed, Difference
    
#     # Create figure
#     fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 1.5*n_rows))
#     fig.suptitle('MNIST Autoencoder Results', fontsize=16)
    
#     # Plot images
#     for i in range(n_rows):
#         # Original
#         axes[i,0].imshow(data[i].reshape(28,28), cmap='gray')
#         axes[i,0].axis('off')
#         if i == 0:
#             axes[i,0].set_title('Original')
            
#         # Reconstructed
#         axes[i,1].imshow(data_decompressed[i].reshape(28,28), cmap='gray')
#         axes[i,1].axis('off')
#         if i == 0:
#             axes[i,1].set_title('Reconstructed')
            
#         # Difference
#         diff = data[i] - data_decompressed[i]
#         axes[i,2].imshow(diff.reshape(28,28), cmap='RdBu', center=0)
#         axes[i,2].axis('off')
#         if i == 0:
#             axes[i,2].set_title('Difference')
    
#     plt.tight_layout()
#     plt.savefig(project_path + "/plotting/mnist_results.png", bbox_inches='tight', dpi=150)
#     plt.close()
    
#     print(f"Results saved to {project_path}/plotting/mnist_results.png")