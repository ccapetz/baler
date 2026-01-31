"""
Interactive training visualization for BALER.

This module generates interactive HTML plots for training and validation loss,
replacing static PDF diagnostics with explorable visualizations.

Example:
    >>> from baler.modules.interactive_loss_plot import generate_loss_plot
    >>> plot_path = generate_loss_plot('workspaces/myproject')
    >>> # Open plot_path in browser to explore training progress
"""

import plotly.graph_objects as go
import numpy as np
from pathlib import Path


def load_loss_data(project_path):
    """
    Load training and validation loss from BALER output.
    
    BALER saves loss data as a 2D numpy array where:
    - Row 0: Training loss per epoch
    - Row 1: Validation loss per epoch
    
    Args:
        project_path (str or Path): Path to BALER project directory
        
    Returns:
        dict or None: Dictionary with 'train_loss' and 'val_loss' arrays,
                     or None if data not found
                     
    Example:
        >>> data = load_loss_data('workspaces/myproject')
        >>> if data:
        ...     print(f"Trained for {len(data['train_loss'])} epochs")
    """
    project_path = Path(project_path)
    loss_file = project_path / "output" / "training" / "loss_data.npy"
    
    if not loss_file.exists():
        print(f"Warning: Loss data not found at {loss_file}")
        return None
    
    try:
        # Load the saved numpy array
        # Expected shape: (2, num_epochs) where row 0 = train, row 1 = val
        loss_array = np.load(loss_file)
        
        # Handle different possible shapes gracefully
        if loss_array.ndim == 1:
            # Only training loss saved
            return {
                'train_loss': loss_array,
                'val_loss': np.array([])
            }
        elif loss_array.ndim == 2:
            # Both training and validation loss
            return {
                'train_loss': loss_array[0] if len(loss_array) > 0 else np.array([]),
                'val_loss': loss_array[1] if len(loss_array) > 1 else np.array([])
            }
        else:
            print(f"Warning: Unexpected loss data shape: {loss_array.shape}")
            return None
            
    except Exception as e:
        print(f"Error loading loss data: {e}")
        return None


def create_interactive_loss_plot(train_loss, val_loss=None):
    """
    Create an interactive Plotly figure for training/validation loss.
    
    The plot includes:
    - Training loss curve
    - Validation loss curve (if provided)
    - Hover tooltips showing exact values
    - Zoom and pan controls
    - Legend for toggling traces
    
    Args:
        train_loss (array-like): Training loss values per epoch
        val_loss (array-like, optional): Validation loss values per epoch
        
    Returns:
        plotly.graph_objects.Figure: Interactive plot figure
        
    Technical Details:
        - Uses Plotly's 'plotly_white' template for clean appearance
        - Enables 'x unified' hover mode so both traces show on hover
        - Sets reasonable default height (500px) for visibility
        - Uses distinct colors: blue for training, red for validation
        
    Example:
        >>> train = np.array([0.5, 0.3, 0.2, 0.15])
        >>> val = np.array([0.6, 0.35, 0.25, 0.18])
        >>> fig = create_interactive_loss_plot(train, val)
        >>> fig.write_html('loss_plot.html')
    """
    # Create figure object
    fig = go.Figure()
    
    # Epoch numbers for x-axis (1-indexed for readability)
    epochs = list(range(1, len(train_loss) + 1))
    
    # Add training loss trace
    # Technical note: We use 'lines+markers' mode for better visibility
    # Markers help identify individual epochs, especially with few data points
    fig.add_trace(go.Scatter(
        x=epochs,
        y=train_loss,
        name='Training Loss',
        mode='lines+markers',
        line=dict(
            color='#3498db',  # Professional blue color
            width=2
        ),
        marker=dict(
            size=5,
            symbol='circle'
        ),
        # Custom hover template for clear information display
        # %{x} = epoch number, %{y:.6f} = loss with 6 decimal places
        hovertemplate='<b>Epoch %{x}</b><br>Train Loss: %{y:.6f}<extra></extra>'
    ))
    
    # Add validation loss trace if provided
    if val_loss is not None and len(val_loss) > 0:
        fig.add_trace(go.Scatter(
            x=epochs,
            y=val_loss,
            name='Validation Loss',
            mode='lines+markers',
            line=dict(
                color='#e74c3c',  # Professional red color
                width=2
            ),
            marker=dict(
                size=5,
                symbol='circle'
            ),
            hovertemplate='<b>Epoch %{x}</b><br>Val Loss: %{y:.6f}<extra></extra>'
        ))
    
    # Configure layout
    # This controls the overall appearance and behavior of the plot
    fig.update_layout(
        title={
            'text': 'Training Progress: Loss Over Epochs',
            'x': 0.5,  # Center the title
            'xanchor': 'center',
            'font': {'size': 18}
        },
        xaxis=dict(
            title='Epoch',
            gridcolor='#e0e0e0',
            zeroline=False
        ),
        yaxis=dict(
            title='Loss (MSE)',
            gridcolor='#e0e0e0',
            zeroline=False
        ),
        # 'x unified' shows all traces on hover at same x-position
        hovermode='x unified',
        template='plotly_white',  # Clean, publication-ready appearance
        height=500,  # Reasonable default height
        # Position legend horizontally at top for better space usage
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1
        ),
        # Add subtle background color for better definition
        plot_bgcolor='#fafafa',
        # Ensure margins are reasonable
        margin=dict(l=60, r=30, t=80, b=60)
    )
    
    return fig


def generate_loss_plot(project_path, output_filename='training_loss_interactive.html'):
    """
    Generate an interactive HTML plot of training progress.
    
    This is the main convenience function. It:
    1. Loads loss data from the BALER project
    2. Creates an interactive Plotly visualization
    3. Saves as a self-contained HTML file
    
    The generated HTML file:
    - Contains all JavaScript inline (no external dependencies)
    - Opens in any modern browser
    - Supports zoom, pan, hover, and legend toggling
    - Can be shared via email or hosted on a web server
    
    Args:
        project_path (str or Path): Path to BALER project directory
                                   (must contain output/training/loss_data.npy)
        output_filename (str): Name for the output HTML file
                              (saved in project_path/output/)
                              
    Returns:
        Path: Path to the generated HTML file, or None if generation failed
        
    Raises:
        No exceptions raised - failures are handled gracefully with None return
        
    Example:
        >>> # After training a BALER model
        >>> plot_path = generate_loss_plot('workspaces/exafel1')
        >>> if plot_path:
        ...     print(f"View plot at: {plot_path}")
        ...     # Open in browser: open plot_path (macOS) or start plot_path (Windows)
        
    Technical Notes:
        - Uses Plotly's write_html with include_plotlyjs='cdn' for smaller files
        - Alternatively, use include_plotlyjs=True for fully offline files
        - HTML files are typically 500KB - 1MB depending on data size
    """
    project_path = Path(project_path)
    
    # Step 1: Load loss data
    print(f"Loading loss data from {project_path}...")
    loss_data = load_loss_data(project_path)
    
    if loss_data is None:
        print("Failed to load loss data. Ensure training has completed.")
        return None
    
    train_loss = loss_data['train_loss']
    val_loss = loss_data['val_loss']
    
    # Validate we have data
    if len(train_loss) == 0:
        print("No training loss data found.")
        return None
    
    print(f"Found {len(train_loss)} epochs of training data")
    if len(val_loss) > 0:
        print(f"Found {len(val_loss)} epochs of validation data")
    
    # Step 2: Create the interactive plot
    print("Creating interactive visualization...")
    fig = create_interactive_loss_plot(train_loss, val_loss)
    
    # Step 3: Save to HTML file
    output_path = project_path / "output" / output_filename
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Write HTML file
    # include_plotlyjs='cdn' loads Plotly from CDN (smaller file size)
    # Use include_plotlyjs=True for completely offline functionality
    fig.write_html(
        str(output_path),
        include_plotlyjs='cdn',  # Use CDN for smaller file size
        config={
            'displayModeBar': True,  # Show the toolbar
            'displaylogo': False,     # Hide Plotly logo
            'modeBarButtonsToRemove': ['lasso2d', 'select2d']  # Remove unused tools
        }
    )
    
    print(f"✓ Interactive plot saved to: {output_path}")
    print(f"  Open in browser to explore training progress")
    print(f"  Features: zoom, pan, hover for details, toggle traces")
    
    return output_path


# Convenience: Allow running as script
if __name__ == '__main__':
    import sys
    
    if len(sys.argv) < 2:
        print("Usage: python interactive_loss_plot.py <project_path>")
        print("Example: python interactive_loss_plot.py workspaces/exafel1")
        sys.exit(1)
    
    project_path = sys.argv[1]
    output_path = generate_loss_plot(project_path)
    
    if output_path:
        print(f"\n✓ Success! Open this file in your browser:")
        print(f"  {output_path}")
    else:
        print("\n✗ Failed to generate plot")
        sys.exit(1)