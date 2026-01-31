# Interactive Training Loss Visualization

Generate interactive HTML plots for BALER training progress.

## Overview

This module replaces static PDF loss plots with interactive HTML visualizations that scientists can explore in their browser. Users can zoom, pan, and hover for exact values - making it easier to analyze training convergence and identify issues.

## Quick Start

### Basic Usage

After training a BALER model:

```python
from baler.modules.interactive_loss_plot import generate_loss_plot

# Generate interactive plot
plot_path = generate_loss_plot('workspaces/myproject')

# Open the .html file in your browser
print(f"View plot: {plot_path}")
```

### Command Line

```bash
# From BALER root directory
python -m baler.modules.interactive_loss_plot workspaces/myproject

# Output: training_loss_interactive.html in project's output/ directory
```

## What You Get

The generated HTML plot includes:

- **Interactive training loss curve** (blue line)
- **Interactive validation loss curve** (red line, if available)
- **Hover tooltips** showing exact epoch and loss values
- **Zoom controls** - click and drag to zoom into specific regions
- **Pan controls** - shift+drag to move around when zoomed
- **Legend toggle** - click to show/hide individual traces
- **Reset button** - double-click to restore original view

## Features

### 1. Self-Contained HTML

The generated HTML file:
- ✅ Works in any modern browser (Chrome, Firefox, Safari, Edge)
- ✅ No internet connection required (after initial load)*
- ✅ Can be emailed to collaborators
- ✅ Can be hosted on internal web servers
- ✅ No external dependencies needed to view

*Uses Plotly CDN for smaller file size. For fully offline use, modify `include_plotlyjs=True` in the code.

### 2. Better Than Static PDFs

| Feature | Static PDF | Interactive HTML |
|---------|-----------|------------------|
| Exact values on hover | ❌ | ✅ |
| Zoom into epochs | ❌ | ✅ |
| Pan when zoomed | ❌ | ✅ |
| Toggle traces on/off | ❌ | ✅ |
| Shareable | ✅ | ✅ |
| File size | Small | Medium (~500KB) |

### 3. Training Progress Insights

The interactive plot helps you:
- **Identify overfitting**: Val loss increases while train loss decreases
- **Check convergence**: See if loss plateaued or still decreasing
- **Spot issues**: Sudden spikes or instabilities
- **Compare epochs**: Zoom to specific training phases
- **Make decisions**: Determine if you need more epochs

## API Reference

### Main Functions

#### `generate_loss_plot(project_path, output_filename)`

Generate an interactive HTML plot of training progress.

**Parameters:**
- `project_path` (str or Path): Path to BALER project directory containing `output/training/loss_data.npy`
- `output_filename` (str, optional): Name for HTML file. Default: `'training_loss_interactive.html'`

**Returns:**
- `Path`: Path to generated HTML file, or `None` if generation failed

**Example:**
```python
plot_path = generate_loss_plot('workspaces/exafel1')
if plot_path:
    print(f"Success: {plot_path}")
else:
    print("Failed - check that training has completed")
```

---

#### `load_loss_data(project_path)`

Load training and validation loss from BALER output files.

**Parameters:**
- `project_path` (str or Path): Path to BALER project directory

**Returns:**
- `dict` or `None`: Dictionary with keys `'train_loss'` and `'val_loss'` (numpy arrays), or `None` if data not found

**Example:**
```python
data = load_loss_data('workspaces/myproject')
if data:
    print(f"Trained for {len(data['train_loss'])} epochs")
    print(f"Final train loss: {data['train_loss'][-1]:.6f}")
```

---

#### `create_interactive_loss_plot(train_loss, val_loss)`

Create a Plotly figure for loss visualization.

**Parameters:**
- `train_loss` (array-like): Training loss values per epoch
- `val_loss` (array-like, optional): Validation loss values per epoch

**Returns:**
- `plotly.graph_objects.Figure`: Interactive plot figure

**Example:**
```python
import numpy as np

train = np.array([0.5, 0.3, 0.2, 0.15])
val = np.array([0.6, 0.35, 0.25, 0.18])

fig = create_interactive_loss_plot(train, val)
fig.write_html('my_custom_plot.html')
```

## Integration Examples

### In Training Scripts

```python
# train_model.py

from baler.modules.training import train_model
from baler.modules.interactive_loss_plot import generate_loss_plot

# Train model
config = load_config('config/myconfig.py')
model = train_model(config)

# Auto-generate plot
generate_loss_plot(config.project_path)
print("Training complete! Check output/ directory for interactive plot.")
```

### Batch Processing

```python
# compare_runs.py

from pathlib import Path
from baler.modules.interactive_loss_plot import generate_loss_plot

projects = [
    "workspaces/run1_baseline",
    "workspaces/run2_larger_latent",
    "workspaces/run3_deeper_network"
]

for project in projects:
    plot_name = f"{Path(project).name}_loss.html"
    generate_loss_plot(project, output_filename=plot_name)

print("Generated plots for all runs - compare in browser!")
```

## Requirements

- **Python**: 3.7+
- **Required packages**:
  - `plotly >= 5.0.0`
  - `numpy >= 1.20.0`

Install with:
```bash
pip install plotly>=5.0.0
```

## File Structure

After running `generate_loss_plot()`:

```
workspaces/myproject/
├── output/
│   ├── training/
│   │   └── loss_data.npy          # Source data (created by BALER)
│   └── training_loss_interactive.html  # Generated plot (NEW)
├── config/
└── data/
```

## Troubleshooting

### "Loss data not found"

**Problem**: The function can't find `output/training/loss_data.npy`

**Solutions**:
1. Ensure training has completed successfully
2. Check that you're pointing to the correct project directory
3. Verify the file exists: `ls workspaces/myproject/output/training/`

### "Module 'plotly' not found"

**Problem**: Plotly is not installed

**Solution**:
```bash
pip install plotly>=5.0.0
```

### HTML file is too large

**Problem**: Generated HTML is several MB

**Cause**: By default, Plotly loads from CDN (smaller files but needs internet)

**Solution for offline use**:
Modify line in `generate_loss_plot()`:
```python
# Change from:
include_plotlyjs='cdn'

# To:
include_plotlyjs=True
```
This embeds Plotly (~3MB) but works fully offline.

### Plot doesn't show validation loss

**Situation**: Only training loss appears

**Explanation**: Your BALER configuration may not use a validation set. This is normal - the plot will show only training loss.

## Technical Details

### Data Format

BALER saves loss data as:
```python
loss_array = np.array([
    [train_epoch1, train_epoch2, ...],  # Row 0: Training loss
    [val_epoch1, val_epoch2, ...]        # Row 1: Validation loss
])
np.save('output/training/loss_data.npy', loss_array)
```

### Plot Configuration

Default settings:
- **Colors**: Blue (#3498db) for training, Red (#e74c3c) for validation
- **Mode**: Lines + markers for visibility
- **Hover**: Shows epoch number and loss value to 6 decimal places
- **Template**: 'plotly_white' for clean, publication-ready appearance
- **Height**: 500px (configurable in code)

### Browser Compatibility

Tested and working in:
- ✅ Chrome 90+
- ✅ Firefox 88+
- ✅ Safari 14+
- ✅ Edge 90+

Requires JavaScript enabled.

## Customization

### Custom Colors

Edit `create_interactive_loss_plot()`:
```python
line=dict(
    color='#YOUR_HEX_COLOR',  # Change this
    width=2
)
```

### Custom Title

```python
fig.update_layout(
    title='My Custom Title'
)
```

### Export to Image

Install kaleido:
```bash
pip install kaleido
```

Then:
```python
fig = create_interactive_loss_plot(train_loss, val_loss)
fig.write_image('training_loss.png', width=1200, height=600)
```

## Future Enhancements

Potential additions (contributions welcome):
- [ ] Side-by-side comparison of multiple runs
- [ ] Automatic outlier detection (spike identification)
- [ ] Epoch annotations (e.g., learning rate changes)
- [ ] Export to PDF while preserving some interactivity
- [ ] Real-time updating during training

## Contributing

To improve this module:

1. Add features to `interactive_loss_plot.py`
2. Add tests to `test_interactive_loss_plot.py`
3. Update examples in `example_loss_plots.py`
4. Update this README

All PRs should maintain the module's focused scope: **loss visualization only**.

## License

Same as BALER project.

## Questions?

- Check examples: `examples/example_loss_plots.py`
- Read module docstrings: `help(generate_loss_plot)`
- Open an issue on GitHub