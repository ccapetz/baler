"""
Example: Using Interactive Loss Plots in BALER

This example demonstrates how to generate interactive HTML visualizations
of BALER training progress.

Use Cases:
1. After training: Visualize how well the model converged
2. Comparing runs: Generate plots for different configurations
3. Sharing results: Email HTML files to collaborators
4. Presentations: Embed interactive plots in reports
"""

from pathlib import Path
from baler.modules.interactive_loss_plot import generate_loss_plot


def example_basic_usage():
    """
    Example 1: Basic usage after training.

    This is the most common use case - you've trained a BALER model
    and want to see the training progress interactively.
    """
    print("=" * 70)
    print("Example 1: Basic Usage")
    print("=" * 70)

    # Specify your BALER project directory
    # This directory should contain: output/training/loss_data.npy
    project_path = "workspaces/public_datasets/exafel1"

    print(f"\nGenerating interactive plot for: {project_path}")

    # Generate the plot - that's it!
    plot_path = generate_loss_plot(project_path)

    if plot_path:
        print(f"\n✓ Success!")
        print(f"  Plot saved to: {plot_path}")
        print(f"\nNext steps:")
        print(f"  1. Open {plot_path} in your web browser")
        print(f"  2. Hover over the plot to see exact loss values")
        print(f"  3. Click and drag to zoom into specific epoch ranges")
        print(f"  4. Double-click to reset zoom")
        print(f"  5. Click legend items to show/hide training or validation loss")
    else:
        print("\n✗ Failed to generate plot")
        print("  Make sure training has completed and loss_data.npy exists")


def example_custom_filename():
    """
    Example 2: Using custom output filename.

    Useful when you want specific naming conventions or are generating
    multiple plots for comparison.
    """
    print("\n\n" + "=" * 70)
    print("Example 2: Custom Output Filename")
    print("=" * 70)

    project_path = "workspaces/public_datasets/exafel1"

    # Specify custom filename
    custom_name = "exafel1_training_progress_jan2026.html"

    print(f"\nGenerating plot with custom name: {custom_name}")

    plot_path = generate_loss_plot(project_path, output_filename=custom_name)

    if plot_path:
        print(f"\n✓ Plot saved as: {plot_path.name}")


def example_multiple_projects():
    """
    Example 3: Generate plots for multiple projects.

    Useful for comparing different model configurations or datasets.
    """
    print("\n\n" + "=" * 70)
    print("Example 3: Multiple Projects Comparison")
    print("=" * 70)

    # List of projects to visualize
    projects = [
        "workspaces/public_datasets/exafel1",
        "workspaces/ATLAS_Workspace",
        "workspaces/CFD_workspace",
    ]

    print("\nGenerating plots for multiple projects...\n")

    generated_plots = []

    for project in projects:
        project_path = Path(project)

        # Check if project exists
        if not project_path.exists():
            print(f"⊗ Skipping {project} (not found)")
            continue

        # Generate plot with project-specific name
        output_name = f"{project_path.name}_loss_plot.html"

        print(f"Processing: {project_path.name}... ", end="")

        plot_path = generate_loss_plot(project, output_filename=output_name)

        if plot_path:
            generated_plots.append(plot_path)
            print("✓")
        else:
            print("✗ (no loss data)")

    if generated_plots:
        print(f"\n✓ Generated {len(generated_plots)} plots:")
        for plot in generated_plots:
            print(f"  - {plot}")
        print("\nNow you can:")
        print("  1. Open each plot in separate browser tabs")
        print("  2. Compare training convergence across projects")
        print("  3. Identify which configuration trained best")


def example_programmatic_use():
    """
    Example 4: Using in a training script.

    Shows how to integrate plot generation into your training workflow.
    """
    print("\n\n" + "=" * 70)
    print("Example 4: Integration with Training Script")
    print("=" * 70)

    print("\nExample code for your training script:")
    print()
    print("```python")
    print("# your_training_script.py")
    print()
    print("from baler.modules.training import train_model")
    print("from baler.modules.interactive_loss_plot import generate_loss_plot")
    print()
    print("# Train your model")
    print("config = load_config('config/myconfig.py')")
    print("model, metrics = train_model(config)")
    print()
    print("# Automatically generate interactive plot")
    print("plot_path = generate_loss_plot(config.project_path)")
    print()
    print("if plot_path:")
    print("    print(f'Training complete! View results: {plot_path}')")
    print("```")
    print()
    print("Benefits:")
    print("  • Instant visual feedback after training")
    print("  • No manual plot generation step")
    print("  • Consistent naming and organization")


def example_troubleshooting():
    """
    Example 5: Common issues and solutions.
    """
    print("\n\n" + "=" * 70)
    print("Example 5: Troubleshooting")
    print("=" * 70)

    print("\n📋 Common Issues and Solutions:\n")

    print("Issue: 'Loss data not found'")
    print("  Solution: Ensure training has completed successfully")
    print("  Check that: output/training/loss_data.npy exists in your project\n")

    print("Issue: 'Module plotly not found'")
    print("  Solution: Install plotly")
    print("  Command: pip install plotly>=5.0.0\n")

    print("Issue: HTML file won't open")
    print("  Solution: Check file permissions and location")
    print("  Try: Open manually through browser's File > Open menu\n")

    print("Issue: Plot shows but data looks wrong")
    print("  Solution: Verify loss_data.npy contains valid training data")
    print("  Check: Load the .npy file manually and inspect shape/values\n")

    print("Issue: Want to customize plot appearance")
    print("  Solution: Modify create_interactive_loss_plot() function")
    print("  Adjust: Colors, line styles, hover templates, etc.\n")


def main():
    """
    Run all examples.

    Note: Some examples may fail if the specified project directories
    don't exist on your system. This is expected - the examples show
    how to use the functionality, not necessarily run on every system.
    """
    print("\n" + "=" * 70)
    print("BALER Interactive Loss Plot - Examples")
    print("=" * 70)
    print("\nThese examples demonstrate how to generate interactive HTML")
    print("visualizations of BALER training progress.")
    print()

    # Run examples
    try:
        example_basic_usage()
    except Exception as e:
        print(f"Note: Example 1 requires existing project: {e}")

    try:
        example_custom_filename()
    except Exception as e:
        print(f"Note: Example 2 requires existing project: {e}")

    try:
        example_multiple_projects()
    except Exception as e:
        print(f"Note: Example 3 requires existing projects: {e}")

    example_programmatic_use()
    example_troubleshooting()

    print("\n" + "=" * 70)
    print("Examples complete!")
    print("=" * 70)
    print("\nQuick Start:")
    print("  1. Train a BALER model (or use existing workspace)")
    print("  2. Run: python -m baler.modules.interactive_loss_plot <project_path>")
    print("  3. Open the generated .html file in your browser")
    print("\nFor more info, see the documentation or module docstrings.")


if __name__ == "__main__":
    main()
