"""
Tests for interactive loss visualization module.

These tests verify:
1. Loss data loading from BALER output files
2. Interactive plot creation with Plotly
3. HTML generation and file output
4. Edge case handling (missing data, empty arrays, etc.)
"""

import pytest
import numpy as np
from pathlib import Path
import tempfile
import shutil

# Import the module we're testing
from baler.modules.interactive_loss_plot import (
    load_loss_data,
    create_interactive_loss_plot,
    generate_loss_plot,
)


# ============================================================================
# FIXTURES - Setup and teardown for tests
# ============================================================================


@pytest.fixture
def temp_project_dir():
    """
    Create a temporary BALER project directory structure.

    This mimics the actual BALER output structure:
    project_dir/
        output/
            training/
                loss_data.npy

    Yields:
        Path: Temporary project directory

    Cleanup:
        Automatically removes directory after test completes
    """
    # Create temporary directory
    temp_dir = Path(tempfile.mkdtemp())

    # Create BALER-style directory structure
    training_dir = temp_dir / "output" / "training"
    training_dir.mkdir(parents=True)

    # Create realistic loss data
    # Simulates 50 epochs of training with decreasing loss
    train_loss = np.linspace(0.1, 0.01, 50)  # Decreases from 0.1 to 0.01
    val_loss = np.linspace(0.15, 0.02, 50)  # Val loss slightly higher

    # Save in BALER's format: 2D array with shape (2, num_epochs)
    loss_array = np.array([train_loss, val_loss])
    np.save(training_dir / "loss_data.npy", loss_array)

    yield temp_dir

    # Cleanup: Remove temporary directory
    shutil.rmtree(temp_dir)


@pytest.fixture
def sample_loss_data():
    """
    Generate sample loss arrays for testing plot creation.

    Returns:
        tuple: (train_loss, val_loss) as numpy arrays
    """
    np.random.seed(42)  # Reproducible random data

    # Simulate realistic training: start high, decrease, plateau
    epochs = 30
    train_loss = 0.5 * np.exp(-np.arange(epochs) / 10) + 0.01
    val_loss = 0.6 * np.exp(-np.arange(epochs) / 10) + 0.02

    # Add some realistic noise
    train_loss += np.random.normal(0, 0.005, epochs)
    val_loss += np.random.normal(0, 0.008, epochs)

    return train_loss, val_loss


# ============================================================================
# TESTS FOR load_loss_data()
# ============================================================================


class TestLoadLossData:
    """Test suite for loss data loading functionality."""

    def test_load_valid_data(self, temp_project_dir):
        """
        Test loading valid loss data from BALER output.

        Verifies:
        - Function returns dict (not None)
        - Dict contains 'train_loss' and 'val_loss' keys
        - Arrays have correct length (50 epochs as set in fixture)
        - Values are reasonable (between 0 and 1)
        """
        result = load_loss_data(temp_project_dir)

        # Should successfully load
        assert result is not None
        assert isinstance(result, dict)

        # Should have both keys
        assert "train_loss" in result
        assert "val_loss" in result

        # Should have correct length
        assert len(result["train_loss"]) == 50
        assert len(result["val_loss"]) == 50

        # Values should be reasonable (losses between 0 and 1)
        assert np.all(result["train_loss"] >= 0)
        assert np.all(result["train_loss"] <= 1)

    def test_load_missing_file(self, temp_project_dir):
        """
        Test graceful handling when loss_data.npy doesn't exist.

        Scenario: User tries to generate plot before training completes.
        Expected: Returns None, doesn't crash.
        """
        # Remove the loss data file
        loss_file = temp_project_dir / "output" / "training" / "loss_data.npy"
        loss_file.unlink()

        result = load_loss_data(temp_project_dir)

        # Should return None, not crash
        assert result is None

    def test_load_training_only(self, temp_project_dir):
        """
        Test loading data with only training loss (no validation).

        Some BALER configs don't use validation sets.
        We should handle this gracefully.
        """
        # Save only training loss (1D array)
        train_only = np.linspace(0.1, 0.01, 30)
        loss_file = temp_project_dir / "output" / "training" / "loss_data.npy"
        np.save(loss_file, train_only)

        result = load_loss_data(temp_project_dir)

        assert result is not None
        assert len(result["train_loss"]) == 30
        # Val loss should be empty array
        assert len(result["val_loss"]) == 0

    def test_load_with_path_string(self, temp_project_dir):
        """
        Test that function accepts both Path objects and strings.

        Users might pass either type, should work with both.
        """
        # Pass as string instead of Path
        result = load_loss_data(str(temp_project_dir))

        assert result is not None
        assert len(result["train_loss"]) == 50

    def test_load_corrupted_data(self, temp_project_dir):
        """
        Test handling of corrupted/invalid numpy file.

        Scenario: File exists but contains invalid data.
        Expected: Returns None, prints error message.
        """
        # Overwrite with invalid data
        loss_file = temp_project_dir / "output" / "training" / "loss_data.npy"
        with open(loss_file, "wb") as f:
            f.write(b"not a valid numpy file")

        result = load_loss_data(temp_project_dir)

        # Should handle gracefully
        assert result is None


# ============================================================================
# TESTS FOR create_interactive_loss_plot()
# ============================================================================


class TestCreateInteractiveLossPlot:
    """Test suite for interactive plot creation."""

    def test_create_plot_with_both_losses(self, sample_loss_data):
        """
        Test creating plot with both training and validation loss.

        This is the standard use case.
        """
        train_loss, val_loss = sample_loss_data

        fig = create_interactive_loss_plot(train_loss, val_loss)

        # Verify figure object created
        assert fig is not None

        # Should have 2 traces (train + val)
        assert len(fig.data) == 2

        # Verify trace names
        assert fig.data[0].name == "Training Loss"
        assert fig.data[1].name == "Validation Loss"

        # Verify data length matches input
        assert len(fig.data[0].y) == len(train_loss)
        assert len(fig.data[1].y) == len(val_loss)

        # Verify x-axis starts at epoch 1 (not 0)
        assert fig.data[0].x[0] == 1
        assert fig.data[1].x[0] == 1

    def test_create_plot_training_only(self, sample_loss_data):
        """
        Test creating plot with only training loss.

        When val_loss is None or empty, should still work.
        """
        train_loss, _ = sample_loss_data

        # Test with None
        fig = create_interactive_loss_plot(train_loss, val_loss=None)
        assert len(fig.data) == 1
        assert fig.data[0].name == "Training Loss"

        # Test with empty array
        fig = create_interactive_loss_plot(train_loss, val_loss=np.array([]))
        assert len(fig.data) == 1

    def test_plot_has_correct_styling(self, sample_loss_data):
        """
        Verify the plot has proper styling and configuration.

        Good visualizations need:
        - Clear title
        - Labeled axes
        - Appropriate colors
        - Hover information
        """
        train_loss, val_loss = sample_loss_data
        fig = create_interactive_loss_plot(train_loss, val_loss)

        # Check layout properties
        assert "Training Progress" in fig.layout.title.text
        assert fig.layout.xaxis.title.text == "Epoch"
        assert fig.layout.yaxis.title.text == "Loss (MSE)"

        # Check hover mode
        assert fig.layout.hovermode == "x unified"

        # Check template
        assert fig.layout.template.layout.colorway is not None

    def test_plot_with_single_epoch(self):
        """
        Edge case: Only one epoch of data.

        This could happen if training stopped immediately.
        Plot should still render without errors.
        """
        train_loss = np.array([0.5])
        val_loss = np.array([0.6])

        fig = create_interactive_loss_plot(train_loss, val_loss)

        assert fig is not None
        assert len(fig.data) == 2
        assert len(fig.data[0].y) == 1

    def test_plot_with_many_epochs(self):
        """
        Test with large number of epochs (500).

        Ensures plot handles large datasets efficiently.
        """
        train_loss = np.linspace(1.0, 0.01, 500)
        val_loss = np.linspace(1.2, 0.02, 500)

        fig = create_interactive_loss_plot(train_loss, val_loss)

        assert fig is not None
        assert len(fig.data[0].y) == 500


# ============================================================================
# TESTS FOR generate_loss_plot()
# ============================================================================


class TestGenerateLossPlot:
    """Test suite for end-to-end HTML generation."""

    def test_generate_plot_success(self, temp_project_dir):
        """
        Test successful generation of HTML plot file.

        This is the main use case - user runs generate_loss_plot()
        and gets an HTML file they can open in browser.
        """
        output_path = generate_loss_plot(temp_project_dir)

        # Should return valid path
        assert output_path is not None
        assert isinstance(output_path, Path)

        # File should exist
        assert output_path.exists()

        # Should be HTML file
        assert output_path.suffix == ".html"

        # Should be in output directory
        assert "output" in str(output_path)

        # File should have content (not empty)
        assert output_path.stat().st_size > 1000  # HTML with Plotly is >1KB

    def test_generate_plot_custom_filename(self, temp_project_dir):
        """
        Test using custom output filename.

        Users might want specific naming conventions.
        """
        custom_name = "my_training_results.html"
        output_path = generate_loss_plot(temp_project_dir, output_filename=custom_name)

        assert output_path.name == custom_name
        assert output_path.exists()

    def test_generate_plot_no_data(self, temp_project_dir):
        """
        Test behavior when no loss data exists.

        Should return None and not crash.
        """
        # Remove loss data
        loss_file = temp_project_dir / "output" / "training" / "loss_data.npy"
        loss_file.unlink()

        output_path = generate_loss_plot(temp_project_dir)

        # Should return None gracefully
        assert output_path is None

    def test_html_file_content(self, temp_project_dir):
        """
        Test that generated HTML file contains expected elements.

        Verifies the HTML is valid and complete.
        """
        output_path = generate_loss_plot(temp_project_dir)

        # Read HTML content
        with open(output_path, "r", encoding="utf-8") as f:
            html_content = f.read()

        # Should contain Plotly
        assert "plotly" in html_content.lower()

        # Should have expected text
        assert "Training Progress" in html_content
        assert "Training Loss" in html_content

        # Should be valid HTML
        assert "<html>" in html_content or "<!DOCTYPE html>" in html_content
        assert "</html>" in html_content

    def test_output_directory_creation(self, temp_project_dir):
        """
        Test that function creates output directory if it doesn't exist.

        Robustness: Don't fail if directory structure isn't perfect.
        """
        # Remove output directory entirely
        output_dir = temp_project_dir / "output"
        if output_dir.exists():
            shutil.rmtree(output_dir)

        # Recreate just the training directory with data
        training_dir = temp_project_dir / "output" / "training"
        training_dir.mkdir(parents=True)

        # Add loss data back
        loss_array = np.array([np.linspace(0.1, 0.01, 20), np.linspace(0.15, 0.02, 20)])
        np.save(training_dir / "loss_data.npy", loss_array)

        # Should still work
        output_path = generate_loss_plot(temp_project_dir)
        assert output_path is not None
        assert output_path.exists()


# ============================================================================
# INTEGRATION TESTS
# ============================================================================


class TestIntegration:
    """Integration tests for complete workflows."""

    def test_full_workflow(self, temp_project_dir):
        """
        Test complete workflow from project to HTML.

        Simulates: User trains model → Generates plot → Opens in browser
        """
        # Step 1: Load data (simulates post-training)
        loss_data = load_loss_data(temp_project_dir)
        assert loss_data is not None

        # Step 2: Create plot
        fig = create_interactive_loss_plot(
            loss_data["train_loss"], loss_data["val_loss"]
        )
        assert fig is not None

        # Step 3: Generate HTML
        output_path = generate_loss_plot(temp_project_dir)
        assert output_path is not None
        assert output_path.exists()

        # Verify the whole pipeline worked
        assert output_path.stat().st_size > 10000  # Reasonable file size

    def test_multiple_runs_same_directory(self, temp_project_dir):
        """
        Test generating plot multiple times (e.g., after re-training).

        Should overwrite previous plot without issues.
        """
        # Generate plot first time
        output1 = generate_loss_plot(temp_project_dir, "plot1.html")
        assert output1.exists()

        # Generate again with different filename
        output2 = generate_loss_plot(temp_project_dir, "plot2.html")
        assert output2.exists()

        # Both should exist
        assert output1.exists()
        assert output2.exists()

        # Should be different files
        assert output1 != output2


# ============================================================================
# RUN TESTS
# ============================================================================

if __name__ == "__main__":
    # Run tests with verbose output
    pytest.main([__file__, "-v", "--tb=short"])
