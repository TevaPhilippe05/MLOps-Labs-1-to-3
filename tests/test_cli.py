"""Integration tests of the CLI (cli/cli.py)"""

from pathlib import Path

import pytest
from click.testing import CliRunner
from PIL import Image

from cli.cli import cli
from mylib import classifier

IMAGE_PATH = str(Path(__file__).parent.parent / "images" / "dog.png")


@pytest.fixture
def runner():
    """Create the CliRunner used to call the commands"""
    return CliRunner()


def test_predict(runner):
    """Check that the command predict shows one of the class names"""
    result = runner.invoke(cli, ["predict", IMAGE_PATH])
    assert result.exit_code == 0
    assert result.output.strip() in classifier.Classifier().class_names


def test_predict_not_an_image(runner, tmp_path):
    """Check that the command predict refuses a file that is not an image"""
    fake_image = tmp_path / "fake.png"
    fake_image.write_text("hello")
    result = runner.invoke(cli, ["predict", str(fake_image)])
    assert result.exit_code == 1
    assert "The file is not an image" in result.output


def test_resize(runner, tmp_path):
    """Check that the command resize saves the image with the new size"""
    output = str(tmp_path / "small.jpg")
    command = [
        "resize",
        IMAGE_PATH,
        "--width",
        "60",
        "--height",
        "40",
        "--output",
        output,
    ]
    result = runner.invoke(cli, command)
    assert result.exit_code == 0
    assert Image.open(output).size == (60, 40)


def test_resize_wrong_size(runner):
    """Check that the command resize refuses a width that is not positive"""
    result = runner.invoke(
        cli, ["resize", IMAGE_PATH, "--width", "0", "--height", "40"]
    )
    assert result.exit_code == 1
    assert "Width and height must be positive" in result.output
