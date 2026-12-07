"""Command line interface to use the classifier"""

import click
from PIL import Image, UnidentifiedImageError

from mylib import classifier


@click.group()
def cli():
    """Command line interface to classify and resize images"""


@cli.command()
@click.argument("image_path", type=click.Path(exists=True))
def predict(image_path):
    """Predict the breed of a cat or a dog in an image

    Example: uv run python -m cli.cli predict images/dog.png
    """
    try:
        image = Image.open(image_path)
    except UnidentifiedImageError as error:
        raise click.ClickException("The file is not an image") from error
    model = classifier.Classifier()
    label = model.predict(image)
    click.echo(label)


@cli.command()
@click.argument("image_path", type=click.Path(exists=True))
@click.option("--width", type=int, required=True, help="New width of the image.")
@click.option("--height", type=int, required=True, help="New height of the image.")
@click.option("--output", default="resized.jpg", help="Path of the resized image.")
def resize(image_path, width, height, output):
    """Resize an image and save it

    Example: uv run python -m cli.cli resize images/dog.png --width 100 --height 100
    """
    try:
        image = Image.open(image_path)
    except UnidentifiedImageError as error:
        raise click.ClickException("The file is not an image") from error
    # JPEG does not accept transparency, so the image is converted to RGB
    image = image.convert("RGB")
    try:
        resized_image = classifier.resize(image, width, height)
    except ValueError as error:
        raise click.ClickException(str(error)) from error
    resized_image.save(output)
    click.echo(f"Resized image saved in {output}")


if __name__ == "__main__":
    cli()
