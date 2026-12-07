"""Training of a pet breed classifier with transfer learning, tracked with MLflow"""

import click
import mlflow
import optuna
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset, random_split
from torchvision import datasets, models, transforms

EXPERIMENT_NAME = "pet-breed-classifier"
REGISTERED_MODEL_NAME = "pet-breed-classifier"
DATA_DIR = "data"
SEED = 42
# Only a part of the images is used so that the training is fast on a CPU
TRAIN_IMAGES = 1000
VAL_IMAGES = 300


class Normalize(nn.Module):
    """Normalize the images with the mean and the standard deviation of ImageNet"""

    def __init__(self):
        super().__init__()
        self.register_buffer(
            "mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        )
        self.register_buffer(
            "std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        )

    def forward(self, images):
        """Apply the normalization"""
        return (images - self.mean) / self.std


def get_datasets():
    """Load the train, validation and test sets and the class names"""
    transform = transforms.Compose(
        [transforms.Resize((224, 224)), transforms.ToTensor()]
    )
    trainval_set = datasets.OxfordIIITPet(
        DATA_DIR, split="trainval", transform=transform, download=True
    )
    test_set = datasets.OxfordIIITPet(
        DATA_DIR, split="test", transform=transform, download=True
    )
    generator = torch.Generator().manual_seed(SEED)
    train_set, val_set = random_split(trainval_set, [0.8, 0.2], generator=generator)
    train_set = Subset(train_set, range(TRAIN_IMAGES))
    val_set = Subset(val_set, range(VAL_IMAGES))
    return train_set, val_set, test_set, trainval_set.classes


def build_model(model_name, num_classes):
    """Load a pretrained model, freeze it and replace its last layer"""
    # Fixed seed so that the new last layer starts with the same weights in every run
    torch.manual_seed(SEED)
    if model_name == "mobilenet_v2":
        backbone = models.mobilenet_v2(weights="IMAGENET1K_V1")
        for parameter in backbone.parameters():
            parameter.requires_grad = False
        in_features = backbone.classifier[1].in_features
        backbone.classifier[1] = nn.Linear(in_features, num_classes)
    elif model_name == "mobilenet_v3_small":
        backbone = models.mobilenet_v3_small(weights="IMAGENET1K_V1")
        for parameter in backbone.parameters():
            parameter.requires_grad = False
        in_features = backbone.classifier[3].in_features
        backbone.classifier[3] = nn.Linear(in_features, num_classes)
    else:
        raise ValueError("Unknown model: " + model_name)
    return nn.Sequential(Normalize(), backbone)


def train_one_epoch(model, loader, loss_function, optimizer):
    """Train the model on all the batches once and return the loss and the accuracy"""
    model.train()
    total_loss = 0
    correct = 0
    total = 0
    for images, labels in loader:
        optimizer.zero_grad()
        outputs = model(images)
        loss = loss_function(outputs, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * len(labels)
        correct += (outputs.argmax(dim=1) == labels).sum().item()
        total += len(labels)
    return total_loss / total, correct / total


def evaluate(model, loader, loss_function):
    """Compute the loss and the accuracy of the model without training it"""
    model.eval()
    total_loss = 0
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in loader:
            outputs = model(images)
            loss = loss_function(outputs, labels)
            total_loss += loss.item() * len(labels)
            correct += (outputs.argmax(dim=1) == labels).sum().item()
            total += len(labels)
    return total_loss / total, correct / total


def train_model(
    model_name,
    batch_size,
    learning_rate,
    epochs,
    register=False,
    nested=False,
    trial=None,
):
    """Train a model, log the run in MLflow and return the validation accuracy"""
    train_set, val_set, _, class_names = get_datasets()
    generator = torch.Generator().manual_seed(SEED)
    train_loader = DataLoader(
        train_set,
        batch_size=batch_size,
        shuffle=True,
        generator=generator,
        num_workers=2,
    )
    val_loader = DataLoader(val_set, batch_size=batch_size, num_workers=2)

    model = build_model(model_name, len(class_names))
    loss_function = nn.CrossEntropyLoss()
    trainable_parameters = []
    for parameter in model.parameters():
        if parameter.requires_grad:
            trainable_parameters.append(parameter)
    optimizer = torch.optim.Adam(trainable_parameters, lr=learning_rate)

    run_name = f"{model_name}_bs{batch_size}_lr{learning_rate:.5f}_ep{epochs}"
    with mlflow.start_run(run_name=run_name, nested=nested):
        mlflow.log_params(
            {
                "model_name": model_name,
                "batch_size": batch_size,
                "learning_rate": learning_rate,
                "epochs": epochs,
                "optimizer": "Adam",
                "loss": "CrossEntropyLoss",
                "pretrained_weights": "IMAGENET1K_V1",
                "image_size": 224,
                "dataset": "Oxford-IIIT Pet",
                "train_val_split": "80/20 of trainval",
                "train_images": TRAIN_IMAGES,
                "val_images": VAL_IMAGES,
                "seed": SEED,
            }
        )
        mlflow.log_dict({"class_names": class_names}, "class_names.json")

        for epoch in range(epochs):
            train_loss, train_accuracy = train_one_epoch(
                model, train_loader, loss_function, optimizer
            )
            val_loss, val_accuracy = evaluate(model, val_loader, loss_function)
            mlflow.log_metrics(
                {
                    "train_loss": train_loss,
                    "train_accuracy": train_accuracy,
                    "val_loss": val_loss,
                    "val_accuracy": val_accuracy,
                },
                step=epoch,
            )
            print(
                f"Epoch {epoch + 1}/{epochs}: train accuracy {train_accuracy:.3f}, "
                f"val accuracy {val_accuracy:.3f}"
            )

            if trial is not None:
                trial.report(val_accuracy, step=epoch)
                if trial.should_prune():
                    mlflow.set_tag("pruned", "true")
                    raise optuna.TrialPruned()

        if register:
            mlflow.pytorch.log_model(
                model,
                name="model",
                registered_model_name=REGISTERED_MODEL_NAME,
                serialization_format="pickle",
            )
    return val_accuracy


@click.command()
@click.option(
    "--model-name",
    default="mobilenet_v3_small",
    type=click.Choice(["mobilenet_v2", "mobilenet_v3_small"]),
    help="Pretrained model to use.",
)
@click.option("--batch-size", default=32, help="Number of images in each batch.")
@click.option("--learning-rate", default=0.001, help="Learning rate of Adam.")
@click.option("--epochs", default=1, help="Number of epochs.")
def main(model_name, batch_size, learning_rate, epochs):
    """Train one model and register it in MLflow"""
    mlflow.set_experiment(EXPERIMENT_NAME)
    val_accuracy = train_model(
        model_name, batch_size, learning_rate, epochs, register=True
    )
    print(f"Final validation accuracy: {val_accuracy:.3f}")


if __name__ == "__main__":
    # Click fills the arguments of main, pylint does not know it
    main()  # pylint: disable=no-value-for-parameter
