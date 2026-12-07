"""Selection of the best registered model, evaluation on the test set and export to ONNX"""

import json
import os
import time

import mlflow
import numpy as np
import onnxruntime as ort
import torch
from mlflow import MlflowClient
from torch import nn
from torch.utils.data import DataLoader

from training.train import REGISTERED_MODEL_NAME, evaluate, get_datasets

OUTPUT_DIR = "model"


def main():
    """Select the best version, evaluate it, export it to ONNX and save its class names"""
    client = MlflowClient()

    versions = client.search_model_versions(f"name='{REGISTERED_MODEL_NAME}'")
    best_version = None
    best_val_accuracy = -1
    for version in versions:
        run = client.get_run(version.run_id)
        val_accuracy = run.data.metrics.get("val_accuracy")
        print(f"Version {version.version}: validation accuracy {val_accuracy}")
        if val_accuracy is not None and val_accuracy > best_val_accuracy:
            best_val_accuracy = val_accuracy
            best_version = version
    print(f"Best version: {best_version.version}")

    model_uri = f"models:/{REGISTERED_MODEL_NAME}/{best_version.version}"
    model = mlflow.pytorch.load_model(model_uri)
    model.to("cpu")
    model.eval()

    _, _, test_set, _ = get_datasets()
    test_loader = DataLoader(test_set, batch_size=64, num_workers=2)
    _, test_accuracy = evaluate(model, test_loader, nn.CrossEntropyLoss())
    client.log_metric(best_version.run_id, "test_accuracy", test_accuracy)
    print(f"Test accuracy: {test_accuracy:.3f}")

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    onnx_path = os.path.join(OUTPUT_DIR, "model.onnx")
    example_image = torch.rand(1, 3, 224, 224)
    torch.onnx.export(
        model,
        (example_image,),
        onnx_path,
        input_names=["image"],
        output_names=["logits"],
        opset_version=18,
        external_data=False,
    )

    # Check that the ONNX model gives the same output as the PyTorch model
    session = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    onnx_output = session.run(None, {"image": example_image.numpy()})[0]
    with torch.no_grad():
        torch_output = model(example_image).numpy()
    np.testing.assert_allclose(torch_output, onnx_output, rtol=1e-3, atol=1e-4)
    print("The ONNX model gives the same output as the PyTorch model")

    size_mb = os.path.getsize(onnx_path) / 1_000_000
    start = time.time()
    for _ in range(20):
        session.run(None, {"image": example_image.numpy()})
    latency_ms = (time.time() - start) / 20 * 1000
    client.log_metric(best_version.run_id, "onnx_size_mb", size_mb)
    client.log_metric(best_version.run_id, "onnx_latency_ms", latency_ms)

    labels_path = mlflow.artifacts.download_artifacts(
        run_id=best_version.run_id, artifact_path="class_names.json"
    )
    with open(labels_path, encoding="utf-8") as file:
        class_names = json.load(file)["class_names"]
    with open(
        os.path.join(OUTPUT_DIR, "class_names.json"), "w", encoding="utf-8"
    ) as file:
        json.dump(class_names, file, indent=2)

    client.set_registered_model_alias(
        REGISTERED_MODEL_NAME, "champion", best_version.version
    )

    metadata = {
        "registered_model": REGISTERED_MODEL_NAME,
        "version": best_version.version,
        "run_id": best_version.run_id,
        "val_accuracy": best_val_accuracy,
        "test_accuracy": test_accuracy,
        "onnx_size_mb": size_mb,
        "onnx_latency_ms": latency_ms,
    }
    with open(os.path.join(OUTPUT_DIR, "metadata.json"), "w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=2)
    print(f"Version {best_version.version} exported in the folder {OUTPUT_DIR}/")


if __name__ == "__main__":
    main()
