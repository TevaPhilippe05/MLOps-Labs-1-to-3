"""MLflow tracking server hosted on Modal"""

import subprocess

import modal

app = modal.App("mlflow-server")

image = modal.Image.debian_slim(python_version="3.13").pip_install("mlflow==3.18.0")

# Disk that is kept when the server stops: it stores the runs, the models and the registry
volume = modal.Volume.from_name("mlflow-data", create_if_missing=True, version=2)


# Only one container, because SQLite does not accept several servers writing at the same time
@app.function(
    image=image, volumes={"/data": volume}, max_containers=1, scaledown_window=600
)
@modal.concurrent(max_inputs=100)
@modal.web_server(port=5000, startup_timeout=180)
def serve():
    """Start the MLflow server"""
    command = (
        "mlflow server --host 0.0.0.0 --port 5000 --workers 1 "
        "--backend-store-uri sqlite:////data/mlflow.db "
        "--artifacts-destination /data/artifacts "
        "--allowed-hosts '*.modal.run,localhost:*' "
        # The browser of the MLflow UI sends requests from this address
        "--cors-allowed-origins "
        "'https://tevaphilippe05--mlflow-server-serve.us-east.modal.run'"
    )
    subprocess.Popen(command, shell=True)
