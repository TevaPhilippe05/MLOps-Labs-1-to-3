# Pet breed classifier – MLOps Labs 1 to 3

![CI](https://github.com/TevaPhilippe05/MLOps-Labs-1-to-3/actions/workflows/CI.yml/badge.svg)

Project of the MLOps course. The goal is to build, step by step, a tool that predicts the breed of a cat or a dog from a picture (37 breeds of the Oxford-IIIT Pet dataset).

- **Lab 1**: the prediction is random. The project has a logic, a CLI and an API, with tests and a CI pipeline.
- **Lab 2**: the API and a GUI are deployed with Docker and Render (CI/CD).
- **Lab 3**: the random prediction is replaced by a deep learning model (MobileNet_v3_small with transfer learning), tracked with MLflow, tuned with Optuna and served with ONNX Runtime.

## Deployed application

- API: https://pet-classifier-api-latest.onrender.com (endpoints in `/docs`)
- GUI: https://pet-classifier-gui.onrender.com
- MLflow server (experiments and model registry): https://tevaphilippe05--mlflow-server-serve.modal.run

The services are on the free plan of Render: they sleep after 15 minutes without visits, so the first request can take up to a minute.

## Project structure

- `mylib/`: logic of the project (prediction and resizing)
- `cli/`: command line interface with Click
- `api/`: API with FastAPI
- `templates/`: home page of the API
- `gui/`: Gradio interface that calls the API (deployed as a separate service)
- `training/`: training, hyperparameter search and selection of the model (not used in production)
- `model/`: exported model in production (`model.onnx`, class names and metadata)
- `mlflow_server.py`: MLflow tracking server hosted on Modal
- `Dockerfile`: image of the API, published on Docker Hub and deployed on Render
- `tests/`: unit tests of the logic and integration tests of the CLI and the API
- `images/`: image used in the tests

## Installation

```
make install
```

## Usage

CLI:

```
uv run python -m cli.cli predict images/dog.png
uv run python -m cli.cli resize images/dog.png --width 100 --height 100
```

API:

```
make run-api
```

Then open http://localhost:8000 (home page) and http://localhost:8000/docs (endpoints).

GUI (with the API running in another terminal):

```
make run-gui
```

Then open http://localhost:7860.

Docker:

```
docker build -t pet-classifier-api .
docker run --rm -p 8000:8000 pet-classifier-api
```

## Training

The training libraries are in a separate group, so they are not installed in the CI nor in the Docker image:

```
uv sync --group train
cp .env.example .env
```

Then write the URL of the MLflow server in `.env` and run:

```
uv run --env-file .env python -m training.train
uv run --env-file .env python -m training.search
uv run --env-file .env python -m training.select_model
```

`train` trains one model, `search` searches the hyperparameters with Optuna and registers the best configuration, and `select_model` selects the best registered version, evaluates it on the test set, exports it to ONNX in `model/` and gives it the alias `champion`.

## CI/CD pipeline

On every push to `main`, the pipeline checks the format, lints and tests the code, builds the Docker image, checks that `/health` answers, pushes the image to Docker Hub and deploys the API and the GUI on Render. Pull requests are only checked, never deployed.

## Format, lint and tests

```
make format
make lint
make test
```

`make all` runs the same steps as the CI pipeline: install, format check, lint and tests.
