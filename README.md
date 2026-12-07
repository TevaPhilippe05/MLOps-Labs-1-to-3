# Pet breed classifier – MLOps Labs 1 to 3

![CI](https://github.com/TevaPhilippe05/MLOps-Labs-1-to-3/actions/workflows/CI.yml/badge.svg)

Project of the MLOps course. The goal is to build, step by step, a tool that predicts the breed of a cat or a dog from a picture (37 breeds of the Oxford-IIIT Pet dataset).

- **Lab 1**: the prediction is random. The project has a logic, a CLI and an API, with tests and a CI pipeline.
- **Lab 2**: the API and a GUI are deployed with Docker and Render (CI/CD).
- **Lab 3**: the random prediction is replaced by a deep learning model, tracked with MLflow.

## Project structure

- `mylib/`: logic of the project (prediction and resizing)
- `cli/`: command line interface with Click
- `api/`: API with FastAPI
- `templates/`: home page of the API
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

## Format, lint and tests

```
make format
make lint
make test
```

`make all` runs the same steps as the CI pipeline: install, format check, lint and tests.
