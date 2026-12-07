#set page(margin: 2cm)
#set text(size: 11pt)
#set heading(numbering: "1.")
#set par(justify: true)

#align(center)[
  #text(size: 16pt, weight: "bold")[MLOps Labs 1 to 3 – Pet breed classifier]

  Teva Philippe
]

= Links

- GitHub repository: #link("https://github.com/TevaPhilippe05/MLOps-Labs-1-to-3") (tags `lab1`, `lab2` and `lab3`)
- API (Labs 2 and 3): #link("https://pet-classifier-api-latest.onrender.com")
- GUI (Labs 2 and 3): #link("https://pet-classifier-gui.onrender.com")
- MLflow server (Lab 3): #link("https://tevaphilippe05--mlflow-server-serve.us-east.modal.run")

The API and the GUI have the same links in Lab 2 and Lab 3. Each new version is deployed on the same services. They use the free plan of Render, so the first request can take up to one minute.

I could not create a DagsHub account, so the MLflow server runs on Modal. It keeps the runs, the files and the model registry on a Modal Volume.

= Project

The goal of the project is to predict the breed of a cat or a dog from a picture. There are 37 breeds (Oxford-IIIT Pet dataset).

- *Lab 1.* I made the logic (`mylib`), a CLI with Click and an API with FastAPI. The API has 4 endpoints: `/`, `/health`, `/predict` and `/resize`. The prediction is random. A Makefile gives short commands to install, format, lint and test. A GitHub Actions pipeline runs them after each push.
- *Lab 2.* I put the API in a Docker image and published it on Docker Hub. Render runs the API from this image. The GUI is made with Gradio. It is a separate service on Render that only calls `/predict`. The pipeline has 4 jobs: `build` (format, lint, tests), `docker` (build the image, check `/health`, push it), `deploy-backend` and `deploy-gui`. The deployment only happens on pushes to `main`.
- *Lab 3.* I replaced the random prediction with a real model. It is trained with transfer learning, tracked with MLflow and exported to ONNX.

#figure(image("images/pipeline.png", width: 90%), caption: [The 4 jobs of the CI/CD pipeline])

= Testing logic

I have one test file for each part. For each function I test a case that works and a case with an error.

- *Logic* (`test_logic.py`, unit tests). I check that the model files exist. I check that the image prepared for the model has the right shape (1, 3, 224, 224) and values between 0 and 1. I check that the prediction is one of the 37 breeds and that a wrong input is refused. For `resize` I check the new size. I use `parametrize` to test two wrong sizes. The fixtures `image` and `model` open the test picture and load the model.
- *CLI* (`test_cli.py`, integration tests). A `CliRunner` fixture runs the commands. I test `predict` and `resize`, a file that is not an image and a width of 0.
- *API* (`test_api.py`, integration tests). A `TestClient` fixture calls the endpoints. I use it with `with` so the model is loaded when the API starts. I check the status codes (200 and 400) and the answers.

I do not check the exact breed because it depends on the model. I only check that it is a real breed. The 17 tests pass and they cover 95% of the code. The CI fails if the coverage is under 90%.

= Experiments

*The model.* I use a MobileNet already trained on ImageNet. I freeze it and I only replace its last layer with a new layer of 37 outputs. The first layer of our model normalizes the images. This way the normalization is inside the ONNX file and the API only has to resize the image and put its values between 0 and 1. The API and the training prepare the images in exactly the same way (I checked it).

*The data.* I split the official `trainval` part into 80% for training and 20% for validation, with a fixed seed (42). The official `test` part is only used once, at the end.

*The training.* I use the cross entropy loss and the Adam optimizer on the last layer only. I train on a CPU, so I kept the training short. The first run used MobileNet_v2 on all the images (2944 for training and 736 for validation) for 1 epoch. Then, to make the search faster, I used MobileNet_v3_small (about 5 times lighter) with 1000 training images and 300 validation images.

*What we log in MLflow.*
- The parameters: the hyperparameters and everything needed to repeat the run (model, dataset, number of images, seed, optimizer, loss).
- The metrics: the loss and the accuracy on training and validation at each epoch. MLflow draws the curves for us.
- `class_names.json`: the ONNX model only gives a number, so I need the names of the breeds.
- The model, in the registry `pet-breed-classifier`. I only register the single runs and the best configuration of the search, not every trial.
- For the search: the search space, the best parameters, the table of all the trials and the number of pruned trials.
- For the selected model: the test accuracy, the size of the ONNX file and the time of one prediction.

#figure(
  table(
    columns: 6,
    align: center,
    [*Run*], [*Model*], [*Batch*], [*Learning rate*], [*Epochs*], [*Val. accuracy*],
    [Single run (version 1)], [v2], [32], [0.00100], [1], [0.837],
    [Single run (version 2)], [v3_small], [32], [0.00100], [1], [0.563],
    [Trial 0], [v3_small], [64], [0.00291], [2], [0.727],
    [Trial 1], [v3_small], [32], [0.00021], [2], [0.337],
    [Trial 2], [v3_small], [64], [0.00159], [2], [0.670],
    [Trial 3], [v3_small], [32], [0.00871], [2], [0.737],
    [Best configuration (version 3)], [v3_small], [32], [0.00871], [3], [0.743],
  ),
  caption: [All the runs of the experiment],
)

#figure(image("images/mlflow_runs.png", width: 95%), caption: [Runs in the MLflow UI, with the trials of the search inside])

#figure(image("images/mlflow_compare.png", width: 95%), caption: [Comparison of the trials in the MLflow UI])

*Analysis.* The comparison shows that the learning rate matters more than the batch size. With a very small learning rate (0.0002) the model learns too slowly and stays at 0.337 after 2 epochs. With a learning rate between 0.0016 and 0.0087 it reaches 0.67 to 0.74. The curves of the final run show overfitting: the training accuracy goes up to 0.976 but the validation accuracy stays at 0.743. This is normal because I only use 1000 training images for 37 breeds. MobileNet_v2 with all the images reaches 0.837 after only one epoch: it is a bigger model and it sees almost 3 times more images.

#figure(image("images/mlflow_curves.png", width: 85%), caption: [Loss curves of the final run of the search])

= Hyperparameter search

- *Search space:* the batch size (32 or 64) and the learning rate (between 0.0001 and 0.01, on a log scale). I kept MobileNet_v3_small for all the trials so the search is short.
- *Sampler:* TPE with a fixed seed (42), so I can repeat the search.
- *Pruner:* `MedianPruner`. After each epoch, a trial is stopped if its validation accuracy is lower than the median of the trials before it. It starts after 2 complete trials.
- *Trials:* 4 trials of 2 epochs. No trial was pruned: after the first epoch, trials 2 and 3 were better than the median (0.560 against 0.397 and 0.720 against 0.560).
- *Best configuration:* batch size 32 and learning rate 0.0087 (validation accuracy 0.737). I trained it again for 3 epochs and registered it as version 3 (0.743).
- *In MLflow:* one parent run for the whole search and one child run for each trial.

= Selected version

The script `select_model.py` compares the 3 registered versions on their validation accuracy. It chooses version 1 (MobileNet_v2, 0.837). One limit: version 1 was checked on 736 validation images and the others on 300 of them.

I tested this model once on the test part (3669 images). The test accuracy is *0.832*. It is very close to the validation accuracy, so the validation result was not too optimistic. The version got the alias `champion` in the registry. I exported it to ONNX (one file of 9.3 MB) and checked that the ONNX model gives the same output as the PyTorch model. One prediction takes 12.9 ms on a CPU.

#figure(image("images/mlflow_registry.png", width: 90%), caption: [Model registry with the alias `champion`])

= Deployment

The folder `model/` (ONNX file, breed names and information about the version) is in the repository. The tests check it and Docker copies it into the image. PyTorch, MLflow and Optuna are only installed for the training, so the image only needs ONNX Runtime. The API loads the model once, when it starts, and `/health` shows the version in production. The pipeline of Lab 2 did not change. The model runs on a CPU.

#figure(image("images/gui.png", width: 85%), caption: [Prediction in the GUI on Render])
