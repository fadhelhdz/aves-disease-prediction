# Aves Disease Prediction

Binary image classifier that predicts whether a chicken fecal image shows coccidiosis or a healthy bird. It fine-tunes a VGG16 model in a DVC pipeline and serves predictions through a small Flask app.

## Architecture

- **Model:** VGG16 with ImageNet weights and the classifier head removed. All convolutional layers are frozen, and the output feeds a Flatten layer and a two-class softmax Dense layer. Inputs are 224×224 RGB images scaled to [0, 1].
- **Pipeline:** four DVC stages defined in `dvc.yaml`:
  1. `data_ingestion` downloads and extracts the image archive.
  2. `prepare_base_model` builds and compiles the VGG16 model.
  3. `training` trains with augmentation on an 80/20 split.
  4. `evaluation` scores the held-out 20% and writes `scores.json`.
- **Serving:** `app.py` serves an upload page (`templates/index.html`) and a JSON `/predict` endpoint. The endpoint takes a base64-encoded image and returns the predicted class and its confidence.
- **Deployment:** a Dockerfile and a manually triggered GitHub Actions workflow. The workflow fetches the trained model, builds an image, pushes it to Amazon ECR, and runs it on a self-hosted EC2 runner.

## Implementation

| Path | Purpose |
| --- | --- |
| `src/cnnClassifier/components/` | Data ingestion, base model preparation, callbacks, training and evaluation |
| `src/cnnClassifier/pipeline/stage_0*.py` | Entry points for the DVC stages |
| `src/cnnClassifier/pipeline/predict.py` | Inference: loads the model once and applies the training preprocessing |
| `src/cnnClassifier/config/configuration.py` | Builds typed stage configs from `config/config.yaml` and `params.yaml` |
| `research/` | Notebooks used to develop each stage |
| `app.py` | Flask app with `/`, `/predict` and an opt-in `/train` route |
| `.github/workflows/main.yaml` | Build, push to ECR and deploy (manual trigger only) |

Training parameters are in `params.yaml`:
- 10 epochs
- batch size 16
- SGD with learning rate 0.01
- augmentation: rotation, shifts, shear, zoom and horizontal flip

## Setup

Requires Python 3.8–3.11; Python 3.11 is recommended and matches the Docker image. The model was trained with TensorFlow 2.13, which the pins match.

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows; use source .venv/bin/activate elsewhere
pip install -r requirements.txt
```

The trained model `artifacts/training/model.h5` is a DVC output and is not stored in Git. No DVC remote is configured, so copy an existing checkpoint into place or rebuild it with the pipeline.

Predict a single image:

```bash
python src/cnnClassifier/pipeline/predict.py inputImage.jpg
```

Run the web app on http://localhost:8080:

```bash
python app.py
```

Run the pipeline. DVC needs a newer `typing-extensions` than TensorFlow 2.13 allows, so install it as a separate tool with pipx. Run it with the project environment active, because each stage uses that environment's `python`. A full run downloads about 12 MB of images and trains VGG16:

```bash
pipx install "dvc>=3,<4"
dvc repro                            # all stages
dvc repro --single-item evaluation   # re-score an existing model only
```

`requirements-dev.txt` adds the notebook and plotting packages used in `research/`. On Windows it needs Python 3.9 or newer.

The `/train` route runs `dvc repro` and is disabled unless the app is started with `ENABLE_TRAIN_ROUTE=1`. If the model file is missing, `/predict` returns HTTP 503.

### Docker

The image bundles the trained model. The build fails if `artifacts/training/model.h5` is not present, so copy the model into place first.

```bash
docker build -t aves-disease-prediction:local .
docker run --rm -p 8080:8080 aves-disease-prediction:local
```

### Deployment workflow

The workflow is started manually. It reads the model location from a `MODEL_URL` repository secret, which must be an HTTPS URL, and only downloads over HTTPS. Use a short-lived presigned URL and update the secret before each run, because anyone holding a presigned URL can download the file. The workflow stops if the model's MD5 does not match `dvc.lock`. It then builds the image, pushes it to Amazon ECR, and runs it on a self-hosted runner.

## Results

These results come from the held-out 20% split: 78 images, 39 per class. The images are the ones Keras holds out with `validation_split=0.2`. The model saw none of them during training.

| Metric | Value |
| --- | --- |
| Accuracy | 88.5% |
| Loss | 0.947 |

The training set is 312 images (156 per class).

## Limitations

- **Small dataset:** 390 images in total, and the validation set is the only held-out data. There is no separate test set, so the reported accuracy is a rough estimate.
- **Fixed split:** the split comes from file order within each class folder rather than a random seed. Results have not been averaged over repeated splits.
- **Two classes only:** the source dataset also covers Salmonella and Newcastle disease. This model has not been trained on those classes, so it will label any input as one of its two classes.
- **Not for diagnosis:** this is a learning project and not a veterinary diagnostic tool.
- **Model storage:** the model is not published. Without a DVC remote, reproducing it requires running the pipeline.
- **Deployment untested here:** the AWS workflow needs repository secrets (`AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, `AWS_REGION`, `AWS_ECR_LOGIN_URI`, `ECR_REPOSITORY_NAME`, `MODEL_URL`) and a self-hosted runner. It has never been run. The Docker image has been built and tested locally only.

## Credits and Licenses

- **Code:** based on the guided MLOps exercise [Chicken-Disease-Classification--Project](https://github.com/entbappy/Chicken-Disease-Classification--Project) by Bappy Ahmed. It provided the project template, pipeline components, Flask app, web page, Dockerfile and workflow. The code is used under the MIT License, kept in [LICENSE](LICENSE). My changes:
  - training for 10 epochs instead of 1
  - hosting the dataset archive in my own repository
  - scoring only the held-out split
  - fixing the inference preprocessing to match training
  - hardening the Flask endpoints
  - pinning dependencies
  - making deployment a manual step
- **Data:** the 390-image archive is a subset of the images distributed with the exercise. The file names (`cocci.N.jpg`, `healthy.N.jpg`) match the [Machine Learning Dataset for Poultry Diseases Diagnostics](https://doi.org/10.5281/zenodo.4628934) by Machuve et al. (2021), released under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- **Model weights:** VGG16 ImageNet weights come from Keras Applications.
