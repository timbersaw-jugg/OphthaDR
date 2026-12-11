# Diabetic Retinopathy Classification with Explainable AI

A research prototype for five-class diabetic retinopathy (DR)
classification using **ConvNeXt-Tiny**, with **Grad-CAM** visual
explanations, a **FastAPI** inference backend, and a **React + Vite**
frontend.

The application accepts retinal fundus images, predicts a DR severity
category, returns class probabilities and generates a Grad-CAM heatmap
to help visualize image regions that influenced the model output.

> **Research-use notice:** This prototype is not a clinically validated
> diagnostic system. Its predictions must not replace assessment by a
> qualified eye-care professional.

## Features

-   Five-class diabetic retinopathy classification.
-   ConvNeXt-Tiny model implemented with PyTorch.
-   Automatic inference-device selection in the native Python workflow
    (CUDA, Apple MPS, or CPU, depending on availability).
-   Fundus image preprocessing.
-   Grad-CAM heatmap generation.
-   FastAPI REST API with interactive Swagger documentation.
-   React + Vite browser interface.
-   Dockerized backend for a reproducible CPU inference service.
-   Per-stage inference timing information in API responses.
-   Prediction and visualization output generation.

## Explainability example

The image below is an example of the application's Grad-CAM heatmap
overlay. It visualizes model activation over the fundus image; it is
**not** a ground-truth lesion segmentation mask.

![Example Grad-CAM visualization](docs/images/gradcam-example.png)

## DR classification categories

    Class Category
  ------- ------------------
        0 No DR
        1 Mild
        2 Moderate
        3 Severe
        4 Proliferative DR

## Architecture

``` text
                  Retinal fundus image
                           |
                           v
                  React web interface
                           |
                           v
                     FastAPI /infer
                           |
                           v
                  Image preprocessing
                           |
                           v
                    ConvNeXt-Tiny
                           |
                 +---------+---------+
                 |                   |
                 v                   v
          Class probabilities     Grad-CAM
                 |                   |
                 +---------+---------+
                           |
                           v
                 Prediction + explanation
```

## Technology stack

-   Python 3.11
-   PyTorch and Torchvision
-   timm / ConvNeXt-Tiny
-   FastAPI and Uvicorn
-   React 19 and Vite
-   OpenCV, Pillow, NumPy
-   Albumentations and scikit-learn
-   Docker

## Repository layout

``` text
rag/
├── api_inference.py
├── benchmark_mask.py
├── evaluate_kaggle_samples.py
├── requirements.txt
├── Dockerfile
├── .dockerignore
├── README.md
├── STARTUP.md
├── configs/
│   └── config.yaml
├── docs/
│   └── images/
│       └── gradcam-example.png
├── frontend/
│   ├── package.json
│   ├── package-lock.json
│   ├── vite.config.js
│   └── src/
├── src/
│   ├── model.py
│   ├── dataset.py
│   ├── transforms.py
│   ├── gradcam.py
│   ├── checkpoint.py
│   ├── loss.py
│   ├── training.py
│   └── output_writer.py
└── experiments/
    └── mul4_sampler/
        └── best_model.pth   # supplied separately; not committed
```

The exact set of training and utility files may evolve. Dataset files,
model checkpoints, local prediction records, and bulk generated Grad-CAM
outputs are intentionally excluded from Git.

## Model checkpoint

The inference service expects the trained checkpoint at:

``` text
experiments/mul4_sampler/best_model.pth
```

The checkpoint is not included in this repository. Obtain it separately
and place it at that path, or set `MODEL_WEIGHTS` to its absolute path.

The inference model is constructed without downloading ImageNet weights;
the trained DR checkpoint supplies the model parameters. Check
`configs/config.yaml` and the backend configuration for the expected
architecture and preprocessing settings.

## Quick start

The tested local arrangement uses:

-   **Frontend:** Vite on port `5173`.
-   **Backend:** FastAPI in Docker, exposed on port `8000`.
-   **Frontend API proxy:** `/api` is forwarded to
    `http://127.0.0.1:8000`.

1.  Make sure Docker is running and the trained checkpoint is available.

2.  Build the backend image:

    ``` bash
    docker build -t ophthadr-backend:dev .
    ```

3.  Start the backend:

    ``` bash
    docker run --rm -d \
      --name ophthadr-api \
      -p 8000:8000 \
      -v "$(pwd)/experiments/Predictions:/app/experiments/Predictions" \
      ophthadr-backend:dev
    ```

4.  In a second terminal, start the frontend:

    ``` bash
    cd frontend
    npm install
    npm run dev -- --host 0.0.0.0
    ```

5.  Open the application at <http://localhost:5173>.

6.  Open the backend API documentation at <http://localhost:8000/docs>.

For full setup, stop commands, native (non-Docker) startup, and
troubleshooting, see **[STARTUP.md](STARTUP.md)**.

## API

The main inference endpoint is:

``` text
POST /infer
```

It accepts an uploaded JPG or PNG image and returns the predicted class,
probabilities, Grad-CAM-related output information, QA flags, and timing
information. The backend validates the upload content and enforces a 3
MB upload limit.

Swagger UI:

``` text
http://localhost:8000/docs
```

## Performance observation

One recorded Docker CPU inference request (sample `48924.jpg`,
2026-12-11) reported the following timings:

  Stage                           Observed time
  --------------------------- -----------------
  Upload handling                      17.95 ms
  Image decoding                        7.32 ms
  CPU preprocessing                    27.81 ms
  Device transfer                       0.19 ms
  Classifier forward pass              97.08 ms
  Grad-CAM generation                 968.78 ms
  Output saving                        12.72 ms
  Thumbnail generation                  5.76 ms
  Prediction-record writing             2.11 ms
  **Total**                     **1,139.86 ms**

The separate Ben Graham preprocessing instrumentation for that request
reported approximately **9.34 ms** for its internal operations.

These figures are a single observed request, not an average, benchmark
distribution, or guaranteed latency. In this measurement, Grad-CAM was
the largest contributor to end-to-end latency. Classifier-only time and
full prediction-plus-explanation time should therefore be reported
separately.

## Outputs

Generated inference artifacts are written to:

``` text
experiments/Predictions/
```

Depending on the request and configuration, these can include Grad-CAM
images, raw Grad-CAM arrays, and prediction records. Treat prediction
outputs as potentially sensitive data; do not publish real patient
images or identifiable records in the repository.

## Hardware and deployment notes

-   The Docker image installs CPU PyTorch wheels and runs the backend on
    CPU.
-   The native Python workflow can select CUDA, Apple MPS, or CPU
    according to the installed PyTorch build and available hardware.
-   The tested frontend/backend arrangement is a local development
    setup, not a public cloud deployment.
-   The backend container exposes port `8000`; the Vite development
    server uses port `5173`. Port `8080` is not part of the recorded
    setup.
-   Public deployment requires deliberate authentication, authorization,
    secure storage, HTTPS, privacy controls, concurrency management, and
    production server configuration.

## Evaluation artifacts

Selected evaluation summaries and confusion-matrix artifacts are kept
under:

``` text
experiments/mul4_sampler/test_outputs/
```

Bulk generated visualizations and runtime prediction records are
excluded to keep the repository focused and avoid publishing potentially
sensitive inference data.

## Author

Developed as an applied deep-learning and computer-vision research
prototype focused on explainable retinal image classification.
