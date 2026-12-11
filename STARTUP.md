# Startup Guide --- Diabetic Retinopathy Classification

This guide describes how to launch the OphthaDR React frontend and
FastAPI inference backend locally. The primary workflow uses the
Dockerized backend and Vite development server.

## 1. Prerequisites

-   macOS, Linux, or Windows
-   Git
-   Docker Desktop or Docker Engine
-   Node.js and npm (for the React frontend)
-   Python 3.11 and Conda/Miniforge for native Python execution and
    development
-   Trained model checkpoint: `best_model.pth`

The checkpoint is not stored in Git. Obtain it separately.

## 2. Navigate to the project

``` bash
cd ~/Projects/rag
```

## 3. Check the trained checkpoint

The default expected path is:

``` text
experiments/mul4_sampler/best_model.pth
```

If the checkpoint is stored elsewhere, set the environment variable
before starting a native backend:

``` bash
export MODEL_WEIGHTS="/absolute/path/to/best_model.pth"
```

For the Docker workflow, the Dockerfile copies the checkpoint from the
default project path during image build. Place the checkpoint there
before building the image.

## 4. Primary workflow: Docker backend + React frontend

The tested local arrangement uses these ports:

  Component             Address                        Purpose
  --------------------- ------------------------------ -------------------------
  React/Vite frontend   `http://localhost:5173`        Browser application
  FastAPI backend       `http://localhost:8000`        Inference API
  Swagger UI            `http://localhost:8000/docs`   Interactive API testing

The Vite development proxy forwards frontend `/api` requests to
`http://127.0.0.1:8000`. The frontend should call the API through its
configured `/api` base path when using this local setup.

### 4.1 Build the backend image

Make sure Docker is running, then execute from the project root:

``` bash
docker build -t ophthadr-backend:dev .
```

The Dockerfile installs CPU-only PyTorch wheels and starts Uvicorn on
`0.0.0.0:8000` inside the container.

### 4.2 Start the backend container

``` bash
docker run --rm -d \
  --name ophthadr-api \
  -p 8000:8000 \
  -v "$(pwd)/experiments/Predictions:/app/experiments/Predictions" \
  ophthadr-backend:dev
```

What the command does:

-   `--rm`: removes the container after it is stopped.
-   `-d`: runs the container in the background.
-   `--name ophthadr-api`: assigns a convenient container name.
-   `-p 8000:8000`: maps host port 8000 to container port 8000.
-   `-v ...`: keeps generated prediction outputs in the project
    directory on the host.

Check that the container is running:

``` bash
docker ps
```

Inspect backend logs:

``` bash
docker logs -f ophthadr-api
```

The logs should show model loading and Uvicorn startup. The backend
should be reachable at:

``` text
http://localhost:8000
```

Check the API documentation:

``` text
http://localhost:8000/docs
```

### 4.3 Start the React frontend

Open a **second terminal** and run:

``` bash
cd ~/Projects/rag/frontend
npm install
npm run dev -- --host 0.0.0.0
```

Open the frontend:

``` text
http://localhost:5173
```

The `--host 0.0.0.0` option makes the Vite development server listen on
network interfaces, which allows another device on the same local
network to reach it. Use the Mac's current LAN IP in place of
`localhost` on another device, for example:

``` text
http://<MAC_LAN_IP>:5173
```

The frontend's API requests should use the configured Vite proxy path
(`/api`), which forwards them to the backend on port `8000`.

### 4.4 Test inference

1.  Open the React application at `http://localhost:5173`.
2.  Select a retinal fundus image in the supported JPG or PNG format.
3.  Submit the image.
4.  Inspect the predicted DR class and class probabilities.
5.  Inspect the Grad-CAM visualization and returned explanation
    metadata.

The API accepts JPG and PNG uploads and enforces a maximum upload size
of 3 MB.

You can also test the backend independently through Swagger:

1.  Open `http://localhost:8000/docs`.
2.  Expand `POST /infer`.
3.  Select **Try it out**.
4.  Upload a JPG or PNG image.
5.  Select **Execute** and inspect the response.

## 5. Stop the application

Stop the Vite frontend with:

``` text
Ctrl + C
```

Stop the Docker backend:

``` bash
docker stop ophthadr-api
```

Because the container was started with `--rm`, Docker removes it after
it stops. The prediction directory remains on the host because it is
volume-mounted.

## 6. Native Python backend workflow (without Docker)

Use this workflow when you want to run the FastAPI backend directly in
the Conda environment rather than in Docker.

### 6.1 Activate the environment

If the environment already exists:

``` bash
conda activate retfound
```

For a new environment:

``` bash
conda create -n retfound python=3.11 -y
conda activate retfound
```

### 6.2 Install PyTorch and dependencies

Install a PyTorch/Torchvision build appropriate for the target hardware.
The previously tested Apple Silicon environment used:

``` text
torch==2.9.0
torchvision==0.24.0
```

Check the installed PyTorch version and MPS availability:

``` bash
python -c "import torch; print('PyTorch:', torch.__version__); print('MPS available:', torch.backends.mps.is_available())"
```

Install the project dependencies:

``` bash
pip install -r requirements.txt
```

### 6.3 Start FastAPI

From the project root:

``` bash
python api_inference.py --mode server --host 127.0.0.1 --port 8000
```

Open:

``` text
http://127.0.0.1:8000/docs
```

For the React frontend, keep the Vite proxy target aligned with the
backend address and port. The documented default is
`http://127.0.0.1:8000`.

## 7. Configuration

Review:

``` text
configs/config.yaml
```

The application configuration includes model, preprocessing, Grad-CAM,
and output settings. The model used by this project is ConvNeXt-Tiny
with five output classes. Confirm the checkpoint path and configuration
are correct for the machine on which the backend is running.

## 8. Inference timing and performance

The API response includes a `timings_ms` breakdown. One recorded Docker
CPU request (`48924.jpg`, 2026-12-11) produced:

  Stage                      Observed time
  ---------------------- -----------------
  Upload handling                 17.95 ms
  Image decoding                   7.32 ms
  CPU preprocessing               27.81 ms
  Device transfer                  0.19 ms
  Classifier inference            97.08 ms
  Grad-CAM generation            968.78 ms
  Output saving                   12.72 ms
  Thumbnail generation             5.76 ms
  Record writing                   2.11 ms
  **Total**                **1,139.86 ms**

The Ben Graham preprocessing sub-step instrumentation reported
approximately 9.34 ms for that request.

These values describe one observed request, not a representative average
or a guaranteed performance result. In this sample, Grad-CAM generation
dominated end-to-end latency. When reporting performance, distinguish
classifier-only latency from the full inference-plus-explanation
request.

## 9. Output directory

Generated inference outputs are stored in:

``` text
experiments/Predictions/
```

Depending on the configured output path and request, files may include
Grad-CAM heatmaps, raw Grad-CAM arrays, and prediction records. These
are runtime artifacts and should not be committed to the public
repository. Treat them as potentially sensitive.

## 10. Troubleshooting

### Checkpoint not found

Confirm that `experiments/mul4_sampler/best_model.pth` exists before
building the Docker image. For native execution, confirm the
`MODEL_WEIGHTS` variable or configured path points to a valid
checkpoint.

### Frontend cannot reach the backend

-   Confirm the backend container is running with `docker ps`.
-   Check backend logs with `docker logs ophthadr-api`.
-   Confirm the backend is reachable at `http://localhost:8000/docs`.
-   Confirm the Vite proxy target is `http://127.0.0.1:8000`.
-   Confirm the frontend uses the configured `/api` base path rather
    than calling an unrelated port.

### Port already in use

Stop the process using the port or deliberately update the Docker port
mapping and the Vite proxy target together. The documented default ports
are frontend `5173` and backend `8000`.

### MPS unavailable in native execution

Confirm that the installed PyTorch build supports MPS and that the
machine has Apple Silicon. The application can use CPU when an
accelerator is unavailable.

### Invalid image upload

The API accepts JPG and PNG image content and enforces a 3 MB maximum
upload size. Check both the actual image format and file size.

### Grad-CAM errors

Check that the model and Grad-CAM inputs are placed on compatible
devices. The Docker workflow uses CPU inference. The native workflow may
select an available device according to its PyTorch installation.

## 11. Deployment and safety note

This guide describes a local development prototype. It is not a
production deployment recipe. Before exposing the service publicly, add
appropriate authentication and authorization, HTTPS, privacy-preserving
storage and retention policies, request/concurrency limits, operational
monitoring, and deployment-specific security controls.

The application is a research prototype and is not intended to provide a
medical diagnosis.
