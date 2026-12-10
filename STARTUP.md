# Startup Guide – Diabetic Retinopathy Classification API

This guide explains how to configure and launch the FastAPI inference application locally.

## 1. Prerequisites

- macOS, Linux, or Windows
- Python 3.11 recommended
- Conda or Miniforge
- Git
- Trained DR checkpoint: `best_model.pth`

## 2. Navigate to the Project

```bash
cd ~/Projects/rag
```

## 3. Activate the Python Environment

If the environment already exists:

```bash
conda activate retfound
```

For a fresh installation:

```bash
conda create -n retfound python=3.11 -y
conda activate retfound
```

## 4. Install PyTorch

Install the appropriate PyTorch and Torchvision versions for the target hardware.

For the tested Apple Silicon environment, the reference versions are:

```text
torch==2.9.0
torchvision==0.24.0
```

Verify MPS availability:

```bash
python -c "import torch; print('PyTorch:', torch.__version__); print('MPS available:', torch.backends.mps.is_available())"
```

## 5. Install Dependencies

```bash
pip install -r requirements.txt
```

## 6. Configure the Trained Model Checkpoint

The application expects a trained checkpoint at:

```text
experiments/mul4_sampler/best_model.pth
```

Obtain the checkpoint separately and place it in the expected location.

Alternatively, specify a custom checkpoint path:

```bash
export MODEL_WEIGHTS="/absolute/path/to/best_model.pth"
```

The application validates that the checkpoint exists before loading it.

## 7. Configure the Application

Review:

```text
configs/config.yaml
```

Important settings include:

- Model architecture: `convnext_tiny`
- Number of classes: `5`
- Inference device: `auto`
- Grad-CAM target layer: `stages[-1]`
- Grad-CAM threshold: `0.30`
- Output directory: `experiments/Predictions`

Ensure configuration paths are valid for the deployment machine.

## 8. Start the FastAPI Server

Run:

```bash
python api_inference.py \
  --mode server \
  --host 127.0.0.1 \
  --port 8000
```

Expected startup messages include:

```text
Using inference device: mps
[model] Building convnext_tiny without pretrained weights...
[model] Loaded trained checkpoint: ...
INFO: Application startup complete.
INFO: Uvicorn running on http://127.0.0.1:8000
```

The selected device may differ depending on hardware availability.

## 9. Access Swagger UI

Open:

[http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)

Use the interactive Swagger interface to test the inference endpoint.

## 10. Run Inference

1. Open `/docs`.
2. Locate the `/infer` endpoint.
3. Select `Try it out`.
4. Upload a retinal fundus image.
5. Select `Execute`.
6. Inspect the prediction and confidence output.
7. Check the Grad-CAM visualization and associated statistics.

## 11. Output Directory

Generated inference outputs are stored in:

```text
experiments/Predictions/
```

These may include:

- Grad-CAM heatmaps.
- Grad-CAM masks.
- Prediction records.
- JSON/NDJSON output.

## 12. Stop the Server

Press:

```text
Ctrl + C
```

## 13. Troubleshooting

### Checkpoint not found

Verify that `best_model.pth` exists at the configured path or that `MODEL_WEIGHTS` points to a valid file.

### Module not found

Activate the correct Conda environment and reinstall dependencies.

### Port already in use

Use another port:

```bash
python api_inference.py \
  --mode server \
  --host 127.0.0.1 \
  --port 8001
```

### MPS unavailable

The application can fall back to CPU when MPS is unavailable.

### Grad-CAM errors

Check that the model and Grad-CAM input are moved to the same execution device. The current implementation uses CPU for Grad-CAM while classification can use MPS.

---

**Note:** This guide describes local startup. Public hosting requires additional server configuration, network access controls, checkpoint distribution, and deployment-specific hardware configuration.
