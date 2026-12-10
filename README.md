# Diabetic Retinopathy Classification with Explainable AI

A deep learning application for five-class diabetic retinopathy (DR) classification using **ConvNeXt-Tiny**, with visual explanations generated through **Grad-CAM** and a REST API built using **FastAPI**.

The application accepts retinal fundus images, predicts the DR severity category, returns class probabilities, and generates visual heatmaps to help interpret model predictions.

## Features

- Five-class diabetic retinopathy classification.
- ConvNeXt-Tiny deep learning architecture.
- PyTorch-based inference.
- Apple Silicon MPS acceleration where available.
- Automatic device selection (CUDA, MPS, or CPU).
- Grad-CAM-based visual explanations.
- Retinal image preprocessing and normalization.
- REST API using FastAPI.
- Interactive API documentation through Swagger UI.
- Prediction records and visualization outputs.

## Classification Categories

| Class | Category      |
| ----- | ------------- |
| 0     | No DR         |
| 1     | Mild          |
| 2     | Moderate      |
| 3     | Severe        |
| 4     | Proliferative |

## System Architecture

```text
                 Retinal Fundus Image
                          |
                          v
                 Image Preprocessing
                          |
                          v
                  ConvNeXt-Tiny
                          |
                          v
                Classification Output
                          |
              +-----------+-----------+
              |                       |
              v                       v
        Class Probabilities       Grad-CAM
              |                       |
              +-----------+-----------+
                          |
                          v
                   FastAPI Response
                          |
                          v
              Prediction and Heatmap
```

## Technology Stack

- Python 3.11
- PyTorch
- Torchvision
- timm
- ConvNeXt-Tiny
- FastAPI
- Uvicorn
- OpenCV
- Albumentations
- Pillow
- NumPy
- scikit-learn
- pytorch-grad-cam

## Project Structure

```text
rag/
│
├── api_inference.py
├── train.py
├── test.py
├── requirements.txt
├── requirements-training.txt
├── README.md
├── STARTUP.md
├── .gitignore
│
├── configs/
│   └── config.yaml
│
├── pretrained/
│   └── READ_ME_MODEL.txt
│
├── src/
│   ├── model.py
│   ├── dataset.py
│   ├── transforms.py
│   ├── gradcam.py
│   ├── checkpoint.py
│   ├── loss.py
│   ├── training.py
│   └── output_writer.py
│
└── experiments/
    └── mul4_sampler/
        └── best_model.pth
```

Note: Model checkpoints, datasets, and generated predictions are excluded from Git. The trained model checkpoint must be supplied separately.

## Model Checkpoint

The inference application uses the trained DR classification checkpoint:

```text
experiments/mul4_sampler/best_model.pth
```

The checkpoint is a PyTorch state dictionary and is loaded strictly into the ConvNeXt-Tiny architecture.

The inference application constructs the architecture without downloading ImageNet weights because the trained DR checkpoint supplies the model parameters.

To use a checkpoint stored elsewhere, configure the `MODEL_WEIGHTS` environment variable.

## Installation

Create and activate a Python environment:

```bash
conda create -n retfound python=3.11 -y
conda activate retfound
```

Install PyTorch and Torchvision using the appropriate installation instructions for your hardware.

Install application dependencies:

```bash
pip install -r requirements.txt
```

For training and experimentation:

```bash
pip install -r requirements-training.txt
```

## Running the Application

Start the FastAPI server:

```bash
python api_inference.py \
  --mode server \
  --host 127.0.0.1 \
  --port 8000
```

Open the interactive API documentation:

[http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)

Use the `/infer` endpoint to upload a retinal fundus image and receive the model prediction and Grad-CAM explanation.

See [STARTUP.md](STARTUP.md) for detailed setup and execution instructions.

## API Capabilities

The inference API provides:

- Retinal image upload.
- Five-class DR prediction.
- Class probability output.
- Grad-CAM heatmap generation.
- Visualization output paths.
- Prediction metadata and explainability statistics.

## Output Artifacts

Inference outputs are stored under:

```text
experiments/Predictions/
```

Depending on the inference result and configured output options, the application generates:

- Grad-CAM heatmap images.
- Grad-CAM mask arrays.
- Prediction records.
- JSON/NDJSON output.
- Visualization metadata.

## Hardware Support

The application selects an available inference device:

- NVIDIA CUDA GPU
- Apple Silicon MPS
- CPU fallback

Grad-CAM currently uses CPU while classification can use MPS on Apple Silicon.

## Reproducibility

The project uses YAML-based configuration:

```text
configs/config.yaml
```

The configuration controls model architecture, preprocessing, classification settings, Grad-CAM parameters, and output locations.

## Important Notes

- This is a research and development application, not a clinically validated diagnostic system.
- Predictions should not replace professional ophthalmological evaluation.
- Training datasets and model checkpoints are not included in the public source repository.
- The trained checkpoint must be obtained separately before running inference.

## Future Scope

- Deployment to a cloud-hosted inference environment.
- Model performance monitoring.
- Further explainability evaluation.
- Integration with retrieval-augmented generation for contextual information.

## Author

Developed as an applied deep learning and computer vision project focused on explainable retinal image classification.
