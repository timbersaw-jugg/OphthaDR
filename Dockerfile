FROM python:3.11-slim

WORKDIR /app

# Runtime libraries
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    libxcb1 \
    libgl1 \
    libglib2.0-0 \
    libsm6 \
    libice6 \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies.
# Use headless OpenCV in the container.
# Install CPU-only PyTorch for Linux ARM64
RUN pip install --no-cache-dir \
    --index-url https://download.pytorch.org/whl/cpu \
    torch torchvision

# Install remaining Python dependencies
COPY requirements.txt .
RUN sed -e '/^torch>=/d' \
    -e '/^torchvision>=/d' \
    -e 's/opencv-python>=4.6/opencv-python-headless>=4.6/' \
    requirements.txt > requirements-docker.txt \
    && pip install --no-cache-dir -r requirements-docker.txt

# Copy inference application and required assets
COPY api_inference.py .
COPY src/ ./src/
COPY configs/ ./configs/
COPY experiments/mul4_sampler/best_model.pth ./experiments/mul4_sampler/best_model.pth

# Persistent prediction output directory
RUN mkdir -p /app/experiments/Predictions

ENV PYTHONUNBUFFERED=1
ENV OMP_NUM_THREADS=4
ENV MODEL_WEIGHTS=/app/experiments/mul4_sampler/best_model.pth

EXPOSE 8000

CMD ["uvicorn", "api_inference:app", "--host", "0.0.0.0", "--port", "8000"]
