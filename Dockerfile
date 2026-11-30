# Rented-GPU deploy image. Base provides torch 2.2.2 + CUDA (matches local 2.2.2).
FROM pytorch/pytorch:2.2.2-cuda12.1-cudnn8-runtime

WORKDIR /app

# system deps for pillow/transformers image IO
RUN apt-get update && apt-get install -y --no-install-recommends \
        git libgl1 libglib2.0-0 && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .
ENV PYTHONPATH=/app
# OPENROUTER_API_KEY must be passed at runtime: docker run -e OPENROUTER_API_KEY=...
# HF models (GDINO, B-Free) download on first use; mount a cache to persist:
#   docker run --gpus all -e OPENROUTER_API_KEY=$KEY -v hf_cache:/root/.cache/huggingface img

# Default: run the test suite (replay spine; GDINO test pulls the model on GPU).
CMD ["pytest", "-q", "core", "critic", "detector", "grounding", "perception", "explainer", "eval"]
