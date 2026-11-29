# Minimal image that bundles Tesseract OCR and all Python dependencies, so
# the CLI runs out of the box without the manual OCR install described in
# CONTRIBUTING.md step 3.
FROM python:3.11-slim

# - tesseract-ocr: the OCR engine `pytesseract` wraps (see CONTRIBUTING.md,
#   "Install Tesseract OCR"); without it calibration silently falls back to
#   pixel units, which defeats the point of this image.
# - libgl1 / libglib2.0-0: `opencv-python` (cv2) dynamically links against
#   libGL/libgobject at import time even for headless use, and a plain
#   `python:3.11-slim` base doesn't ship either.
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        tesseract-ocr \
        libgl1 \
        libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python dependencies first so they're cached unless requirements
# change, independent of application code edits.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Default to the bundled demo, which synthesizes a micrograph and analyses
# it end-to-end -- a quick way to confirm the image works with no mounted
# data. Override with any cli.py arguments, e.g.:
#   docker run --rm -v "$PWD/samples:/data" nanometrix /data/sem_au_40nm.png
ENTRYPOINT ["python", "cli.py"]
CMD ["--demo"]
