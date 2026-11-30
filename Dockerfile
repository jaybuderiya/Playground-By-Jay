FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    OPENCV_OPENCL_RUNTIME=disabled \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    FFMPEG_PRESET=veryfast \
    PORT=10000 \
    NO_BROWSER=1

RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .

EXPOSE 10000
CMD ["sh", "-c", "exec gunicorn app:app --bind 0.0.0.0:${PORT:-10000} --workers 1 --threads 4 --timeout 1800 --access-logfile - --error-logfile -"]
