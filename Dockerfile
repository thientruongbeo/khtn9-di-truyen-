FROM python:3.11-slim-bookworm
# MediaPipe và OpenCV nạp libGL, libEGL, libGLESv2 và glib khi khởi động (kể cả khi chạy bằng CPU).
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgl1 libegl1 libgles2 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY . .
ENV PORT=8501
EXPOSE 8501
CMD streamlit run app.py --server.port=${PORT} --server.address=0.0.0.0
