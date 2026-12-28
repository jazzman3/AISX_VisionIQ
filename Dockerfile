FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app
COPY requirements.txt .
RUN apt-get update && apt-get install -y --no-install-recommends tesseract-ocr ffmpeg && rm -rf /var/lib/apt/lists/* && pip install --no-cache-dir -r requirements.txt && groupadd -g 10001 vision && useradd -u 10001 -g vision vision && mkdir /data && chown vision:vision /data
COPY visioniq ./visioniq
COPY models/shape-v1.json ./models/shape-v1.json
USER 10001:10001
ENV VISION_DB=/data/visioniq.db
EXPOSE 8080
CMD ["uvicorn","visioniq.app:create_app","--factory","--host","0.0.0.0","--port","8080","--no-access-log"]
