FROM python:3.11-slim

WORKDIR /app

COPY requirements-server.txt .
RUN pip install --no-cache-dir -r requirements-server.txt

COPY app_rooms.py model.onnx classes.json ./
COPY templates ./templates

EXPOSE 8000

CMD ["sh", "-c", "uvicorn app_rooms:app --host 0.0.0.0 --port ${PORT:-8000}"]
