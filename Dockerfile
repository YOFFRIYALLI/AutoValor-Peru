FROM python:3.12-slim AS trainer
WORKDIR /app
ENV PIP_NO_CACHE_DIR=1 PYTHONUNBUFFERED=1
COPY backend/requirements.txt ./requirements.txt
RUN pip install -r requirements.txt
COPY backend/ ./backend/
RUN python backend/generate_data.py && python backend/train.py
FROM python:3.12-slim
WORKDIR /app
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
COPY backend/requirements.txt ./requirements.txt
RUN pip install -r requirements.txt
COPY backend/ ./backend/
COPY --from=trainer /app/backend/models/ ./backend/models/
COPY --from=trainer /app/backend/data/ ./backend/data/
COPY frontend/ ./frontend/
EXPOSE 8000
CMD ["sh","-c","uvicorn backend.app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
