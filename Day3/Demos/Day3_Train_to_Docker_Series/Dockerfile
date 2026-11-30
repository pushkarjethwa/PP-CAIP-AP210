# One recipe for every demo: Python + the API code + ONE saved model.
#   docker build -t day3-d01 --build-arg MODEL_FILE=models/d01_apartment_price.joblib .
FROM python:3.13-slim

WORKDIR /app
COPY serving/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY serving/app.py .
ARG MODEL_FILE
COPY ${MODEL_FILE} /model/model.joblib

USER 10001
EXPOSE 8000
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
