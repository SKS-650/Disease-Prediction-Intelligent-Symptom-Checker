FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    TF_CPP_MIN_LOG_LEVEL=2 \
    DISEASE_MODEL_DIR=/models

WORKDIR /app

COPY requirements.txt ./requirements.txt
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir -r requirements.txt

COPY app.py ./app.py
COPY .streamlit/ ./.streamlit/
COPY src ./src
COPY dataset ./dataset
COPY assets ./assets
# Ship the small, existing MLP and evaluation artifacts with the app. The 2.5 GB
# Random Forest stays outside the image and can be mounted on a suitable host.
COPY deployment_artifacts/ /models/

RUN mkdir -p /models /app/reports

# Vercel's Container runtime routes to port 80 unless PORT is configured.
EXPOSE 80

CMD ["sh", "-c", "streamlit run app.py --server.address=0.0.0.0 --server.port=${PORT:-80} --server.headless=true"]
