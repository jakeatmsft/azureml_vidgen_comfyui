FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates \
    && rm -rf /var/lib/apt/lists/*

COPY deploy/requirements-web-submit.txt /tmp/requirements-web-submit.txt
RUN python -m pip install --no-cache-dir --upgrade pip \
    && python -m pip install --no-cache-dir -r /tmp/requirements-web-submit.txt

COPY azureml /app/azureml
COPY deploy/entrypoint-web-submit.sh /app/deploy/entrypoint-web-submit.sh

RUN chmod +x /app/deploy/entrypoint-web-submit.sh

EXPOSE 8080

ENTRYPOINT ["/app/deploy/entrypoint-web-submit.sh"]
