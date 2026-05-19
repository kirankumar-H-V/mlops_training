FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

ARG PIP_INDEX_URL=https://pypi.org/simple
ARG PIP_EXTRA_INDEX_URL
ARG PIP_TRUSTED_HOST
ARG HTTP_PROXY
ARG HTTPS_PROXY
ARG NO_PROXY

ENV HTTP_PROXY=${HTTP_PROXY} \
    HTTPS_PROXY=${HTTPS_PROXY} \
    NO_PROXY=${NO_PROXY}

WORKDIR /app

COPY requirements-serving.txt ./
RUN python -m pip install --upgrade pip && \
    pip install --no-cache-dir \
    --index-url "${PIP_INDEX_URL}" \
    $( [ -n "${PIP_EXTRA_INDEX_URL}" ] && echo "--extra-index-url ${PIP_EXTRA_INDEX_URL}" ) \
    $( [ -n "${PIP_TRUSTED_HOST}" ] && echo "--trusted-host ${PIP_TRUSTED_HOST}" ) \
    -r requirements-serving.txt

COPY api.py ./
COPY ollama_eval.py ./
COPY web ./web
COPY ollama_finetune ./ollama_finetune
COPY *.pkl ./

EXPOSE 8000

CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000"]
