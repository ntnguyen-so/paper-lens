FROM ghcr.io/astral-sh/uv:0.11.3@sha256:90bbb3c16635e9627f49eec6539f956d70746c409209041800a0280b93152823 AS uv
FROM python:3.12.13-slim-bookworm@sha256:4766d8b510c428e595d74b9cc5bbb2fae8e26316fffb4adc89908d79aacd58a2

COPY --from=uv /uv /usr/local/bin/uv
ENV UV_PYTHON_DOWNLOADS=never UV_LINK_MODE=copy PYTHONUNBUFFERED=1
WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --no-install-project
COPY src ./src
RUN uv sync --locked --no-dev && \
    groupadd --gid 10001 paper-lens && \
    useradd --uid 10001 --gid 10001 --no-create-home paper-lens && \
    mkdir -p /app/runtime && chown 10001:10001 /app/runtime
USER 10001:10001
EXPOSE 8090
ENTRYPOINT ["/app/.venv/bin/paper-lens"]
CMD ["serve", "--host", "0.0.0.0", "--port", "8090"]
