FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    BOOKS_DATA=/tmp/books-data \
    BOOKS_REQUIRE_AUTH=1 \
    BOOKS_OAUTH_STORE=firestore \
    PORT=8080

WORKDIR /app

COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

COPY pyproject.toml uv.lock README.md ./
COPY src ./src

# Install lean core dependencies only (no PyTorch / sentence-transformers / dev extras)
RUN uv sync --frozen --no-dev --no-editable --extra cloud

EXPOSE 8080

CMD ["uv", "run", "--no-sync", "python", "-m", "bookshelf.mcp_server"]
