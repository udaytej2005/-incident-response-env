FROM python:3.11-slim

# Metadata
LABEL name="incident-response-env"
LABEL version="1.0.0"
LABEL description="OpenEnv SRE Incident Response Training Environment"

# Create non-root user (HF Spaces requirement)
RUN useradd -m -u 1000 appuser

WORKDIR /app

# Install dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy project
COPY --chown=appuser:appuser . .

# Create necessary dirs
RUN mkdir -p /app/logs && chown appuser:appuser /app/logs

USER appuser

# Expose port (HF Spaces uses 7860)
EXPOSE 7860

# Environment variables (overridden at runtime)
ENV PORT=7860
ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:7860/health')"

# Run the FastAPI app
CMD ["python", "-m", "uvicorn", "app:app", "--host", "0.0.0.0", "--port", "7860", "--workers", "1"]
