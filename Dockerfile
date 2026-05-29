# Use Python 3.11 slim image for smaller size
FROM python:3.11-slim

# Set working directory
WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements first for better caching
COPY requirements.txt .

# Install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Copy application files (faiss_index/ se genera en runtime desde business-models-json.txt)
COPY app.py .
COPY rag_service.py .
COPY bmc_parser.py .
COPY bmc_validator.py .
COPY context_builder.py .
COPY api_config.py .
COPY gradio_ui.py .
COPY prompt_config.py .
COPY query_classifier.py .
COPY web_search_service.py .
COPY business-models-json.txt .

# Create a non-root user for security
RUN useradd -m -u 1000 appuser && chown -R appuser:appuser /app
USER appuser

# Expose port (Cloud Run will set PORT env var)
EXPOSE 8080

# Set environment variables
ENV PYTHONUNBUFFERED=1
ENV GRADIO_SERVER_NAME=0.0.0.0

# Run the application
CMD ["python", "app.py"]
