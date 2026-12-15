# Runs the Streamlit app. Works on Hugging Face Spaces (Docker SDK, port 7860) or any Docker host.
# The search index and the embedding model are built into the image, so the container starts in seconds.
# Pass the LLM key at run time:  docker run -p 7860:7860 -e GOOGLE_API_KEY=... rag-document-assistant
FROM python:3.11-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY pyproject.toml .
COPY src ./src
COPY app ./app
COPY .streamlit ./.streamlit
COPY data/docs ./data/docs
RUN pip install --no-cache-dir -e . \
 && python -c "from ragdoc.retrieval import load_retriever; load_retriever(with_reranker=False)"

# Hugging Face Spaces runs containers as a non-root user
RUN useradd -m appuser && chown -R appuser /app
USER appuser

EXPOSE 7860
CMD ["streamlit", "run", "app/streamlit_app.py", "--server.port=7860", "--server.address=0.0.0.0", "--server.headless=true"]
