FROM python:3.11-slim

WORKDIR /app

# Install dependencies first so code changes do not invalidate this layer
COPY requirements.txt setup.py README.md ./
COPY src ./src
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# The trained model is a DVC output and is not in Git. Stop the build if it was not supplied.
RUN test -f artifacts/training/model.h5 || \
    (echo "artifacts/training/model.h5 is missing: copy the trained model there before building" >&2 && exit 1)

EXPOSE 8080
CMD ["python", "app.py"]
