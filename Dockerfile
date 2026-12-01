# 1. Start from a small official Linux image that already has Python 3.13
FROM python:3.13-slim

# 2. LightGBM needs this system library to run
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# 3. Work inside the folder /app in the box
WORKDIR /app

# 4. Install only the libraries the API needs
COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt

# 5. Copy our code and the trained model into the box
COPY src/ src/
COPY models/churn_model.joblib models/churn_model.joblib

# 6. The API listens on port 8000
EXPOSE 8000

# 7. The command that runs when the box starts
CMD ["uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "8000"]