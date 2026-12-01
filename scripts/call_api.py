"""Send 3 customers to the running API and print the answer (like another app would)."""
import json

import pandas as pd
import requests

customers = pd.read_csv("data/new_customers.csv").head(3)
payload = {"customers": json.loads(customers.to_json(orient="records"))}

response = requests.post("http://127.0.0.1:8000/predict", json=payload, timeout=30)
print("Status:", response.status_code)
for row in response.json():
    print(row)