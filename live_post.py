"""POST one record to the deployed API and print the result and status code."""
import os
import sys

import requests

URL = os.environ.get(
    "API_URL", "https://census-fastapi-7wsh.onrender.com"
).rstrip("/")

record = {
    "age": 52,
    "workclass": "Self-emp-inc",
    "fnlgt": 287927,
    "education": "HS-grad",
    "education-num": 9,
    "marital-status": "Married-civ-spouse",
    "occupation": "Exec-managerial",
    "relationship": "Wife",
    "race": "White",
    "sex": "Female",
    "capital-gain": 15024,
    "capital-loss": 0,
    "hours-per-week": 40,
    "native-country": "United-States",
}

if __name__ == "__main__":
    url = sys.argv[1].rstrip("/") if len(sys.argv) > 1 else URL
    response = requests.post(f"{url}/predict", json=record, timeout=120)
    print(f"POST {url}/predict")
    print(f"Status code: {response.status_code}")
    print(f"Model inference result: {response.json()}")
