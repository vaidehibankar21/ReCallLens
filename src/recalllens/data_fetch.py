"""Fetch CPSC recall notices and save to data/cpsc_recalls.json."""

import json
import os

import requests
from dotenv import load_dotenv

load_dotenv()

CPSC_URL = "https://www.saferproducts.gov/RestWebServices/Recall?format=json"


def fetch_cpsc_recalls(limit: int = 10000) -> None:
    print(f"Fetching up to {limit} recall notices from CPSC...")
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/120.0.0.0 Safari/537.36"
        ),
        "Accept": "application/json, text/plain, */*",
        "Accept-Language": "en-US,en;q=0.9",
    }
    try:
        response = requests.get(CPSC_URL, headers=headers, timeout=30)
        response.raise_for_status()
        data = response.json()[:limit]

        os.makedirs("data", exist_ok=True)
        with open("data/cpsc_recalls.json", "w", encoding="utf-8") as f:
            json.dump(data, f, indent=4)

        print(f"Saved {len(data)} recalls to data/cpsc_recalls.json")

    except requests.RequestException as e:
        print(f"Error: {e}")
        if e.response is not None:
            print(f"   status={e.response.status_code}, body={e.response.text[:300]}")


if __name__ == "__main__":
    fetch_cpsc_recalls()
