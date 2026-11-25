
import requests

OLLAMA_URL = "http://localhost:11434/api/generate"

payload = {
    "model": "llama3:latest",
    "prompt": "Explain briefly what a critical IT support incident is.",
    "stream": False,
    "options": {
        "temperature": 0.2,
        "num_ctx": 2048
    }
}

try:
    response = requests.post(
        OLLAMA_URL,
        json=payload,
        timeout=180
    )

    response.raise_for_status()

    result = response.json()

    print("\nOLLAMA RESPONSE")
    print("=" * 50)
    print(result["response"])

    print("\nModel:", result["model"])
    print("Total duration:", result.get("total_duration"))

except requests.exceptions.ConnectionError:
    print("ERROR: Ollama is not running.")

except requests.exceptions.Timeout:
    print("ERROR: The model took too long to respond.")

except requests.exceptions.RequestException as error:
    print("ERROR:", error)
