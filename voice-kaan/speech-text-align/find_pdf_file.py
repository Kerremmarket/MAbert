import os
import requests

API_KEY = os.getenv("OPENAI_API_KEY")
if not API_KEY:
    raise RuntimeError("Missing OPENAI_API_KEY environment variable. Set it before running.")

# Create the headers for authentication
headers = {"Authorization": f"Bearer {API_KEY}"}

data = {
    "model": "gpt-4o-mini",
    "messages": [{"role": "user", "content": "Say this is a test!"}],
    "temperature": 0.7,
}

# Example of making a GET request to the API with the headers
response = requests.post(
    "https://api.openai.com/v1/chat/completions",
    headers=headers,
    json=data,
    timeout=10,
)


# Print the response
print(response.status_code)
print(response.json())  # or response.text if the response is not in JSON format
