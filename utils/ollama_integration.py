import json

import requests


def process_with_deepseek(text: str, ollama_host: str = "http://localhost:11434"):
    """
    Sends the transcribed text to the Deepseek model via the Ollama API.
    """
    try:
        response = requests.post(
            f"{ollama_host}/api/generate",
            json={
                "model": "deepseek-coder",  # Or your specific Deepseek model
                "prompt": f"Summarize the following text: {text}",
            },
        )
        response.raise_for_status()

        # Process the streaming response
        summary = ""
        for line in response.iter_lines():
            if line:
                decoded_line = json.loads(line.decode("utf-8"))
                summary += decoded_line.get("response", "")
        return summary

    except requests.exceptions.RequestException as e:
        return f"Error connecting to Ollama: {e}"
