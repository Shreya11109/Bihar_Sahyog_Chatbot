from chatbot.ollama_client import OllamaClient

client = OllamaClient()

response = client.generate(
    "What is Artificial Intelligence?"
)

print(response)