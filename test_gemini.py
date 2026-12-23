from google import genai

client = genai.Client()

response = client.models.generate_content(
    model="gemini-3.5-flash-lite",
    contents="Provide me with Arsenal FC recent 5 results.",
)
print(response.text)