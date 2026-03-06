import google.generativeai as genai

genai.configure(api_key="AIzaSyD8wWZG98OCtbriyZo6lwfZo4OueAlqPP0")

model = genai.GenerativeModel("gemini-1.5-flash")

response = model.generate_content("Explain transformers in simple words")

print(response.text)