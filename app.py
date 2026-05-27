from pypdf import PdfReader
from deep_translator import GoogleTranslator
from sentence_transformers import SentenceTransformer, util

# Load PDF
reader = PdfReader(
    r"C:\Users\kanch\OneDrive\Desktop\LLM & RAG\minimal-rag\Your contract McFIT_ SPRING DEAL 12M Premium 2026.pdf"
)

text = ""

# Extract text
for page in reader.pages:
    text += page.extract_text()

# Translate text
translated = GoogleTranslator(
    source='auto',
    target='en'
).translate(text[:3000])

# Split into chunks
chunks = translated.split(". ")

# Load embedding model
model = SentenceTransformer('all-MiniLM-L6-v2')

# Create embeddings for chunks
chunk_embeddings = model.encode(chunks)

# Ask user question
question = input("Ask your question: ")

# Convert question to embedding
question_embedding = model.encode(question)

# Find most similar chunk
scores = util.cos_sim(question_embedding, chunk_embeddings)[0]

best_match_index = scores.argmax()

# Print answer
print("\nBest Answer:\n")
print(chunks[best_match_index])