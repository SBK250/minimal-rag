from pypdf import PdfReader
from deep_translator import GoogleTranslator
from sentence_transformers import SentenceTransformer, util
import torch

# -----------------------------
# LOAD PDF
# -----------------------------
reader = PdfReader(
    r"C:\Users\kanch\OneDrive\Desktop\LLM & RAG\minimal-rag\Your contract McFIT_ SPRING DEAL 12M Premium 2026.pdf"
)

text = ""

for page in reader.pages:
    text += page.extract_text()

# -----------------------------
# TRANSLATE TEXT
# -----------------------------
translated = GoogleTranslator(
    source='auto',
    target='en'
).translate(text[:4000])

# -----------------------------
# CHUNKING
# -----------------------------
chunks = translated.split(". ")

print(f"\nTotal Chunks Created: {len(chunks)}")

# -----------------------------
# LOAD EMBEDDING MODEL
# -----------------------------
model = SentenceTransformer('all-MiniLM-L6-v2')

# -----------------------------
# CREATE CHUNK EMBEDDINGS
# -----------------------------
chunk_embeddings = model.encode(
    chunks,
    convert_to_tensor=True
)

print("\nEmbeddings generated successfully!")

# -----------------------------
# USER QUESTION
# -----------------------------
question = input("\nAsk your question: ")

# -----------------------------
# QUESTION EMBEDDING
# -----------------------------
question_embedding = model.encode(
    question,
    convert_to_tensor=True
)

# -----------------------------
# SIMILARITY SEARCH
# -----------------------------
scores = util.cos_sim(
    question_embedding,
    chunk_embeddings
)[0]

# -----------------------------
# TOP-K RETRIEVAL
# -----------------------------
top_results = torch.topk(scores, k=3)

print("\n==============================")
print("TOP RETRIEVED RESULTS")
print("==============================")

retrieved_chunks = []

for score, idx in zip(top_results.values, top_results.indices):

    retrieved_chunks.append(chunks[idx])

    print(f"\nRetrieval Score: {score:.4f}")
    print(f"Chunk Index: {idx}")
    print("\nRetrieved Text:\n")
    print(chunks[idx])
    print("\n----------------------")

# -----------------------------
# SIMPLE RERANKING
# -----------------------------
best_chunk = max(
    retrieved_chunks,
    key=lambda x: len(x)
)

print("\n==============================")
print("FINAL RERANKED ANSWER")
print("==============================")

print(best_chunk)