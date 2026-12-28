import os
import time
from dotenv import load_dotenv
from pypdf import PdfReader
import chromadb
from google import genai
from google.genai import types
from google.genai.errors import ServerError

# 1. Setup: API Key load & Gemini Client
load_dotenv()
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

PDF_PATH = "sample.pdf"
CHUNK_SIZE = 500
CHUNK_OVERLAP = 100


# --- STEP 1: LOAD ---
def load_pdf_text(path: str) -> str:
    reader = PdfReader(path)
    full_text = ""
    for page in reader.pages:
        text = page.extract_text()
        if text:
            full_text += text + "\n"
    return full_text


# --- STEP 2: SPLIT (CHUNK WITH OVERLAP) ---
def chunk_text(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    chunks = []
    start = 0
    while start < len(text):
        end = start + size
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start += size - overlap
    return chunks


# --- HELPER: GEMINI EMBEDDINGS ---
def get_embedding(text: str) -> list[float]:
    result = client.models.embed_content(
        model="gemini-embedding-001",
        contents=text,
    )
    return result.embeddings[0].values


# --- STEP 3: EMBED & STORE IN CHROMADB ---
def build_vector_db(chunks: list[str]):
    chroma_client = chromadb.PersistentClient(path="./chroma_db")
    collection = chroma_client.get_or_create_collection(name="pdf_notes")

    if collection.count() == 0:
        print(f"Generating Gemini embeddings for {len(chunks)} chunks...")
        embeddings = [get_embedding(c) for c in chunks]
        ids = [f"chunk_{i}" for i in range(len(chunks))]
        collection.add(documents=chunks, embeddings=embeddings, ids=ids)
        print("Done! Vector DB ready.")
    else:
        print(f"Loaded existing Vector DB with {collection.count()} chunks.")

    return collection


# --- STEP 4 & 5: RETRIEVE + GENERATE ---
def ask_rag(collection, question: str) -> str:
    # Step 4: Retrieve top 3 most relevant chunks using Gemini embedding
    query_embedding = get_embedding(question)
    results = collection.query(query_embeddings=[query_embedding], n_results=3)
    retrieved_chunks = results["documents"][0]
    context = "\n\n---\n\n".join(retrieved_chunks)

    # Step 5: Generate answer strictly from context
    system_instruction = (
        "You are a helpful study assistant. "
        "Answer the user's question ONLY using the provided context from their PDF notes. "
        "If the answer is not in the context, say: 'I could not find this in your notes.'"
    )

    prompt = f"""Context from PDF:
{context}

Question: {question}
Answer:"""

    for attempt in range(3):
        try:
            response = client.models.generate_content(
                model="gemini-3.5-flash-lite",
                contents=prompt,
                config=types.GenerateContentConfig(
                    system_instruction=system_instruction,
                    temperature=0.0,
                ),
            )
            return response.text
        except ServerError:
            print(f"Server busy (503). Retrying... ({attempt + 1}/3)")
            time.sleep(3)

    return "Model is currently busy. Please try again in a moment."


if __name__ == "__main__":
    if not os.path.exists(PDF_PATH):
        print(f"Error: '{PDF_PATH}' not found in this folder!")
        exit(1)

    print("1. Loading PDF...")
    raw_text = load_pdf_text(PDF_PATH)

    print("2. Chunking text...")
    chunks = chunk_text(raw_text)
    print(f"Created {len(chunks)} overlapping chunks.")

    print("3. Connecting to Vector DB...")
    collection = build_vector_db(chunks)

    print("\n--- RAG PDF Chat Ready! (type 'exit' to quit) ---")
    while True:
        user_q = input("\nAsk a question from your notes: ").strip()
        if user_q.lower() in ("exit", "quit"):
            break
        if not user_q:
            continue

        answer = ask_rag(collection, user_q)
        print(f"\nAnswer:\n{answer}")