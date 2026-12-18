#for load
from langchain_core.documents import Document
import pymupdf   # PyMuPDF
#for clean
import re
from collections import Counter
#for metadata
from datetime import datetime, timezone
#for chunking
from langchain_text_splitters import RecursiveCharacterTextSplitter
#searching 


#----------create Embedding---------------
import os
from dotenv import load_dotenv
from langchain_chroma import Chroma

path = "policy.pdf"

def load_pdf(path):
    docs = []
    with pymupdf.open(path) as pdf:
        for n, page in enumerate(pdf, start=1):
            text = page.get_text().strip()
            if text:                      # skip blank pages
                docs.append(Document(page_content=text, metadata={
                    "source": path, "doc_type": "pdf", "page": n}))
    return docs

#for cleaning

docs = load_pdf("policy.pdf")
# pypdf alternative: PyPDFLoader("policy.pdf").load()


def norm(line):
    # The same footer with a different page number counts as the same line
    return re.sub(r"\b(\d+|[ivxlc]+)\b", "", line.lower()).strip()

def strip_markdown(text):
    text = re.sub(r"<br\s*/?>", " ", text)                        # HTML line breaks
    text = re.sub(r"^\|[\s:|-]+\|\s*$", "", text, flags=re.M)     # table separator rows |---|
    text = re.sub(r"^\|(.*)\|\s*$",                               # table rows -> a | b | c
                  lambda m: " | ".join(c.strip() for c in m.group(1).split("|")),
                  text, flags=re.M)
    text = re.sub(r"^#{1,6}\s*", "", text, flags=re.M)            # heading marks
    text = re.sub(r"\*\*|__", "", text)                           # bold marks
    text = re.sub(r"\.{3,}", " ", text)                           # dot leaders .......
    return text

def is_toc(text):
    lines = [l for l in text.splitlines() if l.strip()]
    leaders = sum(bool(re.search(r"\.{4,}\s*\d+", l)) for l in lines)
    return len(lines) > 3 and leaders / len(lines) > 0.3

def clean_docs(docs, min_chars=30, drop_toc=True):
    # Header and footer lines repeat on many pages
    counts = Counter(norm(l) for d in docs for l in set(d.page_content.splitlines()) if l.strip())
    repeated = {k for k, n in counts.items() if k and n >= max(3, len(docs) * 0.3)}
    cleaned = []
    for d in docs:
        text = d.page_content
        if drop_toc and is_toc(text):
            continue                                              # skip table-of-contents pages
        lines = [l for l in text.splitlines()
                 if norm(l) not in repeated
                 and not re.fullmatch(r"\s*(page\s*)?(\d+|[ivxlc]+|[a-z])\s*", l, re.I)]  # page numbers
        text = strip_markdown("\n".join(lines))
        text = re.sub(r"[ \t]+\n", "\n", text)                    # trailing spaces
        text = re.sub(r"[ \t]{2,}", " ", text)                    # double spaces
        text = re.sub(r"\n{3,}", "\n\n", text).strip()
        text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)              # join hyphenated words
        if len(text) >= min_chars:
            d.page_content = text
            cleaned.append(d)
    return cleaned

docs = clean_docs(docs)
print(len(docs), "pages kept")



#----------for metadata---------------

# Your extra fields: text, numbers or True/False
EXTRA_METADATA = {
    "department": "HR",
}

stamp = datetime.now(timezone.utc).isoformat()
for d in docs:
    d.metadata.update(EXTRA_METADATA)
    d.metadata["ingested_at"] = stamp

{
  "source": "policy.pdf",
  "doc_type": "pdf",
  "page": 3,
  "department": "HR",
  "ingested_at": "2026-12-13T09:30:00+00:00",
  "start_index": 0,
  "chunk_index": 0
}


#-----------for chunking--------------

splitter = RecursiveCharacterTextSplitter(
    chunk_size=900,
    chunk_overlap=150,
    add_start_index=True,
)
chunks = splitter.split_documents(docs)   # metadata is copied to every chunk
for i, c in enumerate(chunks):
    c.metadata["chunk_index"] = i

print(len(chunks), "chunks")
print(chunks[0].metadata)



load_dotenv()   # reads your keys from the .env file
for name in ["GOOGLE_API_KEY"]:
    if not os.getenv(name):
        raise RuntimeError(f"{name} is missing from your .env file")

from langchain_google_genai import GoogleGenerativeAIEmbeddings

embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")

# Check it works: every text becomes one vector of fixed length
vector = embeddings.embed_query("hello world")
print(len(vector), "dimensions")



#----------Embed and store the chunks----------

# chunks = the list of Documents from the ingestion and chunking step
vectorstore = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    collection_name="docs",
    persist_directory="./chroma_db",
)
print(len(vectorstore.get()["ids"]), "vectors stored")



#----------searching---------------
query = "your question here"

# 1. Top matches
results = vectorstore.similarity_search(query, k=4)
for doc in results:
    print(doc.metadata, doc.page_content[:150])

# 2. With scores  (Chroma returns a distance: lower means more similar)
for doc, score in vectorstore.similarity_search_with_score(query, k=4):
    print(round(score, 3), doc.metadata.get("source"))

# 3. Only chunks that match your metadata filter
metadata_filter = {"doc_type": "pdf"}
filtered = vectorstore.similarity_search(query, k=4, filter=metadata_filter)

# 4. As a retriever, ready for a RAG chain
retriever = vectorstore.as_retriever(search_kwargs={"k": 4, "filter": metadata_filter})
docs = retriever.invoke(query)