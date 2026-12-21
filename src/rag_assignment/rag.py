import os
import hashlib
import requests
from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec
from langchain_pinecone import PineconeVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.tools import tool
from .config import POLICIES_DIR

load_dotenv()

PINECONE_INDEX_NAME = os.getenv("PINECONE_INDEX_NAME", "shopeasy-policies")
PINECONE_NAMESPACE = "shopeasy_policies"
EMBEDDING_DIM = 1024  # jina-embeddings-v3 default


class JinaEmbeddings(Embeddings):
    def __init__(self, model="jina-embeddings-v5-text-small"):
        self.model = model
        self.url = "https://api.jina.ai/v1/embeddings"
        self.headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {os.getenv('JINA_API_KEY')}",
        }

    def _embed(self, texts, task):
        response = requests.post(
            self.url,
            headers=self.headers,
            json={"model": self.model, "input": texts, "task": task},
        )
        if response.status_code != 200:
            raise RuntimeError(f"Jina API error {response.status_code}: {response.text}")
        return [item["embedding"] for item in response.json()["data"]]

    def embed_documents(self, texts):
        return self._embed(texts, task="retrieval.passage")

    def embed_query(self, text):
        return self._embed([text], task="retrieval.query")[0]


def _get_or_create_index(pc):
    existing = [i.name for i in pc.list_indexes()]
    if PINECONE_INDEX_NAME not in existing:
        pc.create_index(
            name=PINECONE_INDEX_NAME,
            dimension=EMBEDDING_DIM,
            metric="cosine",
            spec=ServerlessSpec(cloud="aws", region="us-east-1"),
        )
    return pc.Index(PINECONE_INDEX_NAME)


_vectorstore = None


def build_vectorstore():
    global _vectorstore
    if _vectorstore is not None:
        return _vectorstore

    docs = [
        Document(page_content=p.read_text(encoding="utf-8"), metadata={"source": p.name})
        for p in sorted(POLICIES_DIR.glob("*.md"))
    ]

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=400, chunk_overlap=50, separators=["\n- ", "\n", " "]
    )
    chunks = [c for c in splitter.split_documents(docs) if c.page_content.strip()]
    for chunk in chunks:
        chunk.page_content = f"[Source: {chunk.metadata['source']}]\n{chunk.page_content}"

    embeddings = JinaEmbeddings()
    pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
    index = _get_or_create_index(pc)

    vs = PineconeVectorStore(
        index=index, embedding=embeddings, namespace=PINECONE_NAMESPACE
    )

    # Idempotent upsert: deterministic IDs from source + content
    ids = [
        "policy-" + hashlib.md5(
            (c.metadata["source"] + "::" + c.page_content).encode()
        ).hexdigest()
        for c in chunks
    ]
    vs.add_documents(chunks, ids=ids)

    _vectorstore = vs
    return vs


def retrieve_policy(query: str, k: int = 3):
    vs = build_vectorstore()
    results = vs.similarity_search(query, k=k)
    sources = sorted({doc.metadata["source"] for doc in results})
    formatted = "\n\n".join(doc.page_content for doc in results)
    return formatted, sources


@tool
def search_policy_documents(query: str) -> str:
    """Search ShopEasy policy documents (return, shipping, warranty) for relevant rules. Always cite the source file."""
    text, sources = retrieve_policy(query)
    return f"Retrieved Policy Context:\n{text}\n\nSources: {', '.join(sources)}"