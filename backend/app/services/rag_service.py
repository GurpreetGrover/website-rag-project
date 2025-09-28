import os
import uuid
from pinecone import ServerlessSpec
from pinecone.grpc import PineconeGRPC as Pinecone
from sentence_transformers import SentenceTransformer, CrossEncoder
from transformers import AutoTokenizer
import google.generativeai as genai
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

class RAGService:
    """Service for the entire RAG pipeline."""

    def __init__(self, index_name: str = "website-vectors"):
        # Configure APIs
        self.pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))
        genai.configure(api_key=os.getenv("GEMINI_API_KEY"))

        # Models
        self.tokenizer = AutoTokenizer.from_pretrained('sentence-transformers/all-MiniLM-L6-v2')
        self.embedding_model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
        self.reranker_model = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
        self.llm = genai.GenerativeModel("gemini-2.5-flash-preview-09-2025")

        # Pinecone Index
        self.index_name = index_name
        self.embedding_dim = 384
        

    def _initialize_index(self):
        """Creates the Pinecone index if it doesn't exist."""
        if self.index_name not in self.pc.list_indexes().names():
            self.pc.create_index(
                name=self.index_name,
                dimension=self.embedding_dim,
                metric="cosine",
                spec=ServerlessSpec(
                    cloud = "aws",
                    region="us-east-1"
                    )
            )
        self.index = self.pc.Index(self.index_name)

    def _chunk_text(self, text: str, chunk_size: int = 500, overlap: int = 50) -> list[str]:
        """Splits text into chunks."""
        tokens = self.tokenizer.encode(text, add_special_tokens=False)
        chunks = []
        step = chunk_size - overlap
        for i in range(0, len(tokens), step):
            chunk_tokens = tokens[i:i + chunk_size]
            chunk_text = self.tokenizer.decode(chunk_tokens, skip_special_tokens=True)
            chunks.append(chunk_text)
        return chunks

    def _embed_and_upsert(self, chunks: list[str], namespace: str):
        """Embeds text chunks and upserts them into Pinecone under a specific namespace."""
        self._initialize_index()
        # # Clear any old data for this URL (namespace)
        # self.index.delete(delete_all=True, namespace=namespace)

        embeddings = self.embedding_model.encode(chunks, show_progress_bar=False)
        vectors_to_upsert = []
        for chunk, embedding in zip(chunks, embeddings):
            vector_id = str(uuid.uuid4())
            metadata = {"text": chunk}
            vectors_to_upsert.append((vector_id, embedding.tolist(), metadata))
        
        # Upsert in batches
        batch_size = 100
        for i in range(0, len(vectors_to_upsert), batch_size):
            batch = vectors_to_upsert[i:i + batch_size]
            self.index.upsert(vectors=batch, namespace=namespace)
    
    def _rerank_and_get_context(self, query: str, documents: list[str], top_k: int = 3) -> str:
        """Reranks documents based on relevance to the query."""
        pairs = [[query, doc] for doc in documents]
        scores = self.reranker_model.predict(pairs)
        
        reranked_results = sorted(zip(documents, scores), key=lambda x: x[1], reverse=True)
        
        final_contexts = [doc for doc, score in reranked_results[:top_k]]
        return "\n\n---\n\n".join(final_contexts)


    def namespace_exists(self, namespace: str) -> bool:
        """Checks if a namespace exists in the Pinecone index."""
        try:
            stats = self.index.describe_index_stats()
            return namespace in stats.namespaces
        except Exception:
            return False

    def process_and_embed_content(self, text_content: str, namespace: str):
        """Chunks text, creates embeddings, and upserts them to a new namespace."""
        print(f"Creating new namespace: {namespace}")
        chunks = self._chunk_text(text_content)
        self._embed_and_upsert(chunks, namespace=namespace)
        print("Namespace creation and embedding complete.")

    def query_namespace(self, query: str, namespace: str) -> str:
        """
        Performs search, reranking, and generates a final answer using an LLM.
        """
        print(f"Querying existing namespace: {namespace}")

        # 1. Embed the user query and retrieve initial documents
        query_embedding = self.embedding_model.encode(query).tolist()
        query_results = self.index.query(
            vector=query_embedding,
            top_k=10, # Retrieve more for reranking
            include_metadata=True,
            namespace=namespace
        )
        initial_docs = [item['metadata']['text'] for item in query_results.get('matches', [])]

        if not initial_docs:
            return []
        
        # 2. Rerank and return the final top 10 chunks
        context_str = self._rerank_and_get_context(query, initial_docs, top_k=3) # Use fewer, more relevant docs for the LLM context

        # 3. Use a prompt template to generate a final answer
        prompt_template = f"""
        You are a helpful assistant that answers questions based on the provided context from a website.
        Answer the user's question using only the information given in the context below.
        If the information is not in the context, say "I couldn't find information about that on this website."

        CONTEXT:
        {context_str}

        QUESTION:
        {query}

        ANSWER:
        """

        print("Generating final answer with LLM...")
        response = self.llm.generate_content(prompt_template)
        
        return response.text




    # def process_query(self, text_content: str, query: str, namespace: str) -> list[str]:
    #     """
    #     Main method to process a query against text content.
    #     It chunks, embeds, upserts, queries, and generates a response.
    #     """
    #     # 1. Chunk and embed the source text
    #     chunks = self._chunk_text(text_content)
    #     self._embed_and_upsert(chunks, namespace=namespace)

    #     # 2. Embed the user query and retrieve initial documents
    #     query_embedding = self.embedding_model.encode(query).tolist()
    #     query_results = self.index.query(
    #         vector=query_embedding,
    #         top_k=10, # Retrieve more for reranking
    #         include_metadata=True,
    #         namespace=namespace
    #     )
    #     initial_docs = [item['metadata']['text'] for item in query_results['matches']]
        
    #     # 3. Rerank and generate the final prompt
    #     context_str = self._rerank_and_get_context(query, initial_docs, top_k=10)
        
    #     # Simply return the top 10 relevant chunks as requested
    #     return context_str.split("\n\n---\n\n")