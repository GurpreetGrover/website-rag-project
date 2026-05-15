import os
import uuid
from pinecone import ServerlessSpec
from pinecone.grpc import PineconeGRPC as Pinecone
from transformers import AutoTokenizer
from google import genai
from dotenv import load_dotenv
import time
import numpy as np
from huggingface_hub import InferenceClient
import cohere

# Load environment variables from .env file
load_dotenv()

class RAGService:
    """Service for the entire RAG pipeline."""

    def __init__(self, index_name: str = "website-vectors"):
        # Configure APIs
        self.pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))
        self.client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

        # Models
        self.tokenizer = AutoTokenizer.from_pretrained('sentence-transformers/all-MiniLM-L6-v2')
        self.llm = os.getenv("GEMINI_LLM")

        # Hugging Face Inference Client for Embeddings
        self.embedding_model_name = os.getenv("HUGGINGFACE_EMBEDDER")
        self.embedding_client = InferenceClient(api_key=os.getenv("HUGGINGFACE_TOKEN"))

        # Cohere Reranker Model
        self.reranker_client = cohere.ClientV2(os.getenv("COHERE_API_KEY"))
        self.reranker_model_name = os.getenv("COHERE_RERANKER")

        # Pinecone Index
        self.index_name = index_name
        self.embedding_dim = 384
        self._initialize_index()
        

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
        """Splits text into chunks using offset mapping to preserve original formatting."""
        # Tokenize the text and get the offset mapping
        tokenization_output = self.tokenizer(
            text,
            add_special_tokens=False,
            return_offsets_mapping=True
        )
        tokens = tokenization_output['input_ids']
        offsets = tokenization_output['offset_mapping']

        if not tokens:
            return []

        chunks = []
        step = chunk_size - overlap

        for i in range(0, len(tokens), step):
            chunk_end = i + chunk_size

            # Ensure the chunk does not exceed the bounds of the token list
            if chunk_end > len(tokens):
                chunk_end = len(tokens)

            # Get the tokens and their corresponding offsets for the current chunk
            chunk_tokens = tokens[i:chunk_end]
            chunk_offsets = offsets[i:chunk_end]

            if not chunk_tokens:
                continue

            # Find the start and end character positions from the offsets
            start_char = chunk_offsets[0][0]
            end_char = chunk_offsets[-1][1]

            # Slice the original text to create the chunk
            chunk_text = text[start_char:end_char]
            chunks.append(chunk_text)

        return chunks

    def _embed_and_upsert(self, chunks: list[str], namespace: str):
        """Embeds text chunks via HF Inference and upserts them into Pinecone."""
        embeddings = self.embedding_client.feature_extraction(
            chunks,
            model=self.embedding_model_name
        )
        vectors_to_upsert = []
        for chunk, embedding in zip(chunks, embeddings):
            vector_id = str(uuid.uuid4())
            metadata = {"text": chunk}
            # Flatten any nested arrays and convert to standard floats
            clean_embedding = np.array(embedding).flatten().tolist()
            vectors_to_upsert.append((vector_id, clean_embedding, metadata))
        
        
        # Upsert in batches
        batch_size = 100
        for i in range(0, len(vectors_to_upsert), batch_size):
            batch = vectors_to_upsert[i:i + batch_size]
            self.index.upsert(vectors=batch, namespace=namespace)
    
    def _rerank_and_get_context(self, query: str, documents: list[str], top_k: int = 3) -> str:
        """Reranks documents based on relevance to the query."""
        reranked_results = self.reranker_client.rerank(
            model=self.reranker_model_name,
            query=query,
            documents=documents,
            top_n=top_k
            )
        
        final_docs_index = [doc.index for doc in (reranked_results.results)]
        final_contexts = [documents[index] for index in final_docs_index]

        return "\n\n---\n\n".join(final_contexts)



    def namespace_exists(self, namespace: str) -> bool:
        """Checks if a namespace exists in the Pinecone index."""
        try:
            stats = self.index.describe_index_stats()
            return namespace in stats.namespaces
        except Exception:
            return False

    def process_and_embed_content(self, text_content: str, namespace: str):
            """
            Chunks text, creates embeddings, upserts them to a new namespace, 
            and polls until the vectors are indexed.
            """
            print(f"Processing content for namespace: {namespace}")
            
            # Get the vector count before upserting
            try:
                stats = self.index.describe_index_stats()
                initial_vector_count = stats.namespaces.get(namespace, {}).get('vector_count', 0)
            except Exception:
                # If namespace doesn't exist yet, count is 0
                initial_vector_count = 0
            
            print(f"Initial vector count for '{namespace}': {initial_vector_count}")

            # Chunk, embed, and upsert the new content
            chunks = self._chunk_text(text_content)
            self._embed_and_upsert(chunks, namespace=namespace)
            print(f"Upserted {len(chunks)} new vectors. Waiting for indexing...")

            # Poll the index until the vector count is updated
            expected_vector_count = initial_vector_count + len(chunks)
            timeout_seconds = 120  # Set a reasonable timeout (e.g., 2 minutes)
            start_time = time.time()

            while time.time() - start_time < timeout_seconds:
                try:
                    current_stats = self.index.describe_index_stats()
                    current_vector_count = current_stats.namespaces.get(namespace, {}).get('vector_count', 0)
                    
                    print(f"Polling... Current vector count: {current_vector_count}, Expected: {expected_vector_count}")
                    
                    if current_vector_count >= expected_vector_count:
                        print("Indexing complete.")
                        return  # Success, exit the function
                    
                    time.sleep(2)  # Wait for 2 seconds before the next check
                except Exception as e:
                    print(f"An error occurred while polling index stats: {e}")
                    time.sleep(2)
            
            # If the loop finishes without the count matching, it has timed out
            print(f"Warning: Timed out after {timeout_seconds} seconds waiting for vectors to be indexed.")

    def query_namespace(self, query: str, namespace: str) -> str:
        # print(f"Querying existing namespace: {namespace}")

        """
        Performs search, reranking, and generates a final answer using an LLM.
        """
        print(f"Querying existing namespace: {namespace}")

        # Embed the user query via HF Inference and retrieve initial documents
        # The client expects a list of texts and returns a list of embeddings.
        query_raw_embedding = self.embedding_client.feature_extraction(
            [query], # Pass the query as a list
            model=self.embedding_model_name
            )
        
        # Flatten the nested array structure and convert to a standard Python list
        query_embedding = np.array(query_raw_embedding).flatten().tolist()

        query_results = self.index.query(
            vector=query_embedding,
            top_k=5, # Retrieve more for reranking
            include_metadata=True,
            namespace=namespace
        )
        initial_docs = [item['metadata']['text'] for item in query_results.get('matches', [])]

        if not initial_docs:
            return "couldn't retreive any document from the index"
        
        # Rerank and return the final top 10 chunks
        context_str = self._rerank_and_get_context(query, initial_docs, top_k=3) # Use fewer, more relevant docs for the LLM context

        # Use a prompt template to generate a final answer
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
        response = self.client.models.generate_content(model=self.llm, contents=prompt_template)
        
        return response.text
