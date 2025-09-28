from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from .schemas import SearchRequest, SearchResponse
from .services.scraper import ScraperService
from .services.rag_service import RAGService
import re 
from urllib.parse import urlparse

app = FastAPI(
    title="Website RAG API",
    description="API to search content within a website using a RAG pipeline."
)

# Allow CORS for frontend communication
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Or specify your frontend URL e.g., "http://localhost:3000"
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize services
scraper_service = ScraperService()
rag_service = RAGService()


# In backend/app/main.py

@app.post("/search", response_model=SearchResponse)
async def search_website(request: SearchRequest):
    try:
        # Parse the URL into its components
        parsed_url = urlparse(str(request.url))
        
        # Combine the domain and path for a more specific identifier
        full_identifier = parsed_url.netloc + parsed_url.path
        
        # Sanitize the combined string, removing invalid characters
        sanitized_identifier = re.sub(r'[^a-zA-Z0-9]', '-', full_identifier)
        
        # Clean up any trailing hyphens that might result from a path ending in "/"
        # and truncate to a safe length
        namespace = sanitized_identifier.strip('-')[:63]
        
        print(f"Received request for namespace: {namespace} with query: '{request.query}'")


        # Check if the namespace already exists (i.e., content is cached)
        if not rag_service.namespace_exists(namespace):
            print(f"Namespace '{namespace}' not found. Starting scraping and embedding process.")
            
            # 1. Scrape the website content
            clean_text = scraper_service.get_clean_text_from_url(str(request.url))
            print(f"Scraping successful. Text length: {len(clean_text)} characters.")
            
            # 2. Process and embed the content into the new namespace
            rag_service.process_and_embed_content(
                text_content=clean_text,
                namespace=namespace
            )
        else:
            print(f"Namespace '{namespace}' found. Skipping scraping and embedding.")

        # 3. Query the namespace to get the final synthesized answer
        llm_answer = rag_service.query_namespace(
            query=request.query,
            namespace=namespace
        )
        print("Search complete.")
        
        return SearchResponse(
            answer=llm_answer,
            message="Search completed successfully."
        )

    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    except Exception as e:
        print(f"An unexpected error occurred: {e}")
        raise HTTPException(status_code=500, detail="An internal server error occurred.")