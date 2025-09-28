# Website RAG Project

A full-stack web application that enables intelligent search through website content using Retrieval-Augmented Generation (RAG). Users can input any website URL and search query to get AI-powered answers based on the website's content.

## 🚀 Features

- **Web Scraping**: Automatically extracts and cleans text content from any website
- **Vector Search**: Uses sentence transformers to create embeddings and Pinecone for vector storage
- **Intelligent Reranking**: Cross-encoder model reranks results for better relevance
- **AI-Powered Answers**: Google Gemini 2.5 Flash generates contextual responses
- **Caching**: Content is cached by namespace to avoid re-scraping
- **Modern UI**: Clean, responsive React frontend with loading states and error handling
- **RESTful API**: FastAPI backend with automatic documentation

## 🏗️ Architecture

### Backend (FastAPI)
- **Scraper Service**: Fetches and cleans HTML content from URLs
- **RAG Service**: Handles text chunking, embedding, vector storage, and query processing
- **Vector Database**: Pinecone for storing and retrieving embeddings
- **LLM Integration**: Google Gemini for generating final answers

### Frontend (React)
- **Search Interface**: Clean form for URL and query input
- **Real-time Feedback**: Loading states and error handling
- **Responsive Design**: Modern UI with Inter font and smooth animations

## 🛠️ Tech Stack

### Backend
- **FastAPI** - Web framework
- **Pinecone** - Vector database
- **Sentence Transformers** - Text embeddings
- **Google Generative AI** - Language model
- **BeautifulSoup** - Web scraping
- **Pydantic** - Data validation

### Frontend
- **React 19** - UI framework
- **Axios** - HTTP client
- **CSS3** - Styling with modern design

## 📋 Prerequisites

- Python 3.8+
- Node.js 16+
- Pinecone account and API key
- Google AI API key

## 🚀 Installation

### 1. Clone the Repository
```bash
git clone <repository-url>
cd website-rag-project
```

### 2. Backend Setup

Create a Python virtual environment [[memory:2418519]]:
```bash
cd backend
python -m venv venv
```

Activate the virtual environment:
```bash
# Windows
venv\Scripts\activate

# macOS/Linux
source venv/bin/activate
```

Install dependencies:
```bash
pip install -r requirements.txt
```

### 3. Environment Configuration

Create a `.env` file in the `backend` directory:
```env
PINECONE_API_KEY=your_pinecone_api_key_here
GEMINI_API_KEY=your_google_ai_api_key_here
```

### 4. Frontend Setup

```bash
cd frontend
npm install
```

## 🏃‍♂️ Running the Application

### Start the Backend
```bash
cd backend
# Make sure virtual environment is activated
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

The API will be available at `http://localhost:8000`
- API Documentation: `http://localhost:8000/docs`
- Alternative docs: `http://localhost:8000/redoc`

### Start the Frontend
```bash
cd frontend
npm start
```

The frontend will be available at `http://localhost:3000`

## 📖 Usage

1. **Open the Application**: Navigate to `http://localhost:3000`
2. **Enter Website URL**: Input the URL of the website you want to search
3. **Enter Search Query**: Type your question or search term
4. **Click Search**: The application will:
   - Scrape the website content (if not already cached)
   - Create embeddings and store them in Pinecone
   - Search for relevant content
   - Generate an AI-powered answer

## 🔧 API Endpoints

### POST `/search`
Search for content within a website.

**Request Body:**
```json
{
  "url": "https://example.com",
  "query": "What is this website about?"
}
```

**Response:**
```json
{
  "answer": "This website is about...",
  "message": "Search completed successfully."
}
```

## 🏗️ Project Structure

```
website-rag-project/
├── backend/
│   ├── app/
│   │   ├── __init__.py
│   │   ├── main.py              # FastAPI application
│   │   ├── schemas.py           # Pydantic models
│   │   └── services/
│   │       ├── __init__.py
│   │       ├── rag_service.py   # RAG pipeline logic
│   │       └── scraper.py       # Web scraping service
│   ├── requirements.txt         # Python dependencies
│   └── venv/                    # Virtual environment
├── frontend/
│   ├── public/
│   │   └── index.html
│   ├── src/
│   │   ├── App.js              # Main React component
│   │   ├── App.css             # Styling
│   │   ├── index.js            # React entry point
│   │   └── index.css           # Global styles
│   ├── package.json            # Node.js dependencies
│   └── node_modules/           # Installed packages
└── README.md                   # This file
```

## 🔍 How It Works

1. **Content Ingestion**: When a URL is first searched, the scraper extracts clean text content
2. **Text Processing**: Content is chunked into smaller pieces (500 tokens with 50 token overlap)
3. **Embedding Creation**: Each chunk is converted to a 384-dimensional vector using sentence transformers
4. **Vector Storage**: Embeddings are stored in Pinecone with a namespace based on the URL
5. **Query Processing**: User queries are embedded and used to search the vector database
6. **Reranking**: Cross-encoder model reranks results for better relevance
7. **Answer Generation**: Top relevant chunks are sent to Gemini to generate a contextual answer

## ⚙️ Configuration

### Chunking Parameters
- **Chunk Size**: 500 tokens
- **Overlap**: 50 tokens
- **Embedding Model**: `sentence-transformers/all-MiniLM-L6-v2`
- **Reranker**: `cross-encoder/ms-marco-MiniLM-L-6-v2`

### Vector Database
- **Provider**: Pinecone
- **Dimension**: 384
- **Metric**: Cosine similarity
- **Cloud**: AWS (us-east-1)

## 🚨 Error Handling

The application includes comprehensive error handling for:
- Invalid URLs
- Network connectivity issues
- API rate limits
- Content extraction failures
- Vector database errors

## 🔒 Security Considerations

- CORS is configured for development (allows all origins)
- API keys should be stored securely in environment variables
- Consider implementing rate limiting for production use
- Validate and sanitize all user inputs

## 🚀 Deployment

### Backend Deployment
1. Set up environment variables in your deployment platform
2. Install dependencies: `pip install -r requirements.txt`
3. Run with: `uvicorn app.main:app --host 0.0.0.0 --port 8000`

### Frontend Deployment
1. Build the application: `npm run build`
2. Serve the `build` folder with a static file server
3. Update API endpoint URLs for production

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## 📄 License

This project is open source and available under the [MIT License](LICENSE).

## 🆘 Troubleshooting

### Common Issues

1. **CORS Errors**: Ensure the backend is running on the correct port
2. **API Key Errors**: Verify your `.env` file has the correct API keys
3. **Pinecone Connection Issues**: Check your Pinecone API key and region settings
4. **Scraping Failures**: Some websites may block automated requests

### Getting Help

If you encounter issues:
1. Check the console for error messages
2. Verify all environment variables are set correctly
3. Ensure all dependencies are installed
4. Check the API documentation at `http://localhost:8000/docs`

---

**Note**: This application is designed for educational and development purposes. For production use, consider implementing additional security measures, rate limiting, and error monitoring.
