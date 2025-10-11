import React, { useState } from 'react';
import axios from 'axios';
import './App.css';

function App() {
  const [url, setUrl] = useState('');
  const [query, setQuery] = useState('');
  const [answer, setAnswer] = useState('');
  const [isLoading, setIsLoading] = useState(false);
  const [error, setError] = useState('');
  const [searched, setSearched] = useState(false);

  const handleSearch = async (e) => {
    e.preventDefault();
    if (!url || !query) {
      setError('Please enter both a URL and a search query.');
      return;
    }
    
    setIsLoading(true);
    setError('');
    setAnswer('');
    setSearched(true);

    const apiUrl = process.env.REACT_APP_API_URL || 'http://localhost:8000';

    try {
      const response = await axios.post(`${apiUrl}/search`, {
        url: url,
        query: query,
      });
      setAnswer(response.data.answer);
    } catch (err) {
      const errorMessage = err.response?.data?.detail || 'An unexpected error occurred.';
      setError(`Failed to fetch results: ${errorMessage}`);
    } finally {
      setIsLoading(false);
    }
  };

  return (
    <div className="container">
      <div className="header">
        <h1>Website Content Search</h1>
        <p>Search through website content with precision</p>
      </div>

      <form onSubmit={handleSearch} className="search-form">
        <div className="input-group">
          <span className="icon">🌐</span>
          <input
            type="text"
            value={url}
            onChange={(e) => setUrl(e.target.value)}
            placeholder="Enter website URL"
            disabled={isLoading}
          />
        </div>
        <div className="input-group">
          <span className="icon">🔍</span>
          <input
            type="text"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Enter your search query"
            disabled={isLoading}
          />
        </div>
        <button type="submit" className="search-button" disabled={isLoading}>
          {isLoading ? 'Searching...' : 'Search'}
        </button>
      </form>

      {error && <div className="error-message">{error}</div>}
      
      <div className="results-container">
        {isLoading && <div className="status-message">Fetching and analyzing content...</div>}
        
        {!isLoading && searched && answer && <h2>Answer</h2>}
        
        {!isLoading && answer && (
          <div className="result-card">
            {/* Using pre-wrap to preserve formatting like newlines from the LLM */}
            <p style={{ whiteSpace: 'pre-wrap' }}>{answer}</p>
          </div>
        )}

        {!isLoading && searched && !answer && !error && (
          <div className="status-message">
            I couldn't find information about that on this website.
          </div>
        )}
      </div>
    </div>
  );
}

export default App;