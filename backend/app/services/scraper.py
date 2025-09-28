import requests
from bs4 import BeautifulSoup, Comment
import re
from urllib.parse import urlparse

class ScraperService:
    """A service to fetch and clean HTML content from a URL."""
    
    def __init__(self, timeout: int = 30):
        self.timeout = timeout
        self.session = requests.Session()
        self.session.headers.update({
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
        })

    def _validate_url(self, url: str) -> bool:
        """Validates if the URL is properly formatted."""
        try:
            result = urlparse(url)
            return all([result.scheme, result.netloc])
        except Exception:
            return False

    def get_clean_text_from_url(self, url: str) -> str:
        """
        Fetches, cleans, and extracts plain text from a URL.
        
        Args:
            url (str): The URL to process.
            
        Returns:
            str: The extracted and cleaned text content.
            
        Raises:
            ValueError: If URL is invalid or content cannot be fetched/cleaned.
        """
        if not self._validate_url(url):
            raise ValueError(f"Invalid URL format: {url}")

        try:
            response = self.session.get(url, timeout=self.timeout)
            response.raise_for_status()
            
            soup = BeautifulSoup(response.text, 'lxml')
            
            # Remove unwanted tags
            for tag in soup(['script', 'style', 'meta', 'link', 'noscript', 'head', 'iframe']):
                tag.decompose()
            
            # Remove comments
            for comment in soup.find_all(string=lambda text: isinstance(text, Comment)):
                comment.extract()
            
            # Get text and clean up whitespace
            text_content = soup.get_text(separator=' ', strip=True)
            text_content = re.sub(r'\s+', ' ', text_content)
            
            if not text_content:
                raise ValueError("Could not extract any meaningful text from the URL.")
                
            return text_content
            
        except requests.RequestException as e:
            raise ValueError(f"Failed to fetch content from URL: {e}")
        except Exception as e:
            raise ValueError(f"An error occurred during scraping: {e}")