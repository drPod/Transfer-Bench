"""File-based caching for API responses."""

import hashlib
import json
import pickle
from pathlib import Path
from typing import Optional, Any
from datetime import datetime, timedelta

from ..config import Config


class ResponseCache:
    """File-based cache for API responses."""
    
    def __init__(self, cache_dir: Optional[Path] = None, ttl_days: int = 30):
        """
        Initialize response cache.
        
        Args:
            cache_dir: Directory to store cache files (default: data/cache)
            ttl_days: Time-to-live in days (default: 30)
        """
        if cache_dir is None:
            cache_dir = Config.DATA_DIR / "cache"
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.ttl_days = ttl_days
    
    def _generate_key(self, prompt: str, model: str, language: str, **kwargs) -> str:
        """
        Generate cache key from parameters.
        
        Args:
            prompt: The prompt text
            model: Model name
            language: Language code
            **kwargs: Additional parameters to include in key
            
        Returns:
            MD5 hash of the key
        """
        key_data = {
            "prompt": prompt,
            "model": model,
            "language": language,
            **kwargs
        }
        key_string = json.dumps(key_data, sort_keys=True)
        return hashlib.md5(key_string.encode()).hexdigest()
    
    def _get_cache_path(self, cache_key: str) -> Path:
        """Get file path for cache key."""
        return self.cache_dir / f"{cache_key}.pkl"
    
    def get(
        self,
        prompt: str,
        model: str,
        language: str,
        **kwargs
    ) -> Optional[Any]:
        """
        Retrieve cached response.
        
        Args:
            prompt: The prompt text
            model: Model name
            language: Language code
            **kwargs: Additional parameters
            
        Returns:
            Cached response if found and not expired, None otherwise
        """
        if not Config.CACHE_RESPONSES:
            return None
        
        cache_key = self._generate_key(prompt, model, language, **kwargs)
        cache_path = self._get_cache_path(cache_key)
        
        if not cache_path.exists():
            return None
        
        try:
            with open(cache_path, 'rb') as f:
                cached_data = pickle.load(f)
            
            # Check expiration
            cache_time = cached_data.get('timestamp', datetime.min)
            if datetime.now() - cache_time > timedelta(days=self.ttl_days):
                cache_path.unlink()  # Delete expired cache
                return None
            
            return cached_data.get('response')
        except Exception:
            # If cache is corrupted, delete it
            if cache_path.exists():
                cache_path.unlink()
            return None
    
    def set(
        self,
        prompt: str,
        model: str,
        language: str,
        response: Any,
        **kwargs
    ) -> None:
        """
        Store response in cache.
        
        Args:
            prompt: The prompt text
            model: Model name
            language: Language code
            response: Response to cache
            **kwargs: Additional parameters
        """
        if not Config.CACHE_RESPONSES:
            return
        
        cache_key = self._generate_key(prompt, model, language, **kwargs)
        cache_path = self._get_cache_path(cache_key)
        
        try:
            cached_data = {
                'response': response,
                'timestamp': datetime.now(),
                'prompt': prompt,
                'model': model,
                'language': language,
                **kwargs
            }
            
            with open(cache_path, 'wb') as f:
                pickle.dump(cached_data, f)
        except Exception:
            # Silently fail if cache write fails
            pass
    
    def clear(self, older_than_days: Optional[int] = None) -> int:
        """
        Clear cache entries.
        
        Args:
            older_than_days: Only clear entries older than this (None = clear all)
            
        Returns:
            Number of files deleted
        """
        deleted = 0
        cutoff = datetime.now() - timedelta(days=older_than_days) if older_than_days else None
        
        for cache_file in self.cache_dir.glob("*.pkl"):
            try:
                if cutoff:
                    # Check file modification time
                    if datetime.fromtimestamp(cache_file.stat().st_mtime) < cutoff:
                        cache_file.unlink()
                        deleted += 1
                else:
                    cache_file.unlink()
                    deleted += 1
            except Exception:
                continue
        
        return deleted

