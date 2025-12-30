from __future__ import annotations

import json
import logging
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)

CACHE_DIR = Path(__file__).parent.parent.parent / "data"
CACHE_FILE = CACHE_DIR / "drone_locations.json"

CACHE_REFRESH_INTERVAL = 3600

PROGRAM_MAPPINGS = {
    "Salt Lake City": "bear_river",
    "Salt Lake": "bear_river", 
    "Pendleton": "pendleton",
    "Jordan": "jordan",
}


class DroneLocationCache:
    
    def __init__(self):
        self._cache: Dict[str, Dict[str, Any]] = {}
        self._last_refresh: Optional[datetime] = None
        self._lock = threading.Lock()
        self._refresh_thread: Optional[threading.Thread] = None
        self._running = False
        
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        
        self._load_cache()
    
    def _load_cache(self) -> bool:
        try:
            if CACHE_FILE.exists():
                with open(CACHE_FILE, 'r') as f:
                    data = json.load(f)
                    self._cache = data.get("locations", {})
                    refresh_time = data.get("last_refresh")
                    if refresh_time:
                        self._last_refresh = datetime.fromisoformat(refresh_time)
                    logger.info(f"Loaded {len(self._cache)} drone locations from cache")
                    return True
        except Exception as e:
            logger.error(f"Failed to load cache: {e}")
        return False
    
    def _save_cache(self) -> bool:
        try:
            with open(CACHE_FILE, 'w') as f:
                json.dump({
                    "locations": self._cache,
                    "last_refresh": self._last_refresh.isoformat() if self._last_refresh else None
                }, f, indent=2)
            logger.info(f"Saved {len(self._cache)} drone locations to cache")
            return True
        except Exception as e:
            logger.error(f"Failed to save cache: {e}")
            return False
    
    def refresh(self, force: bool = False) -> bool:
        if not force and self._last_refresh:
            age = (datetime.now() - self._last_refresh).total_seconds()
            if age < CACHE_REFRESH_INTERVAL:
                logger.info(f"Cache is recent ({age:.0f}s old), skipping refresh")
                return True
        
        logger.info("Refreshing drone location cache...")
        
        with self._lock:
            self._last_refresh = datetime.now()
            self._save_cache()
        
        return True
    
    def set_drone_location(self, drone_num: str, location: str, program: str) -> None:
        drone_num = drone_num.zfill(3)
        with self._lock:
            self._cache[drone_num] = {
                "location": location,
                "program": program,
            }
            self._save_cache()
    
    def get_locations(self) -> Dict[str, Dict[str, Any]]:
        with self._lock:
            return self._cache.copy()
    
    def get_location(self, drone_num: str) -> Optional[Dict[str, Any]]:
        drone_num = drone_num.zfill(3)
        with self._lock:
            return self._cache.get(drone_num)
    
    def get_drones_by_program(self, program: str) -> list:
        with self._lock:
            return [
                drone_num for drone_num, info in self._cache.items()
                if info.get("program") == program
            ]
    
    def get_cache_status(self) -> Dict[str, Any]:
        with self._lock:
            programs = {}
            for info in self._cache.values():
                prog = info.get("program") or "unknown"
                programs[prog] = programs.get(prog, 0) + 1
            
            return {
                "total_drones": len(self._cache),
                "by_program": programs,
                "last_refresh": self._last_refresh.isoformat() if self._last_refresh else None,
                "cache_age_seconds": (datetime.now() - self._last_refresh).total_seconds() if self._last_refresh else None
            }
    
    def start_background_refresh(self):
        if self._running:
            return
        
        self._running = True
        self._refresh_thread = threading.Thread(target=self._background_refresh_loop, daemon=True)
        self._refresh_thread.start()
        logger.info("Started background cache refresh thread")
    
    def stop_background_refresh(self):
        self._running = False
        if self._refresh_thread:
            self._refresh_thread.join(timeout=5)
        logger.info("Stopped background cache refresh thread")
    
    def _background_refresh_loop(self):
        time.sleep(5)
        self.refresh()
        
        while self._running:
            for _ in range(CACHE_REFRESH_INTERVAL // 60):
                if not self._running:
                    break
                time.sleep(60)
            
            if self._running:
                self.refresh()


_cache_instance: Optional[DroneLocationCache] = None


def get_drone_location_cache() -> DroneLocationCache:
    global _cache_instance
    if _cache_instance is None:
        _cache_instance = DroneLocationCache()
        _cache_instance.start_background_refresh()
    return _cache_instance

