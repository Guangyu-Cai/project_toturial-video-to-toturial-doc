import hashlib
import json
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Optional

from utils.logger import setup_logger


class PipelineStep(ABC):
    def __init__(self, cache_dir: Optional[Path] = None):
        self.cache_dir = cache_dir or Path("output/.cache")

    @abstractmethod
    def run(self, input_data: Any) -> Any: ...

    @abstractmethod
    def cache_key(self, input_data: Any) -> str: ...

    def execute(self, input_data: Any) -> Any:
        key = self.cache_key(input_data)
        cache_path = self.cache_dir / self.__class__.__name__ / f"{key}.json"

        if cache_path.exists():
            self.log().info(f"从缓存恢复: {self.__class__.__name__}")
            return self._load_cache(cache_path)

        result = self.run(input_data)
        self._save_cache(cache_path, result)
        return result

    def log(self):
        return setup_logger(self.__class__.__name__)

    def _load_cache(self, path: Path) -> Any:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)

    def _save_cache(self, path: Path, data: Any) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    @staticmethod
    def _hash_input(input_data: Any) -> str:
        raw = json.dumps(input_data, sort_keys=True, ensure_ascii=False)
        return hashlib.md5(raw.encode()).hexdigest()[:12]
