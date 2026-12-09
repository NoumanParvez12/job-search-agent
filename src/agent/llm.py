import hashlib
import os
import time
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()


class BudgetExceeded(RuntimeError):
  pass

class LLMClient:
  """OpenAI-compatible chat client with a hard call cap and an on-disk chache."""

  def __init__(self, max_calls=3, cache_dir="data/llm_cache", model=None, base_url=None, api_key=None, retries=2):
    self.model = model or os.environ.get("LLM_MODEL")
    if not self.model:
      raise RuntimeError("Set LLM_MODEL (and LLM_BASE_URL, LLM_API_KEY)")
    self.base_url = base_url or os.environ.get("LLM_BASE_URL")
    self.api_key = api_key or os.environ.get("LLM_API_KEY")
    self.max_calls, self.retries = max_calls, retries
    self.calls = 0
    self.cache_hits = 0
    self.cache_dir = Path(cache_dir)
    self.cache_dir.mkdir(parents=True, exist_ok=True)
    self._client = None


  def _path(self, system, user):
    key = hashlib.sha256(f"{self.model}\n{system}\n{user}".encode()).hexdigest()[:32]
    return self.cache_dir / f"{key}.json"

  def _call_api(self, system, user) -> str:
    if self._client is None:
      from openai import OpenAI
      self._client = OpenAI(base_url=self.base_url, api_key=self.api_key)
    resp = self._client.chat.completions.create(
      model=self.model,
      messages=[{"role": "system", "content": system}, {"role": "user", "content": user},],
      temperature=0,
      response_format={"type": "json_object"},   # remove this line if your provider rejects it
        )
    return resp.choices[0].message.content or ""


  def complete_json(self, system: str, user: str) -> str:
    path = self._path(system, user)
    if path.exists():
        self.cache_hits += 1
        return path.read_text(encoding="utf-8")
    last = None
    for attempt in range(self.retries + 1):
        if self.calls >= self.max_calls:                 # every attempt counts against the cap
            raise BudgetExceeded(f"LLM call cap of {self.max_calls} reached")
        self.calls += 1
        try:
            text = self._call_api(system, user)
            path.write_text(text, encoding="utf-8")
            return text
        except Exception as e:  # noqa: BLE001  deliberate: provider errors must not crash the run
            last = e
            if getattr(e, "status_code", None) in (400, 401, 403, 404):
                raise                                    # retrying cannot fix these
            if "per day" in str(e) or "(TPD)" in str(e):
                raise                                    # a daily quota will not clear in seconds
            if attempt < self.retries:
                time.sleep(15 * (attempt + 1))
    raise last