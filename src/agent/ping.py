import traceback

from src.agent.llm import LLMClient

llm = LLMClient(max_calls=1)
print("model:", llm.model)
print("base_url:", llm.base_url)
print("api key set:", bool(llm.api_key))
try:
    print(llm._call_api('Reply with a JSON object like {"ok": true}', "ping"))
except Exception:  # noqa: BLE001  deliberate: the traceback is the output
    traceback.print_exc()