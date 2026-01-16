# app.py
from fastapi import FastAPI
from pydantic import BaseModel
from llama_cpp import Llama

app = FastAPI()

MODEL_PATH = "/media/server/be3a703c-2cfd-4e6e-adda-e6bd3c1aeee1/kashyap/unsloth/gpt-oss-finetuned.gguf"

llm = Llama(model_path=MODEL_PATH, n_threads=8, n_ctx=16384)  # load once

class PromptRequest(BaseModel):
    prompt: str
    max_tokens: int = 256

@app.post("/generate")
def generate_text(req: PromptRequest):
    """
    Generate text from the loaded llama model.
    """
    try:
        output = llm(
            req.prompt,
            max_tokens=req.max_tokens,
            stop=["\n"]
        )
        return {"prompt": req.prompt, "response": output["choices"][0]["text"]}
    except Exception as e:
        return {"error": str(e)}
