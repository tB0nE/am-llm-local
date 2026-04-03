import os
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Optional, List
from .engine import am_llm_localEngine

app = FastAPI(title="Local LLM Service")

class GenerationRequest(BaseModel):
    prompt: str
    max_tokens: Optional[int] = 512
    temperature: Optional[float] = 0.7
    stop: Optional[List[str]] = None
    json_mode: Optional[bool] = False

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/generate")
async def generate(request: GenerationRequest):
    engine = am_llm_localEngine()
    
    if request.json_mode:
        result = engine.generate_json(
            prompt=request.prompt,
            max_tokens=request.max_tokens,
            temperature=request.temperature,
            stop=request.stop
        )
    else:
        result = engine.generate(
            prompt=request.prompt,
            max_tokens=request.max_tokens,
            temperature=request.temperature,
            stop=request.stop
        )
        
    if "error" in result and not ("content" in result and result["error"] == "JSON parse error"):
        raise HTTPException(status_code=500, detail=result["error"])
        
    return result

if __name__ == "__main__":
    import uvicorn
    port = int(os.getenv("LOCAL_LLM_SERVICE_PORT", "8002"))
    uvicorn.run(app, host="0.0.0.0", port=port)
