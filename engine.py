import os
import json
import glob
from llama_cpp import Llama
from dotenv import load_dotenv
from pathlib import Path

# Load env in case this is run as a standalone script or module
load_dotenv()

class am_llm_localEngine:
    def __init__(self, model_path=None, n_gpu_layers=None, n_ctx=None, n_batch=None):
        # Default model logic
        self.default_model_path = model_path or os.getenv("LOCAL_MODEL_PATH")
        self.models_dir = Path(__file__).parent.parent / "models"
        self.models_dir.mkdir(exist_ok=True)
        
        # If no path provided, try to find the first GGUF in models/
        if not self.default_model_path:
            available = self.list_available_models()
            if available:
                self.default_model_path = str(self.models_dir / available[0])
        
        self.current_model_path = self.default_model_path
        self.n_gpu_layers = n_gpu_layers if n_gpu_layers is not None else int(os.getenv("LOCAL_N_GPU_LAYERS", "-1"))
        self.n_ctx = n_ctx or int(os.getenv("LOCAL_N_CTX", "16384"))
        self.n_batch = n_batch or int(os.getenv("LOCAL_N_BATCH", "512"))
        self._model = None

    def list_available_models(self):
        """Returns a list of .gguf files in the models directory."""
        files = glob.glob(str(self.models_dir / "*.gguf"))
        return [os.path.basename(f) for f in files]

    @property
    def model(self):
        if self._model is None:
            if not self.current_model_path or not os.path.exists(self.current_model_path):
                print(f"Error: Local model not found at {self.current_model_path}")
                return None
            
            try:
                print(f"\033[93m[LOCAL] Loading model: {os.path.basename(self.current_model_path)}\033[0m")
                self._model = Llama(
                    model_path=self.current_model_path,
                    n_gpu_layers=self.n_gpu_layers,
                    n_ctx=self.n_ctx,
                    n_batch=self.n_batch,
                    use_mmap=True,
                    use_mlock=True,
                    flash_attn=True,
                    verbose=False
                )
            except Exception as e:
                print(f"Error loading local model (flash_attn=True): {str(e)}")
                try:
                    self._model = Llama(
                        model_path=self.current_model_path,
                        n_gpu_layers=self.n_gpu_layers,
                        n_ctx=self.n_ctx,
                        n_batch=self.n_batch,
                        flash_attn=False,
                        verbose=False
                    )
                except Exception as e2:
                    print(f"Critical error loading local model: {str(e2)}")
                    return None
        return self._model

    def switch_model(self, model_filename):
        """Unloads current model and loads a new one from the models directory."""
        new_path = str(self.models_dir / model_filename)
        if not os.path.exists(new_path):
            return False, f"Model {model_filename} not found."
        
        if self.current_model_path == new_path and self._model is not None:
            return True, "Model already loaded."
            
        print(f"\033[91m[LOCAL] Unloading current model...\033[0m")
        self._model = None # Release old model
        self.current_model_path = new_path
        # Model will lazy load on next generate call
        return True, f"Switched to {model_filename}"

    def generate(self, prompt: str, max_tokens: int = 512, temperature: float = 0.7, stop: list = None) -> dict:
        import time
        model = self.model
        if not model: return {"error": "Local model not loaded."}
        
        def log_to_file(msg):
            # Ensure we write to the root AgenticMaster folder
            log_path = Path(__file__).parent.parent / "am_llm_local.log"
            with open(log_path, "a") as f:
                f.write(f"{msg}\n")

        try:
            log_to_file("\n" + "="*50)
            log_to_file(f"📥 [LOCAL ENGINE] RECEIVED REQUEST")
            log_to_file(f"📝 [PROMPT START]\n{prompt}\n[PROMPT END]")
            log_to_file("="*50)
            
            start_time = time.time()
            log_to_file(f"⚙️ [LOCAL] Thinking... (max_tokens={max_tokens})")
            
            default_stop = ["\n\n", "User:", "###", "</s>"]
            response = model(
                prompt,
                max_tokens=max_tokens,
                temperature=temperature,
                stop=stop or default_stop,
                echo=False
            )
            
            duration = time.time() - start_time
            content = response["choices"][0]["text"].strip()
            
            log_to_file(f"✅ [LOCAL] Generation Complete in {duration:.2f}s")
            log_to_file(f"📤 [RESPONSE]: {content[:500]}...")
            log_to_file("="*50 + "\n")
            
            return {"content": content}
        except Exception as e:
            log_to_file(f"❌ [LOCAL ERROR]: {e}")
            return {"error": f"Local LLM Generation Error: {str(e)}"}

    def generate_json(self, prompt: str, **kwargs) -> dict:
        # Mistral-style instruction without the duplicate <s>
        formatted_prompt = f"[INST] {prompt} \nOutput ONLY valid JSON. [/INST]"
        result = self.generate(formatted_prompt, **kwargs)
        if "content" in result:
            content = result["content"]
            try:
                # 1. Try direct parse
                return json.loads(content)
            except json.JSONDecodeError:
                try:
                    # 2. Try extracting from markdown blocks
                    if "```json" in content:
                        json_str = content.split("```json")[1].split("```")[0].strip()
                        return json.loads(json_str)
                    elif "```" in content:
                        json_str = content.split("```")[1].split("```")[0].strip()
                        return json.loads(json_str)
                    
                    # 3. Try finding the first '{' and last '}'
                    start_idx = content.find('{')
                    end_idx = content.rfind('}')
                    if start_idx != -1 and end_idx != -1:
                        json_str = content[start_idx:end_idx+1]
                        return json.loads(json_str)
                except Exception:
                    pass
                
                # If all parsing fails, return the content with an error for the agent to handle
                return {"content": result["content"], "error": "JSON parse error - output was not valid JSON"}
        return result

# Singleton instance
_default_engine = None
def get_engine():
    global _default_engine
    if _default_engine is None:
        _default_engine = am_llm_localEngine()
    return _default_engine

def generate(prompt: str, **kwargs) -> dict:
    return get_engine().generate(prompt, **kwargs)

def generate_json(prompt: str, **kwargs) -> dict:
    return get_engine().generate_json(prompt, **kwargs)

def list_models():
    return get_engine().list_available_models()

def switch_model(model_name):
    return get_engine().switch_model(model_name)
