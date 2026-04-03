import pytest
import os
from unittest.mock import MagicMock, patch
from am_llm_local.engine import am_llm_localEngine

def test_list_models(tmp_path):
    # Setup dummy models dir
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    (models_dir / "test1.gguf").write_text("dummy")
    (models_dir / "test2.gguf").write_text("dummy")
    
    # Need to trick the engine's path logic
    # We'll mock Path inside engine if possible, or just initialize manually
    engine = am_llm_localEngine()
    # Override for test
    engine.models_dir = models_dir
    
    available = engine.list_available_models()
    assert len(available) == 2
    assert "test1.gguf" in available
    assert "test2.gguf" in available

def test_switch_model(tmp_path):
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    (models_dir / "test1.gguf").write_text("dummy")
    (models_dir / "test2.gguf").write_text("dummy")
    
    engine = am_llm_localEngine()
    engine.models_dir = models_dir
    engine.current_model_path = str(models_dir / "test1.gguf")
    engine._model = MagicMock() # Simulate loaded model
    
    success, msg = engine.switch_model("test2.gguf")
    assert success is True
    assert engine._model is None # Should be cleared
    assert os.path.basename(engine.current_model_path) == "test2.gguf"

@patch("am_llm_local.engine.Llama")
def test_lazy_loading(mock_llama):
    mock_instance = MagicMock()
    mock_llama.return_value = mock_instance
    
    engine = am_llm_localEngine(model_path="/tmp/fake.gguf")
    
    # Mock existence of file
    with patch("os.path.exists", return_value=True):
        # First call to .model should trigger Llama init
        m = engine.model
        mock_llama.assert_called_once()
        assert m == mock_instance
