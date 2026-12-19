@echo off
setlocal
cd /d "%~dp0"

set CUDA_VISIBLE_DEVICES=0,1
if not defined PYTHON_EXE set PYTHON_EXE=python
if not defined GGUF_PATH set GGUF_PATH=models\Qwen4-35B-A3B-GSQ-RCO-Q3_K_XXS-00001-of-00002.gguf

echo [*] Launching Shelf-Grafted Qwen4-35B-A3B-GSQ-RCO (no-thinking) server on http://127.0.0.1:8000 ...
"%PYTHON_EXE%" -u shelf_graft_minicpm5\serve_cpp.py ^
  --gguf_path "%GGUF_PATH%" ^
  --shelf_bank checkpoints_qwen4\shelf_bank.pt ^
  --reasoning_bank checkpoints_qwen4\reasoning_bank.pt ^
  --adapters checkpoints_qwen4\best_adapters.pt ^
  --self_weights checkpoints_qwen4\self_modified_weights.pt ^
  --served_model_name "ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO" ^
  --chat_format auto ^
  --max_active_tokens 131072 ^
  --kv_type q8_0 ^
  --tensor_split 0.62,0.38 ^
  --device cpu ^
  --max_shelves 131072 ^
  --max_kv_ram_mb 16384 ^
  --kv_paging_mode kv ^
  --kv_recall_band 4096 ^
  --kv_backing_dir checkpoints_qwen4\kv_cache_backing ^
  --kv_block_routing ^
  --kv_block_top_k 64 ^
  --shelf_key_quant int8 ^
  --shelf_token_dtype int32 ^
  --auto_consolidate ^
  --thinking_level off ^
  --host 127.0.0.1 ^
  --port 8000

if errorlevel 1 (
    echo [!] Server exited with error code %errorlevel%.
    pause
)
endlocal
