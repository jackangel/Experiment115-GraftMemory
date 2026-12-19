@echo off
setlocal
cd /d "%~dp0"

set CUDA_VISIBLE_DEVICES=0,1
if not defined PYTHON_EXE set PYTHON_EXE=python
if not defined GGUF_PATH set GGUF_PATH=models\MiniCPM5-15B-A2.5B-Q4_K_M.gguf

echo [*] Launching Shelf-Grafted MiniCPM5-15B-A2.5B server on http://127.0.0.1:8000 ...
"%PYTHON_EXE%" -u shelf_graft_minicpm5\serve_cpp.py ^
  --gguf_path "%GGUF_PATH%" ^
  --shelf_bank checkpoints_minicpm5\shelf_bank.pt ^
  --reasoning_bank checkpoints_minicpm5\reasoning_bank.pt ^
  --adapters checkpoints_minicpm5\best_adapters.pt ^
  --self_weights checkpoints_minicpm5\self_modified_weights.pt ^
  --served_model_name "openbmb/MiniCPM5-15B-A2.5B" ^
  --max_active_tokens 131072 ^
  --kv_type q8_0 ^
  --tensor_split 0.62,0.38 ^
  --device cpu ^
  --max_shelves 131072 ^
  --max_kv_ram_mb 16384 ^
  --kv_paging_mode kv ^
  --kv_recall_band 4096 ^
  --kv_backing_dir checkpoints_minicpm5\kv_cache_backing ^
  --kv_block_routing ^
  --kv_block_top_k 64 ^
  --shelf_key_quant int8 ^
  --shelf_token_dtype int32 ^
  --auto_consolidate ^
  --no-skip_thinking ^
  --host 127.0.0.1 ^
  --port 8000

if errorlevel 1 (
    echo [!] Server exited with error code %errorlevel%.
    pause
)
endlocal