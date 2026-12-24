#!/usr/bin/env bash
# Erk Law GGUF ile llama.cpp (465e49b ya da sonrası).
# Erişim: https://huggingface.co/ecloudtech/Erk-Law-GGUF sayfasındaki üç onay kutusunu işaretleyin.
# Q4_K_M (16,55 GB) 24 GB belleğe sahip tek bir ekran kartına sığar.
set -euo pipefail

hf auth login
hf download ecloudtech/Erk-Law-GGUF Erk-Law-Q4_K_M.gguf --local-dir .

# sohbet
llama-cli -m Erk-Law-Q4_K_M.gguf --jinja

# OpenAI uyumlu sunucu
llama-server -m Erk-Law-Q4_K_M.gguf --jinja -c 8192 --port 8080

# Sunucuya örnek istek (önerilen sistem istemiyle):
# curl http://localhost:8080/v1/chat/completions -H "Content-Type: application/json" -d '{
#   "messages": [
#     {"role": "system", "content": "<ornekler/sistem_istemi.txt içeriği>"},
#     {"role": "user", "content": "Kira sözleşmesinde tahliye taahhüdünün geçerlilik şartları nelerdir?"}
#   ]
# }'
