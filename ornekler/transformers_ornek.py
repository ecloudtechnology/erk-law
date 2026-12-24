"""Erk Law ile tek soru (transformers).

Gereksinim: pip install -U "transformers>=5.13" torch accelerate
Erişim: https://huggingface.co/ecloudtech/Erk-Law sayfasındaki üç onay kutusunu işaretleyin, sonra `hf auth login`.
Donanım: bf16 ağırlık 53,8 GB; tek bir 80 GB GPU önerilir. Daha küçük donanım için ornekler/llama_cpp.sh.
"""
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# Önerilen sistem istemi; kullanmak istemezseniz SISTEM_ISTEMI = "" yapın.
SISTEM_ISTEMI = Path(__file__).with_name("sistem_istemi.txt").read_text(encoding="utf-8").strip()

model_id = "ecloudtech/Erk-Law"
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, device_map="auto")

messages = [{"role": "user", "content": "Anlaşmalı boşanmanın şartları nelerdir?"}]
if SISTEM_ISTEMI:  # kimlik bilgisinin doğru verilmesi gereken uygulamalar için
    messages.insert(0, {"role": "system", "content": SISTEM_ISTEMI})
inputs = tokenizer.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt", return_dict=True).to(model.device)
out = model.generate(**inputs, max_new_tokens=512)  # örnekleme ayarları generation_config.json'dan gelir
print(tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True))
