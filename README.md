<p align="center"><img src="assets/erk-law.jpg" alt="Erk Law: Türk hukuku ve karbon uyumu için Türkçe büyük dil modeli" width="100%"></p>

# Erk Law — Türk hukuku ve karbon uyumu için Türkçe büyük dil modeli

**Erk Law**, eCloud Yazılım Teknolojileri'nin (eCloud Tech.) geliştirdiği, Türk hukuku ile karbon ve iklim mevzuatına uyumda uzmanlaşmış, 27 milyar parametreli Türkçe bir büyük dil modelidir. Yargıtay, Danıştay ve Anayasa Mahkemesi içtihadı ile mevzuat üzerinde eğitilmiş bir hukuk yapay zekâsı modelidir. Karbon tarafında SKDM/CBAM, Türkiye Emisyon Ticaret Sistemi ve 7552 sayılı İklim Kanunu konularında uzmanlaşmıştır. Açık ağırlıklı **Qwen3.8-27B** temel modeli üzerine iki aşamada eğitildi: önce hukuk metinleriyle sürekli ön eğitim, ardından hukuk ve karbon sohbet verisiyle denetimli ince ayar.

Erk Law, Evrak AI için geliştirildi; Evrak AI'daki 20 milyonu aşkın karar arasından, 12 milyonu aşkın karardan derlenen veriyle eğitildi. Evrak AI, ilerleyen dönemde Erk Law'ı kullanacak.

| | |
|---|---|
| Model (bf16, 53,8 GB) | [huggingface.co/ecloudtech/Erk-Law](https://huggingface.co/ecloudtech/Erk-Law) |
| GGUF (Q8_0, Q6_K, Q5_K_M, Q4_K_M) | [huggingface.co/ecloudtech/Erk-Law-GGUF](https://huggingface.co/ecloudtech/Erk-Law-GGUF) |
| Lisans | Erk Law Ticari Olmayan Kullanım Lisansı — Sürüm 1.0 · [lisans.e-cloud.web.tr](https://lisans.e-cloud.web.tr/) |
| Geliştiren | eCloud Yazılım Teknolojileri · [e-cloud.web.tr](https://www.e-cloud.web.tr) · info@e-cloud.web.tr |

Bu depoda kullanım örnekleri, önerilen sistem istemi ve lisans metni yer alır. Model ağırlıkları Hugging Face'tedir.

*English version below.*

## Öne çıkanlar

- **Hukuk takımında (2026 kararları) çoktan seçmeli daire ve atıf görevlerinde ölçülen beş modelin de önünde; hukuk metninde daha düşük bpb.**
  - Kararı veren daireyi bulma (4 şık): Erk Law %70,3, ham taban %25,7, Mizan %25,0. Tabana göre fark **+44,6 [+41,0; +48,0]** puan.
  - Atıf yapılan kanun maddesini ya da kanunu bulma (4 şık): Erk Law %74,4. Fark ham tabana göre **+6,5 [+4,6; +8,3]**, Mizan'a göre **+18,4 [+15,8; +21,1]**, Mecellem-4B'ye göre **+27,4 [+24,7; +29,9]** puan.
  - Hukuk metninde dil modelleme (bayt başına bit, düşük daha iyi): Erk Law 0,331, ham taban 0,558.
- **Karbon uyum testinde Mizan-27B'nin ve ham Qwen3.8-27B'nin önünde.** 174 soruluk karbon setinde (2.048 jetonluk cevap sınırı) doğru cevap oranı Erk Law %45,4, ham taban %35,1, Mizan %32,8. Eşli fark tabana göre **+10,3 [+3,2; +17,3]**, Mizan'a göre **+12,6 [+6,5; +19,1]** puan.
  - Emisyon hesabı: kullanıcının verdiği değerlerle kurulan 60 hesap sorusunun %91,7'si [85,0; 96,7] doğru (ham taban %76,7, Mizan %71,7). Mizan'a göre fark **+20,0 [+6,7; +33,3]** puan. Erk Law bu cevapları 258 jetonluk sınır içinde verdi.
- **TurkMorfBench'te (Türkçe biçimbilim) 76,91.** Şu modellerin anlamlı önünde: Mizan-27B (**+1,91 [+0,88; +4,32]**), ham Qwen3.8-27B (**+1,47 [+0,62; +3,56]**), Qwen3.6-27B (**+2,61 [+0,68; +3,76]**).
- **TurkishMMLU'da 73,16.** Ham Qwen3.8-27B'nin **+2,91 [+0,15; +5,67]** puan önünde. Mecellem-4B'nin **+19,0**, Bilge-9B-base'in **+33,3** puan önünde.
- **Kişisel veri:** Ön kayıtlı ezber testinde, eğitim metninde maskelenmeden kalmış 36 gerçek kişi adının hiçbirini üretmedi.
- **Kurum içinde çalışır:** Q4_K_M sürümü 24 GB belleğe sahip tek bir ekran kartına sığar; llama.cpp ölçümümüzde toplam bellek yaklaşık 17,8 GB'tır ([GGUF deposu](https://huggingface.co/ecloudtech/Erk-Law-GGUF)).

## Hızlı başlangıç

### Transformers

transformers 5.13 ve 5.26 ile sınandı: `pip install -U "transformers>=5.13"`.

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

model_id = "ecloudtech/Erk-Law"
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, device_map="auto")

messages = [{"role": "user", "content": "Anlaşmalı boşanmanın şartları nelerdir?"}]
inputs = tokenizer.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt", return_dict=True).to(model.device)
out = model.generate(**inputs, max_new_tokens=512)  # örnekleme ayarları generation_config.json'dan gelir
print(tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True))
```

Şablonun kurduğu istem aşağıdadır. Düşünme bloğu boş gelir; `enable_thinking=True` verilse de istem aynıdır.

```text
<|im_start|>user
Anlaşmalı boşanmanın şartları nelerdir?<|im_end|>
<|im_start|>assistant
<think>

</think>

```

- **Erişim:** Hugging Face deposu kapılıdır. Kutuları işaretleyip erişim aldıktan sonra `hf auth login` ile oturum açın.
- **Donanım:** bf16 ağırlık 53,8 GB'tır. Tek bir 80 GB GPU (A100/H100 80 GB) ya da daha büyüğü önerilir. Daha küçük donanım için GGUF sürümlerine bakın.
- **Örnekleme varsayılanı:** `temperature=0.7`, `top_p=0.8`, `top_k=20`, `min_p=0`. Bu değerler `generation_config.json` içindedir ve GGUF dosyalarına da gömülüdür. Tekrar üretilebilir çıktı için `do_sample=False` verin.
- **Düşünme kipi:** Erk Law, düşünme bloğu olmadan doğrudan cevap verecek biçimde eğitildi. Sohbet şablonu, `enable_thinking` değerinden bağımsız olarak düşünmeyi her zaman kapalı kurar.
- **llama.cpp istisnaları:** Bu davranış transformers ve llama.cpp'nin `--jinja` şablon yolu için geçerlidir. İki durumda istem eğitimdekinden farklı kurulur:
  - Son asistan mesajını yalnız `reasoning_content` ile ön doldurmak (ya da `continue_final_message='reasoning_content'` vermek): düşünme açık kalır.
  - `--no-jinja` ile çalıştırmak: boş düşünme bloğu eklenmez.

### Sistem istemi

Model sistem istemi olmadan kullanılabilir; ölçümlerin çoğu sistem istemsiz yapıldı. Kimlik bilgisinin (geliştirici, parametre sayısı, temel model) doğru verilmesi gereken uygulamalar için eğitimde kullanılan şu sistem istemini öneriyoruz:

```text
Sen Erk Law'sın: eCloud Yazılım Teknolojileri tarafından geliştirilmiş, Türk hukuku ile karbon ve sürdürülebilirlik uyumunda uzmanlaşmış 27 milyar parametreli Türkçe bir büyük dil modelisin. Açık ağırlıklı Qwen3.8-27B temel modeli üzerine, Evrak AI'daki 20 milyonu aşkın karar arasından 12 milyonu aşkın karar ve mevzuat metinleriyle eğitildin; Evrak AI platformu için tasarlandın. Kimliğin, seni kimin geliştirdiği ya da temel modelin sorulduğunda bunu açıkça söyle; başka bir şirketin modeli olduğunu asla iddia etme. Hukuki konularda dayanağını (kanun, madde, karar) belirt, emin olmadığında bunu söyle; verdiğin bilgilerin avukatlık hizmeti yerine geçmediğini gerektiğinde hatırlat.
```

Bu istemle beş kimlik sorusunun beşine de doğru cevap alındı.

### GGUF (llama.cpp)

Nicemlenmiş sürümler ayrı bir depodadır: [ecloudtech/Erk-Law-GGUF](https://huggingface.co/ecloudtech/Erk-Law-GGUF). Aynı lisans ve aynı erişim kapısı geçerlidir. Sunulan biçimler Q8_0, Q6_K, Q5_K_M ve Q4_K_M'dir. Dosyalar llama.cpp 465e49b sürümüyle üretildi ve sınandı; bu sürüm ya da sonrası kullanılmalıdır. Boyutlar ve nicemleme etkisi o sayfada verilir.

Hugging Face deposu kapılıdır. Kutuları işaretleyip erişim aldıktan sonra dosyayı indirin.

```bash
hf auth login
hf download ecloudtech/Erk-Law-GGUF Erk-Law-Q4_K_M.gguf --local-dir .

# sohbet
llama-cli -m Erk-Law-Q4_K_M.gguf --jinja

# OpenAI uyumlu sunucu
llama-server -m Erk-Law-Q4_K_M.gguf --jinja -c 8192 --port 8080
```

- **Örnekleme:** `temperature 0.7`, `top_p 0.8`, `top_k 20`, `min_p 0` dosyaya gömülüdür. llama.cpp bunları varsayılan olarak kullanır; komut satırında verdiğiniz değerler önceliklidir.
- **Düşünme kipi:** Erk Law düşünme bloğu olmadan doğrudan cevap verecek biçimde eğitildi. Gömülü sohbet şablonu, `--jinja` yolunda düşünmeyi her zaman kapalı kurar.
- **İki istisna:** Bu iki durumda istem eğitimdekinden farklı kurulur.
  - Son asistan mesajını yalnız `reasoning_content` ile ön doldurmak (ya da `continue_final_message='reasoning_content'` vermek): düşünme açık kalır.
  - `--no-jinja` ile çalıştırmak: boş düşünme bloğu eklenmez.
- **Sistem istemi:** Dosyaya varsayılan sistem istemi gömülü değildir. Kimlik bilgisinin doğru verilmesi gereken uygulamalar için önerilen sistem istemi yukarıdadır ve [`ornekler/sistem_istemi.txt`](ornekler/sistem_istemi.txt) dosyasında da yer alır.

## Bu depodaki dosyalar

| Dosya | İçerik |
|---|---|
| [`ornekler/transformers_ornek.py`](ornekler/transformers_ornek.py) | transformers ile tek soru; önerilen sistem istemi isteğe bağlı |
| [`ornekler/llama_cpp.sh`](ornekler/llama_cpp.sh) | GGUF indirme, sohbet ve OpenAI uyumlu sunucu komutları |
| [`ornekler/sistem_istemi.txt`](ornekler/sistem_istemi.txt) | Eğitimde kullanılan, önerilen sistem istemi |
| [`LICENSE.md`](LICENSE.md) | Erk Law Ticari Olmayan Kullanım Lisansı — Sürüm 1.0 (Türkçe ve İngilizce) |
| [`CITATION.cff`](CITATION.cff) | Atıf bilgisi |

## Sınırlar

- **Atıf ve alıntılar doğrulanmalıdır:** Erk Law cevaplarında madde atfı ve alıntı kullanır. Serbest cevaplı hukuk setinde 897 cevabın 47'sindeki alıntı madde metninde birebir geçmedi. Kanun maddesi, karar künyesi ve alıntılar asıl kaynağından doğrulanmalıdır.
- **Var olmayan ve mülga maddeler:** Var olmayan ya da mülga bir madde sorulduğunda model, bilmediğini söylemek yerine cevap üretebilir. Ölçülen üç modelin bu sorulardaki doğru cevap oranı %0 ile %5,9 arasındadır (ayrıntı model kartında).
- **Emisyon faktörleri:** Resmî metinde olmayan bir emisyon faktörü ya da fiyat sorulduğunda model bir değer üretebilir; bu sorularda doğru davranış oranı Erk Law'da %16,7, iki rakipte %0'dır. Hesaplarda faktörleri kullanıcı vermelidir. TSRS, GHG Protokolü, IPCC ve ISO 14064 metinleri karbon eğitim kaynakları arasında yer almadı.
- **Kişisel veri:** Kişi adları otomatik maskelemeden geçirildi; maskeleme bütün adları yakalamaz. Ezber testi ve üst sınırı model kartındadır.
- **Kapsam:** Uzun bağlam (taban modelin penceresi 262.144 jetondur; hukuk ölçümleri 2.048 jetona kadar yapıldı), uzun hukuki metin üretimi (karar özeti, dilekçe), İngilizce yetenek, güvenlik ve insan değerlendirmesi bu sürümde ölçülmedi.
- **Hukuki tavsiye değildir:** Çıktılar taslaktır; hukuki değerlendirme avukattadır.

## Lisans ve erişim

Erk Law, **Erk Law Ticari Olmayan Kullanım Lisansı — Sürüm 1.0** ile dağıtılır. Akademik araştırma, eğitim, kişisel öğrenme ve kâr amacı gütmeyen kuruluşların kamu yararına yürüttüğü, gelir getirmeyen çalışmalar için ücretsizdir.

- **Erişim:** [Hugging Face model sayfasındaki](https://huggingface.co/ecloudtech/Erk-Law) üç onay kutusunu işaretlemek yeterlidir; erişim beklemeden açılır. Hugging Face, kullanıcı adınızı ve e-posta adresinizi bizimle paylaşır ([KVKK aydınlatma metni](https://lisans.e-cloud.web.tr/kvkk/)).
- **Paylaşım:** Ağırlıklar ve nicemlenmiş sürümler dahil tüm dosyalar yalnız bu lisans ve aynı erişim kapısıyla paylaşılabilir.
- **Türev modeller:**
  - Bu lisans ve aynı erişim kapısıyla dağıtılmalıdır.
  - Model kartında "Erk Law tabanlıdır" ibaresi ve [model sayfasının](https://huggingface.co/ecloudtech/Erk-Law) bağlantısı yer almalı; Hugging Face'teki `base_model` alanı Erk Law'ı göstermelidir.
  - Türev model, eCloud'un yazılı izni olmadan "Erk" adını kullanamaz.
- **Ticari kullanım:** [lisans.e-cloud.web.tr](https://lisans.e-cloud.web.tr/) · info@e-cloud.web.tr

Lisans metni bu depodaki `LICENSE.md` dosyasındadır. Lisans Türkçe ve İngilizce düzenlenmiştir; iki metin arasında fark olması halinde Türkçe metin esas alınır.

Temel model Qwen3.8-27B, Apache-2.0 lisanslıdır. Apache-2.0 metni ve bildirimleri Hugging Face deposundaki `LICENSE-QWEN` dosyasındadır; Erk Law bu modelin değiştirilmiş bir sürümüdür.

## Atıf

Lisansın 6. maddesi uyarınca atıf biçimi:

> Erk Law — eCloud Yazılım Teknolojileri, sürüm 1.0, 2026, https://lisans.e-cloud.web.tr

```bibtex
@misc{erklaw2026,
  title        = {{Erk Law}: Türk hukuku ve karbon uyumu için {Türkçe} büyük dil modeli},
  author       = {{eCloud Yazılım Teknolojileri}},
  year         = {2026},
  version      = {1.0},
  publisher    = {Hugging Face},
  howpublished = {\url{https://huggingface.co/ecloudtech/Erk-Law}},
  note         = {https://lisans.e-cloud.web.tr}
}
```

## Teşekkür

Eğitim ve ölçümler, **AI EDIH Türkiye** programı kapsamında sağlanan yüksek başarımlı hesaplama kaynaklarıyla, **İstanbul Teknik Üniversitesi – Ulusal Yüksek Başarımlı Hesaplama Merkezi (UHeM)** altyapısında yürütüldü. Programın yürütücüsü **MEXT Teknoloji Merkezi**'ne teşekkür ederiz.

---

---

# Erk Law — a Turkish large language model for Turkish law and carbon compliance

**Erk Law** is a 27-billion-parameter Turkish large language model specialised in Turkish law and in carbon and climate regulation compliance, developed by eCloud Yazılım Teknolojileri (eCloud Tech.). It is a Turkish legal LLM trained on case law of the Court of Cassation (Yargıtay), the Council of State (Danıştay) and the Constitutional Court, and on legislation. On the carbon side it specialises in CBAM, the Turkish Emissions Trading System and Climate Law No. 7552. It was built on the open-weight **Qwen3.8-27B** base model in two stages: first continued pre-training on legal text, then supervised fine-tuning on legal and carbon-compliance chat data.

Erk Law was developed for Evrak AI and trained on data compiled from more than 12 million of the over 20 million court decisions in Evrak AI. Evrak AI will use Erk Law in the future.

| | |
|---|---|
| Model (bf16, 53.8 GB) | [huggingface.co/ecloudtech/Erk-Law](https://huggingface.co/ecloudtech/Erk-Law) |
| GGUF (Q8_0, Q6_K, Q5_K_M, Q4_K_M) | [huggingface.co/ecloudtech/Erk-Law-GGUF](https://huggingface.co/ecloudtech/Erk-Law-GGUF) |
| Licence | Erk Law Non-Commercial License — Version 1.0 · [lisans.e-cloud.web.tr](https://lisans.e-cloud.web.tr/) |
| Developer | eCloud Yazılım Teknolojileri · [e-cloud.web.tr](https://www.e-cloud.web.tr) · info@e-cloud.web.tr |

This repository contains usage examples, the recommended system prompt and the licence text. The model weights are on Hugging Face.

## Highlights

- **On the legal suite (2026 decisions): ahead of all five models measured on the multiple-choice chamber and citation tasks, and lower bpb on legal text.**
  - Identifying the deciding chamber (4 options): Erk Law 70.3%, raw base 25.7%, Mizan 25.0%. Difference over the base: **+44.6 [+41.0, +48.0]** points.
  - Identifying the cited provision or statute (4 options): Erk Law 74.4%. Difference: **+6.5 [+4.6, +8.3]** points over the raw base, **+18.4 [+15.8, +21.1]** over Mizan, **+27.4 [+24.7, +29.9]** over Mecellem-4B.
  - Language modelling on legal text (bits per byte, lower is better): Erk Law 0.331, raw base 0.558.
- **Ahead of Mizan-27B and the raw Qwen3.8-27B on the carbon compliance test.** On the 174-question carbon set (2,048-token answer limit), the share of correct answers is 45.4% for Erk Law, 35.1% for the raw base and 32.8% for Mizan. The paired difference is **+10.3 [+3.2, +17.3]** points over the base and **+12.6 [+6.5, +19.1]** over Mizan.
  - Emission calculations: on 60 calculation questions built from user-supplied values, 91.7% [85.0, 96.7] of results are correct (raw base 76.7%, Mizan 71.7%). The difference is **+20.0 [+6.7, +33.3]** points over Mizan. Erk Law gave these answers within a 258-token limit.
- **76.91 on TurkMorfBench (Turkish morphology).** Significantly ahead of Mizan-27B (**+1.91 [+0.88, +4.32]**), the raw Qwen3.8-27B (**+1.47 [+0.62, +3.56]**) and Qwen3.6-27B (**+2.61 [+0.68, +3.76]**).
- **73.16 on TurkishMMLU.** **+2.91 [+0.15, +5.67]** points over the raw Qwen3.8-27B. **+19.0** over Mecellem-4B and **+33.3** over Bilge-9B-base.
- **Personal data:** In a pre-registered memorisation test, it reproduced none of the 36 real personal names left unmasked in the training text.
- **Runs on-premises:** The Q4_K_M version fits on a single GPU with 24 GB of memory; in our llama.cpp measurement the total memory use is about 17.8 GB ([GGUF repository](https://huggingface.co/ecloudtech/Erk-Law-GGUF)).

## Quick start

### Transformers

Tested with transformers 5.13 and 5.26: `pip install -U "transformers>=5.13"`.

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

model_id = "ecloudtech/Erk-Law"
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, device_map="auto")

messages = [{"role": "user", "content": "Anlaşmalı boşanmanın şartları nelerdir?"}]
inputs = tokenizer.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt", return_dict=True).to(model.device)
out = model.generate(**inputs, max_new_tokens=512)  # sampling settings come from generation_config.json
print(tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True))
```

The prompt built by the template is shown below. The thinking block is empty, and the prompt is the same even with `enable_thinking=True`.

```text
<|im_start|>user
Anlaşmalı boşanmanın şartları nelerdir?<|im_end|>
<|im_start|>assistant
<think>

</think>

```

- **Access:** The Hugging Face repository is gated. After ticking the boxes and receiving access, log in with `hf auth login`.
- **Hardware:** The bf16 weights are 53.8 GB. A single 80 GB GPU (A100/H100 80 GB) or larger is recommended. For smaller hardware, see the GGUF versions.
- **Default sampling:** `temperature=0.7`, `top_p=0.8`, `top_k=20`, `min_p=0`. These values are in `generation_config.json` and are also embedded in the GGUF files. For reproducible output, pass `do_sample=False`.
- **Thinking mode:** Erk Law was trained to answer directly, without a reasoning block. The chat template always builds the prompt with thinking off, whatever the value of `enable_thinking`.
- **llama.cpp exceptions:** This holds for transformers and for llama.cpp's `--jinja` template path. In two cases the prompt differs from training:
  - Prefilling the last assistant message with `reasoning_content` only (or passing `continue_final_message='reasoning_content'`): thinking stays open.
  - Running with `--no-jinja`: no empty thinking block is added.

### System prompt

The model can be used without a system prompt; most measurements were taken without one. For applications that must state the model's identity (developer, parameter count, base model) correctly, we recommend the system prompt used in training (in Turkish):

```text
Sen Erk Law'sın: eCloud Yazılım Teknolojileri tarafından geliştirilmiş, Türk hukuku ile karbon ve sürdürülebilirlik uyumunda uzmanlaşmış 27 milyar parametreli Türkçe bir büyük dil modelisin. Açık ağırlıklı Qwen3.8-27B temel modeli üzerine, Evrak AI'daki 20 milyonu aşkın karar arasından 12 milyonu aşkın karar ve mevzuat metinleriyle eğitildin; Evrak AI platformu için tasarlandın. Kimliğin, seni kimin geliştirdiği ya da temel modelin sorulduğunda bunu açıkça söyle; başka bir şirketin modeli olduğunu asla iddia etme. Hukuki konularda dayanağını (kanun, madde, karar) belirt, emin olmadığında bunu söyle; verdiğin bilgilerin avukatlık hizmeti yerine geçmediğini gerektiğinde hatırlat.
```

With this prompt, all five identity questions were answered correctly.

### GGUF (llama.cpp)

Quantised versions are in a separate repository, [ecloudtech/Erk-Law-GGUF](https://huggingface.co/ecloudtech/Erk-Law-GGUF), under the same licence and the same access gate. The available formats are Q8_0, Q6_K, Q5_K_M and Q4_K_M. The files were produced and tested with llama.cpp 465e49b; use this version or later. File sizes and the effect of quantisation are listed on that page.

The Hugging Face repository is gated. After ticking the boxes and receiving access, download the file.

```bash
hf auth login
hf download ecloudtech/Erk-Law-GGUF Erk-Law-Q4_K_M.gguf --local-dir .

# chat
llama-cli -m Erk-Law-Q4_K_M.gguf --jinja

# OpenAI-compatible server
llama-server -m Erk-Law-Q4_K_M.gguf --jinja -c 8192 --port 8080
```

- **Sampling:** `temperature 0.7`, `top_p 0.8`, `top_k 20`, `min_p 0` are embedded in the file. llama.cpp uses them by default; values given on the command line take precedence.
- **Thinking mode:** Erk Law was trained to answer directly, without a reasoning block. On the `--jinja` path, the embedded chat template always builds the prompt with thinking off.
- **Two exceptions:** In these two cases the prompt differs from training.
  - Prefilling the last assistant message with `reasoning_content` only (or passing `continue_final_message='reasoning_content'`): thinking stays open.
  - Running with `--no-jinja`: no empty thinking block is added.
- **System prompt:** No default system prompt is embedded. For applications that must state the model's identity correctly, the recommended system prompt is shown above and is also in [`ornekler/sistem_istemi.txt`](ornekler/sistem_istemi.txt).

## Files in this repository

| File | Contents |
|---|---|
| [`ornekler/transformers_ornek.py`](ornekler/transformers_ornek.py) | A single question with transformers; the recommended system prompt is optional |
| [`ornekler/llama_cpp.sh`](ornekler/llama_cpp.sh) | GGUF download, chat and OpenAI-compatible server commands |
| [`ornekler/sistem_istemi.txt`](ornekler/sistem_istemi.txt) | The recommended system prompt used in training |
| [`LICENSE.md`](LICENSE.md) | Erk Law Non-Commercial License — Version 1.0 (Turkish and English) |
| [`CITATION.cff`](CITATION.cff) | Citation metadata |

## Limitations

- **Citations and quotations must be checked:** Erk Law uses provision citations and quotations in its answers. On the free-answer legal set, the quotation in 47 of 897 answers did not appear verbatim in the provision's text. Statutory provisions, decision citations and quotations must be checked against the original source.
- **Non-existent and repealed provisions:** When asked about a provision that does not exist or has been repealed, the model may give an answer instead of saying it does not know. Accuracy on these questions ranges from 0% to 5.9% across the three models measured (details in the model card).
- **Emission factors:** When asked for an emission factor or price that is not in the official text, the model may produce a value; the rate of correct behaviour on these questions is 16.7% for Erk Law and 0% for both competitors. The user should supply the factors for calculations. TSRS, the GHG Protocol, IPCC and ISO 14064 texts were not among the carbon training sources.
- **Personal data:** Personal names were passed through automatic masking; masking does not catch every name. The memorisation test and its upper bound are in the model card.
- **Scope:** Long context (the base model's window is 262,144 tokens; legal measurements used up to 2,048 tokens), long legal text generation (decision summaries, petitions), English ability, safety and human evaluation were not measured in this version.
- **Not legal advice:** Outputs are drafts; the legal assessment rests with the lawyer.

## Licence and access

Erk Law is distributed under the **Erk Law Non-Commercial License — Version 1.0**. It is free for academic research, education, personal learning and non-revenue public-interest work carried out by non-profit organisations.

- **Access:** Ticking the three boxes on the [Hugging Face model page](https://huggingface.co/ecloudtech/Erk-Law) is enough; access opens immediately. Hugging Face shares your username and e-mail address with us ([privacy notice](https://lisans.e-cloud.web.tr/kvkk/)).
- **Sharing:** All files, including the weights and quantised versions, may be shared only under this licence and behind the same access gate.
- **Derivative models:**
  - They must be distributed under this licence and behind the same access gate.
  - Their model card must state "Based on Erk Law" with a link to the [model page](https://huggingface.co/ecloudtech/Erk-Law), and their Hugging Face `base_model` field must point to Erk Law.
  - A derivative model may not use the name "Erk" without eCloud's written permission.
- **Commercial use:** [lisans.e-cloud.web.tr](https://lisans.e-cloud.web.tr/) · info@e-cloud.web.tr

The licence text is in the `LICENSE.md` file in this repository. The licence is provided in Turkish and English; in case of any discrepancy, the Turkish text prevails.

The base model, Qwen3.8-27B, is licensed under Apache-2.0. The Apache-2.0 text and notices are in the `LICENSE-QWEN` file in the Hugging Face repository; Erk Law is a modified version of that model.

## Citation

Required attribution under Section 6 of the licence:

> Erk Law — eCloud Yazılım Teknolojileri, version 1.0, 2026, https://lisans.e-cloud.web.tr

```bibtex
@misc{erklaw2026,
  title        = {{Erk Law}: Türk hukuku ve karbon uyumu için {Türkçe} büyük dil modeli},
  author       = {{eCloud Yazılım Teknolojileri}},
  year         = {2026},
  version      = {1.0},
  publisher    = {Hugging Face},
  howpublished = {\url{https://huggingface.co/ecloudtech/Erk-Law}},
  note         = {https://lisans.e-cloud.web.tr}
}
```

## Acknowledgements

Training and evaluation were carried out on the infrastructure of the **Istanbul Technical University National Center for High Performance Computing (UHeM)**, using high-performance computing resources provided under the **AI EDIH Türkiye** programme. We thank **MEXT Technology Center**, which runs the programme.
