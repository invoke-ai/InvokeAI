---
title: Prompt टूल्स
sidebar:
  order: 4
lastUpdated: 2026-11-02
---

Prompt toolbar में ऐसे टूल्स हैं जो prompts लिखने में आपकी मदद करते हैं। **Expand Prompt** और **Image to Prompt** लोकल language models का उपयोग करके आपके लिए prompt लिखते या दोबारा लिखते हैं; अगर कोई compatible model इंस्टॉल नहीं है, तो टूल का popover यही बताता है और एक **Open Model Manager** बटन देता है। **Prompt triggers** वे trigger phrases, embeddings और wildcards डालते हैं जिनकी आपके models को ज़रूरत होती है।

## Expand Prompt

आपके छोटे prompt को लेकर उसे इमेज जनरेशन के लिए उपयुक्त, विस्तृत और जीवंत विवरण में बदल देता है।

**उपयोग कैसे करें:**

1. एक छोटा prompt टाइप करें (जैसे "a cat in a garden")
2. Prompt toolbar में **Expand prompt** (पेंसिल-और-चमक वाला बटन) पर क्लिक करें
3. Dropdown से एक Text LLM model चुनें। पैनल, project के लिए आपकी पसंद याद रखता है। सूची में वे models भी शामिल हैं जो Text LLM के रूप में भी काम करते हैं, जैसे LM head और vision tower वाली Qwen3.5 9B encoder single file।
4. एक **System prompt** चुनें, यानी वे निर्देश जो model को बताते हैं कि आपके prompt को कैसे दोबारा लिखना है
5. **Expand** पर क्लिक करें
6. आपके prompt की जगह विस्तारित संस्करण आ जाता है, जिसे आप जनरेट करने से पहले एडिट कर सकते हैं

### System prompt का इस्तेमाल

InvokeAI के साथ एक **Default** system prompt और कई ऐसे system prompts आते हैं जो खास model families के लिए tune किए गए हैं, जैसे FLUX.2, Z-Image, Qwen Image, Krea-2, MOSS-Image और FLUX.3 prompt upsampler। अपना खुद का जोड़ने के लिए, System prompt selector के बगल में gear बटन (**Manage system prompts**) पर क्लिक करें और **New** चुनें। एक system prompt में एक **Name**, language model को दिए जाने वाले **Instructions**, और tokens में एक वैकल्पिक **Max output length** (डिफ़ॉल्ट रूप से 300) होती है।

आप अपने system prompts को duplicate, एडिट और डिलीट कर सकते हैं। साझा system prompts, जिनमें built-in वाले भी शामिल हैं, **Shared** के रूप में चिह्नित होते हैं। Multi-user इंस्टॉलेशन पर सिर्फ़ administrators इन्हें एडिट कर सकते हैं, और बदलाव हर user पर लागू होते हैं।

**Compatible models:** `ForCausalLM` architecture वाला कोई भी HuggingFace model, साथ में Gemma-4 (`Gemma4ForConditionalGeneration`) और Qwen3.5 vision-language models (`Qwen3_5ForConditionalGeneration`), जो इमेज भी पढ़ सकते हैं। FLUX.3 prompt upsampler इन्हीं में से एक है, फ़ोल्डर के रूप में या ComfyUI की single file के रूप में; देखें [Model Format Support](/users-guide/models/model-format-support/#text-llms)। सुझाए गए विकल्प:

| Model | आकार | HuggingFace ID |
|-------|------|----------------|
| Qwen2.5 1.5B Instruct | ~3 GB | `Qwen/Qwen2.5-1.5B-Instruct` |
| Phi-3 Mini Instruct | ~7.5 GB | `microsoft/Phi-3-mini-4k-instruct` |
| TinyLlama Chat | ~2 GB | `TinyLlama/TinyLlama-1.1B-Chat-v1.0` |

HuggingFace ID को Model Manager में पेस्ट करके इंस्टॉल करें। Model अपने-आप **Text LLM** प्रकार के रूप में पहचाना जाता है।

### FLUX.3 prompt upsampler

Black Forest Labs का [FLUX.3 के लिए prompt upsampler](/users-guide/models/local-models/flux-3/#prompt-upsampler-model) एक Text LLM है। Starter models से **FLUX.3 Prompt Upsampler** (~17.5 GiB) या **FLUX.3 Prompt Upsampler (int8)** (~9.1 GiB) इंस्टॉल करें और उसे Expand Prompt में चुनें। Expand Prompt सिर्फ़ आपके text prompt को दोबारा लिखता है: Generate पैनल में यह upsampler को कोई reference इमेज नहीं भेजता। जहाँ Expand Prompt कोई इमेज भेजता है, जैसे Video पैनल का पहला frame, वहाँ यह उस इमेज को किसी भी ऐसे Text LLM की तरह पढ़ता है जो ऐसा कर सकता है। [FLUX.3 पेज](/users-guide/models/local-models/flux-3/#prompt-upsampler-model) बताता है कि RTX 4090 पर हर build कितनी तेज़ी से चला और उसने कितना VRAM लिया।

Expand Prompt के साथ **FLUX.3 Prompt Upsampler** system prompt आता है, जो upsampler की [`system_prompts.json`](https://huggingface.co/black-forest-labs/flux-3-image-klein-pup/raw/3f3edb52b2c55de0d49feab28598b68f7f8e4830/system_prompts.json) से Black Forest Labs का `t2i` prompt है, और जिसकी **Max output length** 1024 tokens है। FLUX.3 model चुना होने पर, Expand Prompt इसे किसी इंस्टॉल किए गए FLUX.3 upsampler के साथ पहले से चुन लेता है, चाहे वह कोई भी starter build हो, और जब कोई इंस्टॉल न हो तो इंस्टॉल करने के लिए starter model का नाम बताता है। खुले popover में आपके द्वारा चुना गया model या system prompt इस सुझाव पर प्राथमिकता लेता है।

Expand Prompt अपने दोबारा लिखे गए text को sample करता है, इसलिए बार-बार विस्तार करने पर नतीजे अलग होते हैं; Black Forest Labs की अपनी pipeline greedy तरीके से decode करती है। Reference इमेज वाले एडिट और Regional Guidance boxes के लिए, [जनरेशन में prompt upsampler switch](/users-guide/models/local-models/flux-3/#prompt-upsampler-in-generation) का उपयोग करें, जो दोनों को पढ़ता है।

### LTX-2.5 के लिए Prompt enhancement

LTX-2.5 को लंबे, एक-पैराग्राफ़ वाले audio-visual captions पर train किया गया था, और इसका अपना text encoder उन्हें लिखने के लिए train नहीं किया गया है। Lightricks इस model के साथ एक छोटा, समर्पित enhancer जोड़ता है, और InvokeAI, Expand Prompt के ज़रिए वही जोड़ी देता है:

* Starter models से **LTX-2.5 Prompt Enhancer (Gemma-4 E2B)** इंस्टॉल करें (`google/gemma-4-E2B-it`, ~10 GB)। यह वैकल्पिक है और LTX 2.5 bundle का हिस्सा नहीं है।
* InvokeAI के साथ दो system prompts आते हैं: **LTX-2.5 Text-to-Video** और **LTX-2.5 Image-to-Video**, जो रिलीज़ के अपने texts हैं।

Video पैनल में LTX-2 model चुना होने पर, Expand Prompt मेल खाने वाला system prompt पहले से चुन लेता है। Model के लिए, पहले खुले popover में किया गया चुनाव आता है, फिर project के लिए सेव किया गया model, फिर enhancer अगर वह starter models से या `google/gemma-4-E2B-it` के रूप में इंस्टॉल किया गया हो, फिर पहला उपलब्ध model। जब enhancer इंस्टॉल हो लेकिन कोई दूसरा model चुना गया हो, तो popover एक **Use it** बटन के साथ **Recommended for this model** दिखाता है, जो उसे किसी भी दूसरे चुनाव की तरह सेव कर देता है; जब यह इंस्टॉल न हो, तो popover आपको starter models की ओर भेजता है। **First frame** सेट होने पर यह frame को **Describe from the first frame** पर टिक के साथ दिखाता है और Image-to-Video prompt का उपयोग करता है, ताकि caption इस बात से शुरू हो कि इमेज में क्या दिखता है। इसका टिक हटाएँ, या कोई ऐसा model चुनें जो इमेज नहीं पढ़ सकता (popover यह बताता है), तो यह इसके बजाय Text-to-Video prompt का उपयोग करता है। खुले popover में आपके द्वारा चुना गया model या system prompt इस सुझाव पर प्राथमिकता लेता है।

दोबारा लिखा गया prompt, prompt box में आपके prompt की जगह ले लेता है, जहाँ आप Invoke दबाने से पहले उसे एडिट कर सकते हैं; जो prompt जनरेट और रिकॉर्ड होता है, वह ठीक वही है जो box में है।

### MOSS-Image के लिए Prompt enhancement

**MOSS-Image Prompt Enhancer** system prompt, जो OpenMOSS के prompt-enhancer skill से लिया गया है, language model से या तो एक विस्तृत caption लिखवाता है या, posters और ऐसी दूसरी इमेज के लिए जिनमें text तय जगहों पर हो, एक layout draft, जिसे MOSS-Image जनरेशन के समय अपने JSON layout में compile करता है। MOSS-Image model चुना होने पर, Generate पैनल (जिसके prompt का उपयोग Canvas भी करता है) में Expand Prompt इस system prompt और **Gemma 4 E4B (Prompt Enhancer)** starter model (`google/gemma-4-E4B-it`, ~16 GB) को पहले से चुन लेता है, ऊपर LTX-2 वाले नियम का ही पालन करते हुए। Qwen2.5 1.5B जैसे छोटे models इस system prompt के लिए सुझाए नहीं जाते। Caption बनाम layout, इमेज size और canvas regions के लिए [MOSS-Image](/users-guide/models/local-models/moss-image/#prompt-enhancer) देखें।

### तर्क करने वाले (“thinking”) models

Qwen3 या DeepSeek-R1 distills जैसे reasoning models आमतौर पर अपने जवाब से पहले अपनी सोच की एक श्रृंखला (chain of thought) लिखते हैं। Prompt expansion जनरेट किए गए text को जैसा है वैसा ही लौटाता है, इसलिए वह reasoning आपके prompt में आ जाती। इसलिए InvokeAI, chat template को thinking बंद करके render करता है, जिससे ये models सीधे जवाब देते हैं। जिन models का chat template इस switch को सपोर्ट नहीं करता, उन पर कोई असर नहीं होता, और जो models हमेशा reasoning करते हैं (जिसे बंद करने का कोई तरीका नहीं), वे prompt expansion के लिए उपयुक्त नहीं हैं।

## Image to Prompt

एक इमेज अपलोड करें और vision-language model का उपयोग करके उससे एक वर्णनात्मक prompt जनरेट करें।

**उपयोग कैसे करें:**

1. Gallery या Preview में कोई इमेज चुनें, या Gallery से किसी इमेज को prompt box पर खींचकर छोड़ें (**Describe this image**), जो आपके लिए टूल खोल देता है
2. अगर टूल पहले से खुला नहीं है, तो prompt toolbar में **Image to prompt** पर क्लिक करें
3. Dropdown से एक LLaVA OneVision model या इमेज पढ़ने वाला कोई Text LLM चुनें
4. **Generate Prompt** पर क्लिक करें
5. जनरेट किया गया विवरण आपके prompt की जगह ले लेता है

**Compatible models:** LLaVA OneVision models, और इमेज पढ़ने वाला हर Text LLM: अपनी processor फ़ाइलों वाले Gemma-4 और
Qwen3.5 folders, Qwen3.5 9B single files जैसे FLUX.3 prompt upsampler (Qwen3.5 encoder के रूप में इंस्टॉल होने पर भी), और
अपने vision tower वाले single-file Qwen3-VL encoders। Text LLM को निर्देश के साथ इमेज मिलती है और वह सिर्फ़ prompt लौटाता है।
जो Qwen3-VL encoder तब इंस्टॉल हुआ था जब उसका Text LLM role यह दर्ज नहीं करता था कि वह इमेज पढ़ता है, वह दोबारा identify
होने पर दिखता है (Model Manager में **Re-identify**)। देखें
[Model Format Support](/users-guide/models/model-format-support/#text-llms)।

## अपने prompt को बदलना

दोनों टूल्स prompt box के text को बदल देते हैं। कोई पिछला prompt वापस पाने के लिए, prompt toolbar में **Prompt history** खोलें: Invoke से सबमिट किया गया आपका हर prompt वहाँ रखा जाता है।

## Prompt ट्रिगर

कुछ models अपना असर सिर्फ़ तब दिखाते हैं जब prompt में कोई खास शब्द या वाक्यांश हो। किसी character पर train किए गए LoRA को उस character का नाम चाहिए हो सकता है; किसी style LoRA को `pixel art style` जैसा कोई keyword चाहिए हो सकता है। इन **trigger phrases** को भूलना आसान है, इसलिए InvokeAI इन्हें, embeddings और wildcards के साथ, एक मेनू में इकट्ठा करता है जिससे आप prompt लिखते समय इन्हें डाल सकते हैं।

### Trigger डालना

Prompt toolbar में **+** बटन (**Add prompt trigger**) पर क्लिक करें। यह Generate, Video और Upscale पैनलों में positive और negative prompts पर उपलब्ध है। मेनू इस क्रम में दिखाता है:

| समूह | इसमें क्या है | किस रूप में डाला जाता है |
|---|---|---|
| **Wildcards** | आपके [wildcards](/users-guide/image-generation/prompting-guide/#wildcards) (सिर्फ़ positive prompt)। | `__name__` |
| *चुने गए main model का नाम* | Main model के trigger phrases। | वाक्यांश |
| *हर चालू concept का नाम* | Guidance सेक्शन में चालू किए गए हर LoRA के trigger phrases। बंद concepts छोड़ दिए जाते हैं। | वाक्यांश |
| **Compatible embeddings** | हर इंस्टॉल किया गया embedding (textual inversion) जो चुने गए main model के साथ काम करता है। | `<embedding-name>` |

सूची को filter करने के लिए **Search prompt triggers** में टाइप करें, फिर किसी आइटम पर क्लिक करें। यह cursor पर ठीक वैसे ही डाला जाता है जैसा दिखाया गया है, बिना अतिरिक्त spaces या commas के, इसलिए जो भी separators चाहिए वे खुद जोड़ें।

अगर मेनू खाली है, तो आपके इंस्टॉल किए गए किसी भी model में trigger phrases नहीं हैं और कोई embeddings या wildcards उपलब्ध नहीं हैं। **Open Model Manager** बटन आपको वहाँ ले जाता है जहाँ trigger phrases सेट किए जाते हैं। जब आप किसी [template](/users-guide/image-generation/prompting-guide/#prompt-templates) के merged prompt का preview देख रहे हों, तब **+** बटन disabled रहता है।

दो तरह के triggers टाइप करते समय भी पूरे किए जा सकते हैं:

* Compatible **embeddings** की सूची देखने के लिए किसी भी prompt में `<` टाइप करें।
* **Wildcards** की सूची देखने के लिए positive prompt में `__` (दो underscores) टाइप करें।

चुनने के लिए arrow keys, डालने के लिए **Enter** या **Tab**, और सूची बंद करने के लिए **Escape** का उपयोग करें। Models और LoRAs के trigger phrases सिर्फ़ **+** मेनू में दिए जाते हैं।

### Trigger phrases तय करना

Trigger phrases किसी model के होते हैं और **Model Manager** में सेट किए जाते हैं। कोई main model या LoRA चुनें और उसके detail view में **Trigger Phrases** फ़ील्ड ढूँढें। कोई वाक्यांश टाइप करें और उसे जोड़ने के लिए **Enter** दबाएँ; हर वाक्यांश 200 अक्षरों तक का हो सकता है, और duplicates अस्वीकार किए जाते हैं। बदलाव करते ही सेव हो जाते हैं।

Trigger phrases, model के निर्माता से आते हैं, इसलिए model जिन शब्दों की अपेक्षा करता है, उनके लिए model का डाउनलोड पेज (Civitai या HuggingFace) देखें। दो चीज़ें इन्हें आपके लिए भर देती हैं:

* जब आप ऐसा LoRA इंस्टॉल करते हैं जिसके बगल में `activation text` प्रविष्टि वाली एक साथी `.json` फ़ाइल हो, जैसी कुछ डाउनलोड टूल्स बनाते हैं, तो वे वाक्यांश उस LoRA के trigger phrases बन जाते हैं।
* जब आप [किसी model की सेटिंग्स export और import करते हैं](/users-guide/models/introduction/#exporting-and-importing-model-settings), तो trigger phrases भी शामिल होते हैं।

Generate पैनल का Guidance सेक्शन, याद दिलाने के लिए, हर LoRA के नाम के नीचे उसके trigger phrases दिखाता है। LoRA जोड़ने से वे आपके prompt में नहीं डाले जाते; इसके लिए **+** मेनू का उपयोग करें।

## Workflow में Text LLM के nodes

Workflow editor, automated pipelines के लिए **Text LLM** और **Text LLM (with System Prompt Preset)** nodes देता है। दोनों एक prompt, model, अधिकतम token संख्या और seed लेते हैं, फिर जनरेट किया गया text एक string के रूप में output करते हैं। Preset वाला variant अपना system prompt, System Prompts लाइब्रेरी से पढ़ता है।

जब model, prompt, सेटिंग्स, हार्डवेयर और software संस्करण वही रहते हैं, तो वही seed इस्तेमाल करने से sampling दोहराई जाती है। अलग-अलग डिवाइसों या software संस्करणों पर नतीजे अलग हो सकते हैं। Prompt area का **Expand Prompt** टूल हर request के लिए एक नया seed चुनता है, ताकि बार-बार किए गए विस्तार अलग हो सकें।

API callers, **Expand Prompt** को एक वैकल्पिक seed दे सकते हैं; response दोबारा चलाने के लिए असल में इस्तेमाल हुआ seed लौटाता है। वे किसी स्टोर की गई इमेज के आधार पर दोबारा लिखवाने के लिए `image_name` भी दे सकते हैं, जिसके लिए ऐसा model चाहिए जो Text LLM के रूप में इमेज पढ़ता हो: उसके Text LLM record या Text LLM role में `supports_images` true हो। **Image to Prompt** कोई LLaVA OneVision model या ऐसा Text LLM लेता है।

जब कोई सेव किया गया `1.0.0` Text LLM workflow migrate होता है, तो उसका नया seed डिफ़ॉल्ट रूप से `0` होता है, इसलिए बार-बार चलाने पर नतीजे deterministic हो जाते हैं। अगर workflow को हर run में अलग होना चाहिए, तो random integer node का output **seed** input से जोड़ें।
