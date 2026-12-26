---
title: Prompt-Werkzeuge
sidebar:
  order: 4
lastUpdated: 2026-11-02
---

Die Prompt-Werkzeugleiste enthält Werkzeuge, die Ihnen beim Schreiben von Prompts helfen. **Expand Prompt** und **Image to Prompt** verwenden lokale Sprachmodelle, um einen Prompt für Sie zu schreiben oder umzuschreiben; wenn kein kompatibles Modell installiert ist, weist das Popover des Werkzeugs darauf hin und bietet eine Schaltfläche **Open Model Manager** an. **Prompt-Trigger** fügen die Trigger-Phrasen, Embeddings und Wildcards ein, die Ihre Modelle benötigen.

## Expand Prompt

Nimmt Ihren kurzen Prompt und erweitert ihn zu einer detaillierten, anschaulichen Beschreibung, die sich für die Bildgenerierung eignet.

**Verwendung:**

1. Geben Sie einen kurzen Prompt ein (z. B. „a cat in a garden“)
2. Klicken Sie in der Prompt-Werkzeugleiste auf **Expand prompt** (die Schaltfläche mit Stift und Funken)
3. Wählen Sie im Dropdown-Menü ein Text-LLM-Modell aus. Das Panel merkt sich Ihre Wahl für das Projekt. Die Liste enthält auch Modelle, die zusätzlich als Text LLM dienen, etwa eine Qwen3.5-9B-Encoder-Einzeldatei mit LM-Head und Vision Tower.
4. Wählen Sie einen **System prompt**, die Anweisungen, die dem Modell sagen, wie es Ihren Prompt umschreiben soll
5. Klicken Sie auf **Expand**
6. Ihr Prompt wird durch die erweiterte Version ersetzt, die Sie vor dem Generieren bearbeiten können

### System-Prompts

InvokeAI wird mit einem System-Prompt **Default** und mehreren ausgeliefert, die auf bestimmte Modellfamilien abgestimmt sind, etwa FLUX.2, Z-Image, Qwen Image, Krea-2, MOSS-Image und den FLUX.3-Prompt-Upsampler. Um einen eigenen hinzuzufügen, klicken Sie auf die Zahnrad-Schaltfläche neben der Auswahl System prompt (**Manage system prompts**) und wählen Sie **New**. Ein System-Prompt hat einen **Name**, die **Instructions**, die dem Sprachmodell gegeben werden, und eine optionale **Max output length** in Tokens (standardmäßig 300).

Sie können Ihre eigenen System-Prompts duplizieren, bearbeiten und löschen. Gemeinsam genutzte System-Prompts, einschließlich der integrierten, sind als **Shared** markiert. Bei einer Mehrbenutzerinstallation können nur Administratoren sie bearbeiten, und Änderungen gelten für alle Benutzer.

**Kompatible Modelle:** Jedes HuggingFace-Modell mit einer `ForCausalLM`-Architektur sowie Gemma-4 (`Gemma4ForConditionalGeneration`) und Qwen3.5-Vision-Language-Modelle (`Qwen3_5ForConditionalGeneration`), die auch ein Bild lesen können. Der FLUX.3-Prompt-Upsampler ist eines davon, als Ordner oder als Einzeldatei von ComfyUI; siehe [Unterstützung von Modellformaten](/users-guide/models/model-format-support/#text-llms). Empfohlene Optionen:

| Modell | Größe | HuggingFace-ID |
|-------|------|----------------|
| Qwen2.5 1.5B Instruct | ~3 GB | `Qwen/Qwen2.5-1.5B-Instruct` |
| Phi-3 Mini Instruct | ~7,5 GB | `microsoft/Phi-3-mini-4k-instruct` |
| TinyLlama Chat | ~2 GB | `TinyLlama/TinyLlama-1.1B-Chat-v1.0` |

Installieren Sie ein Modell, indem Sie die HuggingFace-ID in den Model Manager einfügen. Das Modell wird automatisch als Typ **Text LLM** erkannt.

### Der FLUX.3-Prompt-Upsampler

Der [Prompt-Upsampler für FLUX.3](/users-guide/models/local-models/flux-3/#prompt-upsampler-model) von Black Forest Labs ist ein Text LLM. Installieren Sie **FLUX.3 Prompt Upsampler** (~17,5 GiB) oder **FLUX.3 Prompt Upsampler (int8)** (~9,1 GiB) aus den Starter-Modellen und wählen Sie ihn in Expand Prompt aus. Expand Prompt schreibt nur Ihren Text-Prompt um: Im Panel Generate sendet es dem Upsampler keine Referenzbilder. Wo Expand Prompt doch ein Bild sendet, etwa das erste Frame im Panel Video, liest der Upsampler dieses Bild wie jedes Text LLM, das dazu in der Lage ist. Die [FLUX.3-Seite](/users-guide/models/local-models/flux-3/#prompt-upsampler-model) listet auf, wie schnell jeder Build lief und wie viel VRAM er auf einer RTX 4090 belegte.

Expand Prompt wird mit dem System-Prompt **FLUX.3 Prompt Upsampler** ausgeliefert, dem `t2i`-Prompt von Black Forest Labs aus der [`system_prompts.json`](https://huggingface.co/black-forest-labs/flux-3-image-klein-pup/raw/3f3edb52b2c55de0d49feab28598b68f7f8e4830/system_prompts.json) des Upsamplers, mit einer **Max output length** von 1024 Tokens. Wenn ein FLUX.3-Modell ausgewählt ist, wählt Expand Prompt diesen zusammen mit einem installierten FLUX.3-Upsampler vor, einem der beiden Starter-Builds, und nennt das zu installierende Starter-Modell, wenn keiner installiert ist. Ein Modell oder System-Prompt, das Sie im geöffneten Popover wählen, hat Vorrang vor dem Vorschlag.

Expand Prompt sampelt seine Umschreibung, daher unterscheiden sich wiederholte Erweiterungen; die eigene Pipeline von Black Forest Labs dekodiert greedy. Für Bearbeitungen mit Referenzbildern und für Boxen aus Regional Guidance verwenden Sie den [Prompt-Upsampler-Schalter bei der Generierung](/users-guide/models/local-models/flux-3/#prompt-upsampler-in-generation), der beides liest.

### Prompt-Erweiterung für LTX-2.5

LTX-2.5 wurde mit langen audiovisuellen Beschreibungen in einem einzigen Absatz trainiert, und sein eigener Text-Encoder ist nicht darauf trainiert, solche zu schreiben. Lightricks kombiniert das Modell mit einem kleinen, eigens dafür vorgesehenen Enhancer, und InvokeAI bietet dieselbe Kombination über Expand Prompt an:

* Installieren Sie **LTX-2.5 Prompt Enhancer (Gemma-4 E2B)** aus den Starter-Modellen (`google/gemma-4-E2B-it`, ~10 GB). Er ist optional und nicht Teil des LTX-2.5-Bundles.
* Zwei System-Prompts werden mit InvokeAI ausgeliefert: **LTX-2.5 Text-to-Video** und **LTX-2.5 Image-to-Video**, die eigenen Texte des Releases.

Im Panel Video mit ausgewähltem LTX-2-Modell wählt Expand Prompt den passenden System-Prompt vor. Für das Modell gilt zuerst eine Auswahl im geöffneten Popover, dann das für das Projekt gespeicherte Modell, dann der Enhancer, wenn er aus den Starter-Modellen oder als `google/gemma-4-E2B-it` installiert wurde, und dann das erste verfügbare Modell. Wenn der Enhancer installiert, aber ein anderes Modell ausgewählt ist, zeigt das Popover **Recommended for this model** mit einer Schaltfläche **Use it** an, die ihn wie jede andere Auswahl speichert; wenn er nicht installiert ist, verweist das Popover Sie auf die Starter-Modelle. Wenn ein **erstes Frame** festgelegt ist, zeigt es das Frame mit aktiviertem **Describe from the first frame** an und verwendet den Image-to-Video-Prompt, sodass die Beschreibung mit dem beginnt, was das Bild zeigt. Deaktivieren Sie die Option oder wählen Sie ein Modell, das keine Bilder lesen kann (das Popover weist darauf hin), dann wird stattdessen der Text-to-Video-Prompt verwendet. Ein Modell oder System-Prompt, das Sie im geöffneten Popover wählen, hat Vorrang vor dem Vorschlag.

Der umgeschriebene Prompt ersetzt Ihren im Prompt-Feld, wo Sie ihn bearbeiten können, bevor Sie auf Invoke drücken; der Prompt, der generiert und gespeichert wird, ist genau das, was im Feld steht.

### Prompt-Erweiterung für MOSS-Image

Der System-Prompt **MOSS-Image Prompt Enhancer**, abgeleitet vom Prompt-Enhancer-Skill von OpenMOSS, lässt das Sprachmodell entweder eine detaillierte Beschreibung schreiben oder, für Poster und andere Bilder mit platziertem Text, einen Layout-Entwurf, den MOSS-Image bei der Generierung in sein JSON-Layout übersetzt. Wenn ein MOSS-Image-Modell ausgewählt ist, wählt Expand Prompt im Panel Generate (dessen Prompt auch der Canvas verwendet) diesen System-Prompt und das Starter-Modell **Gemma 4 E4B (Prompt Enhancer)** (`google/gemma-4-E4B-it`, ~16 GB) vor, nach derselben Regel wie oben für LTX-2. Kleine Modelle wie Qwen2.5 1.5B werden für diesen System-Prompt nicht empfohlen. Unter [MOSS-Image](/users-guide/models/local-models/moss-image/#prompt-enhancer) erfahren Sie mehr zu Beschreibung oder Layout, Bildgröße und Canvas-Regionen.

### Reasoning-Modelle („Thinking“)

Reasoning-Modelle wie Qwen3 oder die DeepSeek-R1-Destillate schreiben vor ihrer Antwort normalerweise eine Gedankenkette aus. Die Prompt-Erweiterung gibt den generierten Text unverändert zurück, sodass diese Überlegungen in Ihrem Prompt landen würden. InvokeAI rendert das Chat-Template daher mit deaktiviertem Thinking, wodurch diese Modelle direkt antworten. Modelle, deren Chat-Template diesen Schalter nicht unterstützt, sind nicht betroffen, und Modelle, die immer Reasoning betreiben (ohne Möglichkeit, es auszuschalten), eignen sich nicht für die Prompt-Erweiterung.

## Image to Prompt

Laden Sie ein Bild hoch und generieren Sie daraus mithilfe eines Vision-Language-Modells einen beschreibenden Prompt.

**Verwendung:**

1. Wählen Sie ein Bild in der Galerie oder Preview aus oder ziehen Sie ein Bild aus der Galerie auf das Prompt-Feld (**Describe this image**), wodurch das Werkzeug für Sie geöffnet wird
2. Klicken Sie in der Prompt-Werkzeugleiste auf **Image to prompt**, falls es noch nicht geöffnet ist
3. Wählen Sie im Dropdown-Menü ein LLaVA-OneVision-Modell oder ein Text LLM, das Bilder liest, aus
4. Klicken Sie auf **Generate Prompt**
5. Die generierte Beschreibung ersetzt Ihren Prompt

**Kompatible Modelle:** LLaVA-OneVision-Modelle und jedes Text LLM, das Bilder liest: Gemma-4- und Qwen3.5-Ordner mit
ihren Processor-Dateien, Qwen3.5-9B-Einzeldateien wie der FLUX.3-Prompt-Upsampler (auch als Qwen3.5-Encoder
installiert) und Qwen3-VL-Encoder als Einzeldatei, die ihren Vision Tower enthalten. Ein Text LLM erhält das Bild mit der
Anweisung und antwortet nur mit dem Prompt. Ein Qwen3-VL-Encoder, der installiert wurde, bevor seine Text-LLM-Rolle
festhielt, ob er Bilder liest, wird angeboten, sobald er erneut identifiziert wurde (**Re-identify** im Model Manager).
Siehe [Unterstützte Modellformate](/users-guide/models/model-format-support/#text-llms).

## Ihren Prompt ersetzen

Beide Werkzeuge ersetzen den Text im Prompt-Feld. Um einen früheren Prompt zurückzuholen, öffnen Sie **Prompt history** in der Prompt-Werkzeugleiste: Jeder Prompt, den Sie mit Invoke abgesendet haben, wird dort aufbewahrt.

## Prompt-Trigger

Manche Modelle entfalten ihre Wirkung nur, wenn der Prompt ein bestimmtes Wort oder eine bestimmte Phrase enthält. Eine auf einen Charakter trainierte LoRA benötigt eventuell den Namen des Charakters; eine Stil-LoRA benötigt eventuell ein Schlüsselwort wie `pixel art style`. Diese **Trigger-Phrasen** sind leicht zu vergessen, daher sammelt InvokeAI sie zusammen mit Embeddings und Wildcards in einem Menü, aus dem Sie beim Schreiben eines Prompts einfügen können.

### Einen Trigger einfügen

Klicken Sie in der Prompt-Werkzeugleiste auf die Schaltfläche **+** (**Add prompt trigger**). Sie ist bei den positiven und negativen Prompts in den Panels Generate, Video und Upscale verfügbar. Das Menü listet in dieser Reihenfolge auf:

| Gruppe | Inhalt | Eingefügt als |
|---|---|---|
| **Wildcards** | Ihre [Wildcards](/users-guide/image-generation/prompting-guide/#wildcards) (nur positiver Prompt). | `__name__` |
| *Der Name des ausgewählten Hauptmodells* | Die Trigger-Phrasen des Hauptmodells. | die Phrase |
| *Der Name jedes aktivierten Konzepts* | Die Trigger-Phrasen jeder LoRA, die im Abschnitt Guidance eingeschaltet ist. Deaktivierte Konzepte werden übersprungen. | die Phrase |
| **Compatible embeddings** | Jedes installierte Embedding (Textual Inversion), das mit dem ausgewählten Hauptmodell funktioniert. | `<embedding-name>` |

Tippen Sie in **Search prompt triggers**, um die Liste zu filtern, und klicken Sie dann auf einen Eintrag. Er wird genau wie angezeigt an der Cursorposition eingefügt, ohne zusätzliche Leerzeichen oder Kommas, fügen Sie also alle benötigten Trennzeichen selbst hinzu.

Wenn das Menü leer ist, hat keines Ihrer installierten Modelle Trigger-Phrasen, und es sind keine Embeddings oder Wildcards verfügbar. Die Schaltfläche **Open Model Manager** bringt Sie dorthin, wo Trigger-Phrasen festgelegt werden. Die Schaltfläche **+** ist deaktiviert, während Sie die Vorschau des zusammengeführten Prompts einer [Vorlage](/users-guide/image-generation/prompting-guide/#prompt-templates) ansehen.

Zwei Arten von Triggern lassen sich auch während der Eingabe vervollständigen:

* Tippen Sie `<` in einen der beiden Prompts, um kompatible **Embeddings** aufzulisten.
* Tippen Sie `__` (zwei Unterstriche) in den positiven Prompt, um **Wildcards** aufzulisten.

Wählen Sie mit den Pfeiltasten aus, fügen Sie mit **Enter** oder **Tab** ein und schließen Sie die Liste mit **Escape**. Trigger-Phrasen von Modellen und LoRAs werden nur im Menü **+** angeboten.

### Trigger-Phrasen festlegen

Trigger-Phrasen gehören zu einem Modell und werden im **Model Manager** festgelegt. Wählen Sie ein Hauptmodell oder eine LoRA aus und suchen Sie in der Detailansicht das Feld **Trigger Phrases**. Geben Sie eine Phrase ein und drücken Sie **Enter**, um sie hinzuzufügen; jede Phrase darf bis zu 200 Zeichen lang sein, und Duplikate werden abgelehnt. Änderungen werden sofort gespeichert.

Trigger-Phrasen stammen vom Ersteller des Modells, prüfen Sie also auf der Download-Seite des Modells (Civitai oder HuggingFace), welche Wörter es erwartet. Zwei Dinge füllen sie für Sie aus:

* Wenn Sie eine LoRA installieren, neben der eine begleitende `.json`-Datei mit einem Eintrag `activation text` liegt, wie sie manche Download-Tools erstellen, werden diese Phrasen zu den Trigger-Phrasen der LoRA.
* Trigger-Phrasen sind enthalten, wenn Sie [die Einstellungen eines Modells exportieren und importieren](/users-guide/models/introduction/#exporting-and-importing-model-settings).

Der Abschnitt Guidance des Panels Generate zeigt die Trigger-Phrasen jeder LoRA als Erinnerung unter ihrem Namen an. Das Hinzufügen einer LoRA fügt sie nicht in Ihren Prompt ein; verwenden Sie dafür das Menü **+**.

## Text-LLM-Workflow-Nodes

Der Workflow-Editor bietet die Nodes **Text LLM** und **Text LLM (with System Prompt Preset)** für automatisierte Pipelines. Beide nehmen einen Prompt, ein Modell, eine maximale Token-Anzahl und einen Seed an und geben dann generierten Text als String aus. Die Preset-Variante liest ihren System-Prompt aus der Bibliothek System Prompts.

Derselbe Seed reproduziert das Sampling, wenn Modell, Prompt, Einstellungen, Hardware und Softwareversionen gleich bleiben. Die Ergebnisse können sich zwischen Geräten oder Softwareversionen unterscheiden. Das Werkzeug **Expand Prompt** im Prompt-Bereich wählt für jede Anfrage einen neuen Seed, sodass wiederholte Erweiterungen variieren können.

API-Aufrufer können **Expand Prompt** einen optionalen Seed übergeben; die Antwort gibt den tatsächlich verwendeten Seed zur Wiederholung zurück. Sie können auch einen `image_name` übergeben, um die Umschreibung auf ein gespeichertes Bild zu konditionieren, was ein Modell erfordert, das als Text LLM Bilder liest: `supports_images` ist in seinem Text-LLM-Eintrag oder in seiner Text-LLM-Rolle true. **Image to Prompt** nimmt ein LLaVA-OneVision-Modell oder ein solches Text LLM.

Wenn ein gespeicherter Text-LLM-Workflow der Version `1.0.0` migriert wird, ist sein neuer Seed standardmäßig `0`, sodass wiederholte Durchläufe deterministisch werden. Verbinden Sie einen Node für zufällige Ganzzahlen mit **seed**, wenn der Workflow zwischen Durchläufen variieren soll.
