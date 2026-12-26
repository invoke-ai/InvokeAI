---
title: Herramientas de prompt
sidebar:
  order: 4
lastUpdated: 2026-11-02
---

La barra de herramientas del prompt contiene herramientas que te ayudan a escribir prompts. **Expand Prompt** e **Image to Prompt** usan modelos de lenguaje locales para escribir o reescribir un prompt por ti; si no hay ningún modelo compatible instalado, el popover de la herramienta lo indica y ofrece un botón **Open Model Manager**. Los **prompt triggers** insertan las frases clave, los embeddings y los wildcards que necesitan tus modelos.

## Expand Prompt

Toma tu prompt corto y lo amplía en una descripción detallada y vívida, adecuada para la generación de imágenes.

**Cómo usarlo:**

1. Escribe un prompt breve (p. ej., "a cat in a garden")
2. Haz clic en **Expand prompt** (el botón del lápiz con destellos) en la barra de herramientas del prompt
3. Selecciona un modelo Text LLM en la lista desplegable. El panel recuerda tu elección para el proyecto. La lista incluye modelos que también sirven como Text LLM, como un archivo único de codificador Qwen3.5 9B con cabeza de LM y torre de visión.
4. Elige un **System prompt**, las instrucciones que le dicen al modelo cómo reescribir tu prompt
5. Haz clic en **Expand**
6. Tu prompt se sustituye por la versión ampliada, que puedes editar antes de generar

### Prompts de sistema

InvokeAI incluye un prompt de sistema **Default** y varios ajustados para familias de modelos concretas, como FLUX.2, Z-Image, Qwen Image, Krea-2, MOSS-Image y el prompt upsampler de FLUX.3. Para añadir uno propio, haz clic en el botón del engranaje junto al selector de System prompt (**Manage system prompts**) y elige **New**. Un prompt de sistema tiene un **Name**, las **Instructions** que se dan al modelo de lenguaje, y una **Max output length** opcional en tokens (300 de forma predeterminada).

Puedes duplicar, editar y eliminar tus propios prompts de sistema. Los prompts de sistema compartidos, incluidos los integrados, se marcan como **Shared**. En una instalación multiusuario solo los administradores pueden editarlos, y los cambios se aplican a todos los usuarios.

**Modelos compatibles:** cualquier modelo de HuggingFace con una arquitectura `ForCausalLM`, además de Gemma-4 (`Gemma4ForConditionalGeneration`) y los modelos de visión y lenguaje Qwen3.5 (`Qwen3_5ForConditionalGeneration`), que también pueden leer una imagen. El prompt upsampler de FLUX.3 es uno de ellos, como carpeta o como archivo único de ComfyUI; consulta [Compatibilidad de formatos de modelo](/users-guide/models/model-format-support/#text-llms). Opciones recomendadas:

| Modelo | Tamaño | ID de HuggingFace |
|-------|------|----------------|
| Qwen2.5 1.5B Instruct | ~3 GB | `Qwen/Qwen2.5-1.5B-Instruct` |
| Phi-3 Mini Instruct | ~7.5 GB | `microsoft/Phi-3-mini-4k-instruct` |
| TinyLlama Chat | ~2 GB | `TinyLlama/TinyLlama-1.1B-Chat-v1.0` |

Instálalo pegando el ID de HuggingFace en el Model Manager. El modelo se detecta automáticamente como tipo **Text LLM**.

### El prompt upsampler de FLUX.3

El [prompt upsampler para FLUX.3](/users-guide/models/local-models/flux-3/#prompt-upsampler-model) de Black Forest Labs es un Text LLM. Instala **FLUX.3 Prompt Upsampler** (~17.5 GiB) o **FLUX.3 Prompt Upsampler (int8)** (~9.1 GiB) desde los modelos iniciales y elígelo en Expand Prompt. Expand Prompt solo reescribe tu prompt de texto: en el panel Generate no envía al upsampler ninguna imagen de referencia. Donde Expand Prompt sí envía una imagen, como el primer fotograma del panel Video, el upsampler lee esa imagen como cualquier Text LLM capaz de hacerlo. La [página de FLUX.3](/users-guide/models/local-models/flux-3/#prompt-upsampler-model) indica la velocidad de cada versión y cuánta VRAM usó en una RTX 4090.

Expand Prompt incluye el prompt de sistema **FLUX.3 Prompt Upsampler**, el prompt `t2i` de Black Forest Labs del archivo [`system_prompts.json`](https://huggingface.co/black-forest-labs/flux-3-image-klein-pup/raw/3f3edb52b2c55de0d49feab28598b68f7f8e4830/system_prompts.json) del upsampler, con una **Max output length** de 1024 tokens. Con un modelo FLUX.3 seleccionado, Expand Prompt lo preselecciona junto con un upsampler de FLUX.3 instalado, cualquiera de las dos versiones iniciales, y nombra el modelo inicial que hay que instalar cuando no hay ninguno. Un modelo o prompt de sistema que elijas en el popover abierto sustituye a la sugerencia.

Expand Prompt muestrea su reescritura, así que las expansiones repetidas difieren; el pipeline propio de Black Forest Labs decodifica de forma greedy. Para ediciones con imágenes de referencia y para las cajas de Regional Guidance, usa el [interruptor del prompt upsampler en la generación](/users-guide/models/local-models/flux-3/#prompt-upsampler-in-generation), que lee ambas cosas.

### Mejora del prompt para LTX-2.5

LTX-2.5 se entrenó con descripciones audiovisuales largas de un solo párrafo, y su propio codificador de texto no está entrenado para escribirlas. Lightricks combina el modelo con un pequeño mejorador dedicado, e InvokeAI ofrece la misma combinación mediante Expand Prompt:

* Instala **LTX-2.5 Prompt Enhancer (Gemma-4 E2B)** desde los modelos iniciales (`google/gemma-4-E2B-it`, ~10 GB). Es opcional y no forma parte del paquete LTX 2.5.
* InvokeAI incluye dos prompts de sistema: **LTX-2.5 Text-to-Video** y **LTX-2.5 Image-to-Video**, los textos propios de la versión.

En el panel Video con un modelo LTX-2 seleccionado, Expand Prompt preselecciona el prompt de sistema correspondiente. Para el modelo, tiene prioridad lo que elijas en el popover abierto, después el modelo guardado para el proyecto, después el mejorador si se instaló desde los modelos iniciales o como `google/gemma-4-E2B-it`, y después el primer modelo disponible. Cuando el mejorador está instalado pero hay otro modelo seleccionado, el popover muestra **Recommended for this model** con un botón **Use it**, que lo guarda como cualquier otra elección; cuando no está instalado, el popover te remite a los modelos iniciales. Con un **primer fotograma** establecido, muestra el fotograma con **Describe from the first frame** marcado y usa el prompt Image-to-Video, de modo que la descripción parte de lo que muestra la imagen. Desmárcalo, o elige un modelo que no pueda leer imágenes (el popover lo indica), y usará en su lugar el prompt Text-to-Video. Un modelo o prompt de sistema que elijas en el popover abierto sustituye a la sugerencia.

El prompt reescrito sustituye al tuyo en el cuadro del prompt, donde puedes editarlo antes de pulsar Invoke; el prompt que se genera y se registra es exactamente lo que contiene el cuadro.

### Mejora del prompt para MOSS-Image

El prompt de sistema **MOSS-Image Prompt Enhancer**, derivado de la skill de mejora de prompts de OpenMOSS, hace que el modelo de lenguaje escriba una descripción detallada o, para carteles y otras imágenes con texto colocado, un borrador de composición que MOSS-Image compila en su composición JSON en el momento de generar. Con un modelo MOSS-Image seleccionado, Expand Prompt en el panel Generate (cuyo prompt también usa el Canvas) preselecciona este prompt de sistema y el modelo inicial **Gemma 4 E4B (Prompt Enhancer)** (`google/gemma-4-E4B-it`, ~16 GB), siguiendo la misma regla que para LTX-2 más arriba. No se recomiendan modelos pequeños como Qwen2.5 1.5B para este prompt de sistema. Consulta [MOSS-Image](/users-guide/models/local-models/moss-image/#prompt-enhancer) para conocer la diferencia entre descripción y composición, el tamaño de imagen y las regiones del lienzo.

### Modelos de razonamiento ("thinking")

Los modelos de razonamiento como Qwen3 o las destilaciones de DeepSeek-R1 normalmente escriben una cadena de pensamiento antes de su respuesta. La expansión de prompts devuelve el texto generado tal cual, así que ese razonamiento acabaría en tu prompt. Por eso InvokeAI renderiza la plantilla de chat con el razonamiento desactivado, lo que hace que estos modelos respondan directamente. Los modelos cuya plantilla de chat no admite ese interruptor no se ven afectados, y los modelos que siempre razonan (sin forma de desactivarlo) no son adecuados para la expansión de prompts.

## Image to Prompt

Sube una imagen y genera a partir de ella un prompt descriptivo usando un modelo de visión y lenguaje.

**Cómo usarlo:**

1. Selecciona una imagen en la galería o la Preview, o arrastra una imagen de la galería al cuadro del prompt (**Describe this image**), lo que abre la herramienta por ti
2. Haz clic en **Image to prompt** en la barra de herramientas del prompt si aún no está abierta
3. Selecciona un modelo LLaVA OneVision o un Text LLM que lee imágenes en la lista desplegable
4. Haz clic en **Generate Prompt**
5. La descripción generada sustituye a tu prompt

**Modelos compatibles:** modelos LLaVA OneVision y cualquier Text LLM que lea imágenes: carpetas de Gemma-4 y Qwen3.5 con
sus archivos de procesador, archivos únicos de Qwen3.5 9B como el upsampler de prompts de FLUX.3 (también cuando está
instalado como codificador Qwen3.5) y codificadores Qwen3-VL de archivo único que incluyen su torre de visión. Un Text LLM
recibe la imagen junto con la instrucción y responde solo con el prompt. Un codificador Qwen3-VL instalado antes de que su
rol de Text LLM registrara si lee imágenes aparece en cuanto se vuelve a identificar (**Re-identify** en el Model Manager).
Consulta [Formatos de modelo compatibles](/users-guide/models/model-format-support/#text-llms).

## Sustituir tu prompt

Ambas herramientas sustituyen el texto del cuadro del prompt. Para recuperar un prompt anterior, abre **Prompt history** en la barra de herramientas del prompt: ahí se guarda cada prompt que has enviado con Invoke.

## Prompt triggers

Algunos modelos solo producen su efecto cuando el prompt contiene una palabra o frase concreta. Un LoRA entrenado con un personaje puede necesitar el nombre del personaje; un LoRA de estilo puede necesitar una palabra clave como `pixel art style`. Estas **frases clave** son fáciles de olvidar, así que InvokeAI las reúne, junto con los embeddings y los wildcards, en un menú desde el que puedes insertarlas mientras escribes un prompt.

### Insertar un trigger

Haz clic en el botón **+** de la barra de herramientas del prompt (**Add prompt trigger**). Está disponible en los prompts positivo y negativo de los paneles Generate, Video y Upscale. El menú enumera, en este orden:

| Grupo | Qué contiene | Se inserta como |
|---|---|---|
| **Wildcards** | Tus [wildcards](/users-guide/image-generation/prompting-guide/#wildcards) (solo en el prompt positivo). | `__name__` |
| *El nombre del modelo principal seleccionado* | Las frases clave del modelo principal. | la frase |
| *El nombre de cada concepto activado* | Las frases clave de cada LoRA que está activado en la sección Guidance. Los conceptos desactivados se omiten. | la frase |
| **Compatible embeddings** | Todos los embeddings instalados (textual inversion) que funcionan con el modelo principal seleccionado. | `<embedding-name>` |

Escribe en **Search prompt triggers** para filtrar la lista y después haz clic en un elemento. Se inserta en la posición del cursor exactamente como se muestra, sin espacios ni comas adicionales, así que añade los separadores que necesites.

Si el menú está vacío, ninguno de tus modelos instalados tiene frases clave y no hay embeddings ni wildcards disponibles. El botón **Open Model Manager** te lleva a donde se establecen las frases clave. El botón **+** está desactivado mientras previsualizas el prompt combinado de una [plantilla](/users-guide/image-generation/prompting-guide/#prompt-templates).

Dos tipos de triggers también se pueden completar mientras escribes:

* Escribe `<` en cualquiera de los dos prompts para ver los **embeddings** compatibles.
* Escribe `__` (dos guiones bajos) en el prompt positivo para ver los **wildcards**.

Usa las teclas de flecha para elegir, **Enter** o **Tab** para insertar y **Escape** para cerrar la lista. Las frases clave de los modelos y los LoRAs solo se ofrecen en el menú **+**.

### Definir frases clave

Las frases clave pertenecen a un modelo y se establecen en el **Model Manager**. Selecciona un modelo principal o un LoRA y busca el campo **Trigger Phrases** en su vista de detalles. Escribe una frase y pulsa **Enter** para añadirla; cada frase puede tener hasta 200 caracteres, y los duplicados se rechazan. Los cambios se guardan a medida que los haces.

Las frases clave proceden del creador del modelo, así que consulta la página de descarga del modelo (Civitai o HuggingFace) para ver qué palabras espera. Hay dos cosas que las rellenan por ti:

* Cuando instalas un LoRA que tiene al lado un archivo `.json` complementario con una entrada `activation text`, como los que crean algunas herramientas de descarga, esas frases pasan a ser las frases clave del LoRA.
* Las frases clave se incluyen cuando [exportas e importas los ajustes de un modelo](/users-guide/models/introduction/#exporting-and-importing-model-settings).

La sección Guidance del panel Generate muestra las frases clave de cada LoRA bajo su nombre como recordatorio. Añadir un LoRA no las inserta en tu prompt; usa el menú **+** para eso.

## Nodos de workflow Text LLM

El editor de workflows ofrece los nodos **Text LLM** y **Text LLM (with System Prompt Preset)** para pipelines automatizados. Ambos aceptan un prompt, un modelo, un número máximo de tokens y una semilla, y devuelven el texto generado como cadena. La variante con preset lee su prompt de sistema de la biblioteca System Prompts.

Usar la misma semilla reproduce el muestreo cuando el modelo, el prompt, los ajustes, el hardware y las versiones del software no cambian. Los resultados pueden diferir entre dispositivos o versiones del software. La herramienta **Expand Prompt** del área del prompt elige una semilla nueva en cada solicitud para que las expansiones repetidas puedan variar.

Quienes llaman a la API pueden pasar una semilla opcional a **Expand Prompt**; la respuesta devuelve la semilla efectiva para poder repetirla. También pueden pasar un `image_name` para condicionar la reescritura con una imagen guardada, lo que requiere un modelo que lea imágenes como Text LLM: `supports_images` es true en su registro de Text LLM o en su rol de Text LLM. **Image to Prompt** acepta un modelo LLaVA OneVision o un Text LLM de ese tipo.

Cuando se migra un workflow Text LLM `1.0.0` guardado, su nueva semilla toma el valor predeterminado `0`, así que las ejecuciones repetidas pasan a ser deterministas. Conecta un nodo de entero aleatorio a **seed** si el workflow debe variar entre ejecuciones.
