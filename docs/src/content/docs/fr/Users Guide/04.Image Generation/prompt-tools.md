---
title: Outils de prompt
sidebar:
  order: 4
lastUpdated: 2026-11-02
---

La barre d'outils du prompt rassemble des outils qui vous aident à rédiger des prompts. **Expand Prompt** et **Image to Prompt** utilisent des modèles de langage locaux pour écrire ou réécrire un prompt à votre place ; si aucun modèle compatible n'est installé, le popover de l'outil l'indique et propose un bouton **Open Model Manager**. **Prompt triggers** insère les phrases de déclenchement, les embeddings et les wildcards dont vos modèles ont besoin.

## Expand Prompt

Transforme votre prompt court en une description détaillée et vivante, adaptée à la génération d'images.

**Comment l'utiliser :**

1. Saisissez un prompt bref (par exemple « a cat in a garden »)
2. Cliquez sur **Expand prompt** (le bouton crayon et étincelles) dans la barre d'outils du prompt
3. Sélectionnez un modèle Text LLM dans la liste déroulante. Le panneau mémorise votre choix pour le projet. La liste inclut les modèles qui font aussi office de Text LLM, comme un fichier unique d'encodeur Qwen3.5 9B avec LM head et vision tower, ou un encodeur Qwen3-VL en fichier unique qui contient tout le modèle de conversation (texte seul ; [quels fichiers](/users-guide/models/model-format-support/#text-llms)).
4. Choisissez un **System prompt**, les instructions qui indiquent au modèle comment réécrire votre prompt
5. Cliquez sur **Expand**
6. Votre prompt est remplacé par la version développée, que vous pouvez modifier avant de générer

### Prompts système

InvokeAI fournit un prompt système **Default** et plusieurs autres ajustés à des familles de modèles particulières, comme FLUX.2, Z-Image, Qwen Image, Krea-2, MOSS-Image et le prompt upsampler de FLUX.3. Pour ajouter le vôtre, cliquez sur le bouton d'engrenage à côté du sélecteur System prompt (**Manage system prompts**) et choisissez **New**. Un prompt système comporte un **Name**, les **Instructions** transmises au modèle de langage et une **Max output length** facultative en tokens (300 par défaut).

Vous pouvez dupliquer, modifier et supprimer vos propres prompts système. Les prompts système partagés, y compris ceux intégrés, portent la mention **Shared**. Sur une installation multi-utilisateurs, seuls les administrateurs peuvent les modifier, et les changements s'appliquent à tous les utilisateurs.

**Modèles compatibles :** tout modèle HuggingFace de l'architecture `ForCausalLM`, ainsi que Gemma-4 (`Gemma4ForConditionalGeneration`) et les modèles vision-langage Qwen3.5 (`Qwen3_5ForConditionalGeneration`), qui peuvent aussi lire une image. Le prompt upsampler de FLUX.3 en fait partie, sous forme de dossier ou de fichier unique ComfyUI. Les encodeurs Qwen3-VL en fichier unique de Krea-2, FLUX.3, Ideogram 4 et Qwen-Image-2.1 font aussi office de Text LLM, pour du texte seul : chaque fichier 4B, et un fichier 8B qui contient sa LM head. Voir [prise en charge des formats de modèles](/users-guide/models/model-format-support/#text-llms). Options recommandées :

| Modèle | Taille | HuggingFace ID |
|-------|------|----------------|
| Qwen2.5 1.5B Instruct | ~3 GB | `Qwen/Qwen2.5-1.5B-Instruct` |
| Phi-3 Mini Instruct | ~7.5 GB | `microsoft/Phi-3-mini-4k-instruct` |
| TinyLlama Chat | ~2 GB | `TinyLlama/TinyLlama-1.1B-Chat-v1.0` |

Installez le modèle en collant l'identifiant HuggingFace dans le Model Manager. Le modèle est automatiquement détecté comme de type **Text LLM**.

### Le prompt upsampler de FLUX.3

Le [prompt upsampler de FLUX.3](/users-guide/models/local-models/flux-3/#prompt-upsampler-model) de Black Forest Labs est un Text LLM. Installez **FLUX.3 Prompt Upsampler** (~17.5 GiB) ou **FLUX.3 Prompt Upsampler (int8)** (~9.1 GiB) parmi les modèles de démarrage et sélectionnez-le dans Expand Prompt. Expand Prompt ne réécrit que votre prompt texte : dans le panneau Generate, il n'envoie aucune image de référence à l'upsampler. Lorsqu'Expand Prompt envoie bien une image, comme la première image du panneau Video, il la lit comme n'importe quel Text LLM capable de le faire. La [page FLUX.3](/users-guide/models/local-models/flux-3/#prompt-upsampler-model) indique la vitesse de chaque version et la VRAM occupée sur une RTX 4090.

Expand Prompt fournit le prompt système **FLUX.3 Prompt Upsampler**, le prompt `t2i` de Black Forest Labs tiré du [`system_prompts.json`](https://huggingface.co/black-forest-labs/flux-3-image-klein-pup/raw/3f3edb52b2c55de0d49feab28598b68f7f8e4830/system_prompts.json) de l'upsampler, avec une **Max output length** de 1024 tokens. Lorsqu'un modèle FLUX.3 est sélectionné, Expand Prompt le présélectionne avec un upsampler FLUX.3 installé, l'une ou l'autre des versions de démarrage, et indique le modèle de démarrage à installer si aucun ne l'est. Un modèle ou un prompt système que vous choisissez dans le popover ouvert l'emporte sur la suggestion.

Expand Prompt échantillonne sa réécriture, si bien que des extensions successives diffèrent ; le pipeline de Black Forest Labs, lui, décode de manière gloutonne. Pour les retouches avec images de référence et pour les cadres Regional Guidance, utilisez le [commutateur du prompt upsampler à la génération](/users-guide/models/local-models/flux-3/#prompt-upsampler-in-generation), qui lit les deux.

### Amélioration de prompt pour LTX-2.5

LTX-2.5 a été entraîné sur de longues légendes audio-visuelles d'un seul paragraphe, et son propre encodeur de texte n'est pas entraîné à les écrire. Lightricks associe au modèle un petit enhanceur dédié, et InvokeAI propose la même association via Expand Prompt :

* Installez **LTX-2.5 Prompt Enhancer (Gemma-4 E2B)** parmi les modèles de démarrage (`google/gemma-4-E2B-it`, ~10 GB). Il est facultatif et ne fait pas partie du bundle LTX 2.5.
* Deux prompts système sont fournis avec InvokeAI : **LTX-2.5 Text-to-Video** et **LTX-2.5 Image-to-Video**, les textes de la version officielle.

Dans le panneau Video, lorsqu'un modèle LTX-2 est sélectionné, Expand Prompt présélectionne le prompt système correspondant. Pour le modèle, le choix effectué dans le popover ouvert prime, puis vient le modèle enregistré pour le projet, puis l'enhanceur lorsqu'il a été installé depuis les modèles de démarrage ou en tant que `google/gemma-4-E2B-it`, puis le premier modèle disponible. Lorsque l'enhanceur est installé mais qu'un autre modèle est sélectionné, le popover affiche **Recommended for this model** avec un bouton **Use it**, qui l'enregistre comme n'importe quel autre choix ; lorsqu'il n'est pas installé, le popover vous renvoie aux modèles de démarrage. Avec une **first frame** définie, il affiche l'image avec **Describe from the first frame** cochée et utilise le prompt Image-to-Video, de sorte que la légende part de ce que montre l'image. Décochez-la, ou choisissez un modèle incapable de lire les images (le popover l'indique), et il utilise le prompt Text-to-Video à la place. Un modèle ou un prompt système que vous choisissez dans le popover ouvert l'emporte sur la suggestion.

Le prompt réécrit remplace le vôtre dans la zone de prompt, où vous pouvez le modifier avant d'appuyer sur Invoke ; le prompt généré et enregistré est exactement celui que contient la zone.

### Amélioration de prompt pour MOSS-Image

Le prompt système **MOSS-Image Prompt Enhancer**, dérivé de la skill prompt-enhancer d'OpenMOSS, demande au modèle de langage d'écrire soit une légende détaillée, soit, pour les affiches et autres images comportant du texte disposé, une ébauche de mise en page que MOSS-Image compile en sa mise en page JSON au moment de la génération. Lorsqu'un modèle MOSS-Image est sélectionné, Expand Prompt du panneau Generate (dont le prompt sert aussi au Canvas) présélectionne ce prompt système et le modèle de démarrage **Gemma 4 E4B (Prompt Enhancer)** (`google/gemma-4-E4B-it`, ~16 GB), selon la même règle que pour LTX-2 ci-dessus. Les petits modèles comme Qwen2.5 1.5B ne sont pas recommandés pour ce prompt système. Voir [MOSS-Image](/users-guide/models/local-models/moss-image/#prompt-enhancer) pour la différence entre légende et mise en page, la taille d'image et les régions du canevas.

### Modèles de raisonnement (« thinking »)

Les modèles de raisonnement comme Qwen3 ou les distillations de DeepSeek-R1 rédigent normalement une chaîne de raisonnement avant leur réponse. L'extension de prompt renvoie le texte généré tel quel, si bien que ce raisonnement se retrouverait dans votre prompt. InvokeAI rend donc le template de chat avec le raisonnement désactivé, ce qui amène ces modèles à répondre directement. Les modèles dont le template de chat ne prend pas en charge ce réglage ne sont pas concernés, et les modèles qui raisonnent toujours (sans possibilité de le désactiver) ne conviennent pas à l'extension de prompt.

## Image to Prompt

Chargez une image et générez à partir d'elle un prompt descriptif à l'aide d'un modèle vision-langage.

**Comment l'utiliser :**

1. Sélectionnez une image dans la Gallery ou dans l'aperçu, ou glissez une image depuis la Gallery sur la zone de prompt (**Describe this image**), ce qui ouvre l'outil pour vous
2. Cliquez sur **Image to prompt** dans la barre d'outils du prompt si l'outil n'est pas déjà ouvert
3. Sélectionnez un modèle LLaVA OneVision dans la liste déroulante
4. Cliquez sur **Generate Prompt**
5. La description générée remplace votre prompt

**Modèles compatibles :** les modèles LLaVA OneVision (déjà pris en charge par InvokeAI).

## Remplacer votre prompt

Les deux outils remplacent le texte de la zone de prompt. Pour récupérer un prompt antérieur, ouvrez **Prompt history** dans la barre d'outils du prompt : tous les prompts que vous avez soumis avec Invoke y sont conservés.

## Prompt triggers

Certains modèles ne produisent leur effet que si le prompt contient un mot ou une expression particulière. Un LoRA entraîné sur un personnage peut avoir besoin du nom du personnage ; un LoRA de style peut avoir besoin d'un mot-clé comme `pixel art style`. Ces **phrases de déclenchement** sont faciles à oublier, c'est pourquoi InvokeAI les rassemble, avec les embeddings et les wildcards, dans un menu où vous pouvez les insérer pendant que vous rédigez un prompt.

### Insérer un déclencheur

Cliquez sur le bouton **+** dans la barre d'outils du prompt (**Add prompt trigger**). Il est disponible sur les prompts positif et négatif des panneaux Generate, Video et Upscale. Le menu liste, dans cet ordre :

| Groupe | Contenu | Inséré sous la forme |
|---|---|---|
| **Wildcards** | Vos [wildcards](/users-guide/image-generation/prompting-guide/#wildcards) (prompt positif uniquement). | `__name__` |
| *Le nom du modèle principal sélectionné* | Les phrases de déclenchement du modèle principal. | la phrase |
| *Le nom de chaque concept activé* | Les phrases de déclenchement de chaque LoRA activé dans la section Guidance. Les concepts désactivés sont ignorés. | la phrase |
| **Compatible embeddings** | Tous les embeddings installés (inversion textuelle) qui fonctionnent avec le modèle principal sélectionné. | `<embedding-name>` |

Tapez dans **Search prompt triggers** pour filtrer la liste, puis cliquez sur un élément. Il est inséré au niveau du curseur exactement comme affiché, sans espace ni virgule ajoutés, donc ajoutez les séparateurs dont vous avez besoin.

Si le menu est vide, aucun de vos modèles installés n'a de phrases de déclenchement et aucun embedding ni wildcard n'est disponible. Le bouton **Open Model Manager** vous mène à l'endroit où les phrases de déclenchement se définissent. Le bouton **+** est désactivé pendant que vous prévisualisez le prompt fusionné d'un [template](/users-guide/image-generation/prompting-guide/#prompt-templates).

Deux types de déclencheurs peuvent aussi être complétés au fil de la frappe :

* Tapez `<` dans l'un ou l'autre prompt pour lister les **embeddings** compatibles.
* Tapez `__` (deux traits de soulignement) dans le prompt positif pour lister les **wildcards**.

Utilisez les flèches pour choisir, **Enter** ou **Tab** pour insérer, et **Escape** pour fermer la liste. Les phrases de déclenchement des modèles et des LoRA ne sont proposées que dans le menu **+**.

### Définir les phrases de déclenchement

Les phrases de déclenchement appartiennent à un modèle et se définissent dans le **Model Manager**. Sélectionnez un modèle principal ou un LoRA et repérez le champ **Trigger Phrases** dans sa vue détaillée. Tapez une phrase et appuyez sur **Enter** pour l'ajouter ; chaque phrase peut faire jusqu'à 200 caractères, et les doublons sont refusés. Les modifications sont enregistrées au fur et à mesure.

Les phrases de déclenchement viennent du créateur du modèle : consultez la page de téléchargement du modèle (Civitai ou HuggingFace) pour connaître les mots attendus. Deux mécanismes les renseignent pour vous :

* Lorsque vous installez un LoRA accompagné d'un fichier `.json` contenant une entrée `activation text`, comme en créent certains outils de téléchargement, ces phrases deviennent les phrases de déclenchement du LoRA.
* Les phrases de déclenchement sont incluses lorsque vous [exportez et importez les réglages d'un modèle](/users-guide/models/introduction/#exporting-and-importing-model-settings).

La section Guidance du panneau Generate affiche les phrases de déclenchement de chaque LoRA sous son nom, pour mémoire. Ajouter un LoRA ne les insère pas dans votre prompt ; utilisez le menu **+** pour cela.

## Nœuds Text LLM de workflow

L'éditeur de workflow propose les nœuds **Text LLM** et **Text LLM (with System Prompt Preset)** pour les pipelines automatisés. Tous deux acceptent un prompt, un modèle, un nombre maximal de tokens et une graine, puis produisent le texte généré sous forme de chaîne. La variante avec preset lit son prompt système dans la bibliothèque System Prompts.

Utiliser la même graine reproduit l'échantillonnage lorsque le modèle, le prompt, les réglages, le matériel et les versions logicielles restent identiques. Les résultats peuvent différer d'un appareil ou d'une version logicielle à l'autre. L'outil **Expand Prompt** de la zone de prompt choisit une nouvelle graine à chaque requête, de sorte que les extensions successives peuvent varier.

Les appelants de l'API peuvent passer une graine facultative à **Expand Prompt** ; la réponse renvoie la graine effective pour rejouer l'opération. Ils peuvent aussi passer un `image_name` pour conditionner la réécriture sur une image enregistrée, ce qui exige un Text LLM dont `supports_images` vaut true.

Lorsqu'un workflow Text LLM `1.0.0` enregistré est migré, sa nouvelle graine vaut `0` par défaut, si bien que les exécutions répétées deviennent déterministes. Connectez un nœud d'entier aléatoire à **seed** si le workflow doit varier d'une exécution à l'autre.
