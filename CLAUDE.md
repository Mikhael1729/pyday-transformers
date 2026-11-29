# Contexto: charla de interpretabilidad para PyDay SDQ 2026

Este documento resume lo que ya decidí sobre la charla. Úsalo como contexto mientras trabajamos sobre el código de este repositorio (`pyday-transformers`).

> Calendario de preparación y progreso: ver `PLAN.md`.

## El evento

- **Evento:** PyDay SDQ 2026, organizado por PythonSDQ.
- **Fecha:** sábado 5 de diciembre de 2026, en Santo Domingo.
- **Idioma de la charla:** español. El código, los nombres de variables y los comentarios pueden quedarse en inglés, como el resto del repo.
- **Público:** mixto. Habrá desarrolladores de Python sin experiencia en deep learning, así que todo tiene que entenderse sin conocimientos previos.
- **Formato:** diapositivas, código y ejecución en vivo.
- **Estado:** la propuesta ya se envió por Sessionize.

## Título y descripción enviados

**Título:** Neurociencia para IA: mirando dentro de un transformer con Python

**Descripción:**

> Los neurocientíficos estudian el cerebro observando qué neuronas se activan y qué pasa cuando una deja de funcionar. En esta charla haremos lo mismo con un transformer, la arquitectura detrás de ChatGPT, Claude y Gemini. Sabemos construir y entrenar estos modelos, pero cuando predicen la siguiente palabra, casi nadie sabe qué pasa realmente por dentro. Descubrirlo es el objetivo de la interpretabilidad mecanicista, un área de investigación en crecimiento en laboratorios como Anthropic y Google DeepMind.
>
> Abriremos un transformer pequeño, construido desde cero y entrenado con obras de Shakespeare, para mirarlo por dentro con Python y PyTorch. Veremos en vivo en qué letras anteriores se fija el modelo para decidir la siguiente, cómo su respuesta se va formando capa por capa y cómo aprende a reconocer y copiar patrones que ya vio en el mismo texto. Luego haremos una especie de cirugía: apagaremos piezas concretas del modelo para comprobar cuáles son responsables de cada comportamiento.
>
> No necesitas saber de deep learning: empezaremos explicando desde cero cómo funciona un transformer. Te llevarás un notebook para explorar tus propios modelos.

Todo lo que construyamos tiene que cumplir estas promesas, y nada más que eso.

## Cómo quiero trabajar

- **Estoy aprendiendo interpretabilidad mecanicista desde cero mientras preparo la charla.** Explícame el porqué de cada técnica y cada línea importante, porque voy a tener que presentarla y responder preguntas. No me entregues código que no pueda explicar en el escenario.
- **El tiempo es muy limitado.** Prioriza lo que la charla necesita y avísame si algo amenaza con comerse más de una sesión de trabajo.
- **Cambios mínimos al modelo.** El repo también acompaña mi charla anterior: sus commits siguen, en orden, la construcción del transformer. No reestructures `model.py`; agrega solo lo necesario.
- **Estilo:** sigue el estilo actual del repo (indentación de 2 espacios, comentarios que explican el propósito de cada pieza).

## El modelo actual (lo que ya existe)

Es un GPT decoder-only a nivel de caracteres, entrenado con Shakespeare (`input.txt`), construido en mi charla anterior siguiendo el estilo de "Let's build GPT" de Karpathy.

- `variables.py`: `N_LAYERS = 6`, `N_HEAD = 6` (36 cabezas en total), `N_EMBEDDINGS = 384`, `head_size = 64`, `BLOCK_SIZE = 256` (contexto), `VOCABULARY_SIZE = 65`, `DROPOUT = 0.2`, `TRAINING_STEPS = 5000`, `LEARNING_RATE = 3e-4`, `BATCH_SIZE = 64`. Unos 10 millones de parámetros. El dispositivo se elige entre cuda, mps y cpu (mi máquina es un MacBook Pro M2 Pro).
- `data.py`: `Data` construye `stoi`/`itos` a partir de los caracteres únicos ordenados de `input.txt`, así que el vocabulario es determinista. `Datasets` hace el split 90/10 y `get_batch`.
- `model.py`:
  - `BigramLanguageModel` (el nombre quedó de la charla anterior, pero es el transformer completo): `token_embeddings` + `position_embeddings` (aprendidos) → `blocks` (un `nn.Sequential` de 6 `Block`) → `layer_norm_final` → `lm_head`.
  - `Block` es **pre-LayerNorm**: `x = x + self_attention(layernorm1(x))`, luego `x = x + feedforward(layernorm2(x))`.
  - `MultiheadAttention` tiene `self.heads`, un `nn.ModuleList` de 6 `Head`. Concatena sus salidas en la dimensión de features y aplica `projection` (384→384) más dropout.
  - `Head.forward`: calcula `scores = query @ key.T * head_size**-0.5`, aplica la máscara causal (`tril`), softmax y dropout, y devuelve `scores @ value` con forma `(b, c, 64)`. **El patrón de atención (`scores` después del softmax) solo existe dentro de este método.**
- `main.py`: entrena, imprime la pérdida cada 500 pasos y genera texto. **No guarda los pesos.**

## Cambios necesarios en el código

1. **Guardar y cargar el modelo (obligatorio).** Agregar `torch.save(model.state_dict(), "model.pt")` después del entrenamiento y una forma de cargarlo:
   ```python
   model = BigramLanguageModel()
   model.load_state_dict(torch.load("model.pt", map_location=device))
   model.eval()
   ```
   `model.eval()` es imprescindible: el dropout de 0.2 sobre los scores de atención alteraría los patrones y las mediciones. Si entrenar en mi Mac es demasiado lento, la alternativa es Colab con GPU.

2. **Punto de enganche para el patrón de atención (obligatorio, 2 líneas).** Es la misma idea del `HookPoint` de TransformerLens, y quiero mostrarlo en una diapositiva:
   ```python
   # en Head.__init__
   self.hook_pattern = nn.Identity()

   # en Head.forward, justo después del softmax y antes del dropout
   scores = self.hook_pattern(scores)
   ```
   `nn.Identity` no cambia el cálculo, pero permite `register_forward_hook` para leer el patrón o modificarlo.

3. **Nada más en `model.py`.** Todo lo demás se hace desde afuera con hooks, en un archivo o notebook aparte (por ejemplo `interp.py` y un notebook para la demo).

## Los 4 análisis de la charla

La pregunta central de la charla es: **¿cómo hace este transformer para predecir el siguiente carácter?** Cada análisis responde una parte.

### 1. Mirar: patrones de atención

- **Pregunta:** ¿a qué caracteres anteriores mira cada cabeza?
- **Cómo:** hook en `model.blocks[l].self_attention.heads[h].hook_pattern` para capturar el patrón de las 36 cabezas con una línea de Shakespeare (o una frase del público). Cada patrón tiene forma `(b, c, c)`: filas = destino (posición que predice), columnas = origen (posición que mira). Es triangular inferior por la máscara causal y cada fila suma 1.
- **Qué mostrar:** mapas de calor etiquetados con los caracteres. Identificar los motivos típicos: cabeza de carácter anterior (franja justo debajo de la diagonal, `source = dest - 1`), carácter actual (diagonal) y primera posición (primera columna brillante). Ojo: este modelo **no tiene token BOS**, a diferencia de GPT-2 en ARENA.
- **Para la demo en vivo:** una función que reciba un texto, ejecute el modelo y dibuje las cabezas. Que funcione rápido y sin conexión.

### 2. Observar un comportamiento: inducción

- **Pregunta:** ¿el modelo usa lo que ya vio dentro del mismo texto?
- **Cómo:** generar una secuencia aleatoria `r` de `N = 50` caracteres y alimentar `r + r` (100 caracteres, cabe en `BLOCK_SIZE = 256`). Calcular la pérdida por posición: los logits en la posición `i` predicen el token `i + 1`. Comparar la pérdida media en la primera copia con la de la segunda.
- **Puntaje de inducción por cabeza:** en la segunda copia, la posición destino `i` debería mirar la posición `i - (N - 1)` (el carácter que siguió a la aparición anterior del carácter actual). Puntaje = promedio de `A[i, i - (N - 1)]` para `i` desde `N` hasta `2N - 1`. Como no hay BOS, no hay desplazamiento extra. Calcularlo para las 36 cabezas y mostrar la de mayor puntaje como mapa de calor (franja desplazada `N - 1` posiciones a la izquierda de la diagonal).
- **Detalle:** decidir si muestreamos de los 65 caracteres o solo de letras, para no salir demasiado de la distribución de entrenamiento. Repetir con varias semillas para que el resultado sea estable.
- **Contexto teórico:** una cabeza de inducción necesita al menos 2 capas: una cabeza anterior etiqueta cada posición con su carácter previo, y otra posterior usa esa etiqueta para encontrar la coincidencia y copiar lo que vino después (composición K). Mi modelo tiene 6 capas, así que es posible, pero **no está garantizado** que las haya desarrollado.

### 3. Demostrar la causa: ablación

- **Pregunta:** ¿esas cabezas causan el comportamiento, o solo coinciden con él?
- **Cómo:** `register_forward_hook` sobre `model.blocks[l].self_attention.heads[h]` (cada `Head` es su propio módulo) que devuelva `torch.zeros_like(output)`. Volver a medir la pérdida en la segunda copia. Considerar también mean ablation (reemplazar por la salida media) y explicar la diferencia si la usamos.
- **Control:** apagar una o varias cabezas al azar con puntaje bajo. El resultado esperado es que al apagar las cabezas de inducción desaparezca la ventaja de la segunda copia, y que con el control casi no cambie.
- **Mensaje de la charla:** el mapa de calor muestra *dónde mira* una cabeza, pero no prueba que eso cause la predicción. La ablación sí aporta evidencia causal.

### 4. Ver cómo se forma la predicción: logit lens

- **Pregunta:** ¿en qué capa "decide" el modelo el siguiente carácter?
- **Cómo:** capturar el residual stream después de los embeddings (token + posición) y después de cada uno de los 6 bloques (hook sobre `model.blocks[l]`), o sea 7 puntos. A cada uno aplicarle `model.layer_norm_final` y luego `model.lm_head`, como si el modelo terminara ahí. Tomar el top-1 (y quizás su probabilidad) por posición.
- **Qué mostrar:** una tabla o mapa de calor de capas × posiciones con el carácter predicho. Ejemplo: después de "ROMEO" las primeras capas dudan y las últimas ya predicen ":".
- **Limitación a mencionar:** el logit lens es útil pero frágil, porque las capas intermedias no siempre "hablan" en el mismo espacio que la última (la mejora conocida es el tuned lens, que no vamos a usar).

## Fuera de alcance (y por qué)

- **Circuitos QK/OV (sección 4 del notebook 1.2 de ARENA).** Consisten en leer desde los pesos, sin pasar texto, tablas de 65×65: QK ("si estoy en el carácter X, ¿cuánto miro al Y?") y OV ("si miro al X, ¿qué carácter hago más probable?"). Además se multiplican pesos de cabezas de capas distintas para probar la composición K. Esa matemática asume que el camino del embedding a la cabeza es una cadena de multiplicaciones de matrices, como en el modelo de juguete de ARENA (2 capas, solo atención, sin LayerNorm). Mi modelo rompe eso con LayerNorm antes de cada atención, MLPs que escriben en el residual y embeddings de posición sumados. Además tiene 6 capas.
  - **Opcional solo si sobra tiempo (~1 h):** la tabla OV de las cabezas de inducción, ignorando LayerNorm como aproximación, para ver si tiene diagonal (cabeza que copia). La proyección de cada cabeza es la rebanada `projection.weight[:, h*64:(h+1)*64]`.
- **Atribución directa a logits, SAEs, steering vectors:** fuera de alcance.
- **Cierre honesto de la charla:** una diapositiva de "lo que no demostré hoy y cómo se haría", mencionando los circuitos QK/OV.

## Plan B si no aparecen cabezas de inducción

Mostrar la parte de inducción con el modelo preentrenado de 2 capas y solo atención de ARENA (cargado con TransformerLens), y mantener en mi modelo los patrones de atención, el logit lens y la ablación de las cabezas que sí tengan un rol claro (por ejemplo, la de carácter anterior). La descripción enviada sigue siendo cierta en ese caso.

## Estructura de la charla

1. **Apertura:** la analogía con la neurociencia (medir qué se activa y ver qué pasa cuando algo deja de funcionar).
2. **Repaso rápido del transformer**, reutilizando material de mi charla anterior: embeddings, atención, residual stream, capas.
3. **El acertijo:** una secuencia aleatoria repetida dos veces; el modelo predice mucho mejor la segunda copia. ¿Cómo, si nunca vio esa secuencia?
4. **Mirar:** patrones de atención (análisis 1), idealmente con una frase del público.
5. **Hipótesis:** cabezas de inducción (análisis 2).
6. **Prueba:** ablación (análisis 3).
7. **Capa por capa:** logit lens (análisis 4).
8. **Cierre:** límites de lo mostrado, qué falta (QK/OV) y dónde seguir aprendiendo.

## Entregables

- `model.py` con los dos cambios mínimos y `main.py` guardando `model.pt`.
- Un módulo (por ejemplo `interp.py`) con: captura de patrones y mapas de calor, puntaje de inducción, ablación y logit lens.
- Un notebook de demo que corra de principio a fin sin errores en mi Mac. Precalcular lo pesado; la demo en vivo solo debería ejecutar inferencia.
- Las figuras exportadas para las diapositivas, por si la demo falla en vivo.

## Material de estudio que estoy siguiendo

- Guía "ARENA in 12 weeks", semana 3: arena.baseresearch.org/weeks/mech-interp (guía no oficial basada en ARENA 3.0).
- Notebook ARENA 1.2 "Intro to Mech Interp": secciones 1 y 2 completas; de la sección 3, solo hooks y ablación. Repositorio original: github.com/callummcdougall/ARENA_3.0 (`chapter1_transformer_interp`).
- nostalgebraist, "interpreting GPT: the logit lens".
- Anthropic, "A Mathematical Framework for Transformer Circuits" (solo para vocabulario: residual stream, QK/OV, composición).
- Neel Nanda, "Mechanistic Interpretability Quickstart Guide".

## Flujo de ramas

- `main` conserva la charla anterior: sus commits `[1.0]` a `[11.0]` construyen el transformer paso a paso. No se toca.
- `pysdq-2` es la base de trabajo para esta charla y hace las veces de `main` por ahora. Es un playground: los commits pueden quedar en cualquier orden.
- Al final crearé una rama nueva desde `main` con los commits reordenados para contar la charla. Por eso conviene que cada commit sea pequeño y haga una sola cosa, así será fácil reordenarlos con cherry-pick.
- Este `CLAUDE.md` es solo para trabajar con Claude Code; probablemente no forme parte de la rama final de la charla.
