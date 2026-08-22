---
title: "Question Answering con Transformers sobre normativa institucional de la Universidad de El Salvador"
subtitle: "Laboratorio No. 2 — Procesamiento de Lenguaje Natural"
author: "[TU NOMBRE COMPLETO] — [CARNÉ]"
date: "[FECHA DE ENTREGA]"
lang: es
papersize: letter
geometry: "top=1.9cm,bottom=1.9cm,left=2.1cm,right=2.1cm"
fontsize: 10pt
linestretch: 1.0
toc: true
toc-depth: 1
numbersections: true
colorlinks: true
linkcolor: RoyalBlue
urlcolor: RoyalBlue
---

# Portada

| | |
|:--|:--|
| **Universidad** | Universidad de El Salvador |
| **Facultad** | Facultad de Ingeniería y Arquitectura |
| **Escuela** | Escuela de Ingeniería de Sistemas Informáticos |
| **Curso** | [NOMBRE DEL CURSO DE ESPECIALIZACIÓN] — Procesamiento de Lenguaje Natural |
| **Laboratorio** | No. 2 — Question Answering utilizando Transformers |
| **Modalidad** | Individual |
| **Estudiante** | [TU NOMBRE COMPLETO] ([CARNÉ]) |
| **Docente** | [NOMBRE DEL DOCENTE] |
| **Fecha** | [FECHA DE ENTREGA] |
| **Repositorio** | [URL DEL REPOSITORIO GITHUB] |

# Introducción

## Problema abordado

La normativa académica de la Universidad de El Salvador está distribuida en varios
reglamentos independientes que suman más de setenta páginas de lenguaje jurídico. Un
estudiante que necesita saber cuántos ejemplares debe entregar de su trabajo de
graduación, o qué Coeficiente de Unidades de Mérito lo obliga a un programa de refuerzo,
debe primero identificar cuál de esos reglamentos regula su caso, abrirlo y localizar el
artículo aplicable. El problema no es de falta de información, sino de acceso: la
información existe, está publicada y es pública, pero recuperarla exige conocer de
antemano la estructura del corpus normativo.

Este laboratorio construye y evalúa un sistema capaz de responder preguntas en lenguaje
natural sobre ese corpus, indicando además el documento y el artículo de procedencia de
cada respuesta. Esa última exigencia no es accesoria: una respuesta sobre normativa que no
puede verificarse contra su fuente no es utilizable.

## Qué es Question Answering

Question Answering (QA) es la tarea de Procesamiento de Lenguaje Natural que consiste en
devolver la respuesta concreta a una pregunta formulada en lenguaje natural, en lugar de
devolver un conjunto de documentos donde esa respuesta podría estar. La diferencia con un
buscador tradicional es el tipo de salida y, por tanto, el reparto del trabajo:

| | Buscador tradicional | Sistema QA |
|:--|:--|:--|
| Entrada | Palabras clave | Pregunta en lenguaje natural |
| Salida | Documento o página | Fragmento exacto (un *span*) |
| Trabajo del usuario | Leer y localizar | Ninguno: recibe la respuesta |
| Mecanismo | Coincidencia léxica, índice inverso | Comprensión del contexto |
| Señal adicional | Ranking de relevancia | Confianza y posición en el texto |

En la variante **extractiva**, que es la de este trabajo, el sistema recibe un par
(contexto, pregunta) y devuelve un intervalo del propio contexto. No redacta: señala.
Esto tiene una consecuencia central para el dominio elegido: el sistema **no puede
inventar** una disposición normativa, porque solo puede copiar texto que ya está en el
reglamento. En contrapartida, tampoco puede sintetizar dos artículos en una respuesta.

## Importancia del PLN y objetivo general

El acceso a normativa institucional es un caso donde el PLN aporta valor inmediato y
medible: el corpus es estable y público, y el vocabulario del usuario difiere
sistemáticamente del del documento. Un estudiante pregunta por la "matrícula"; el
reglamento habla de "cuota de escolaridad". La búsqueda léxica falla precisamente ahí.

## Objetivo general del laboratorio

Implementar, medir y comparar sistemas de Question Answering extractivo en español sobre
normativa institucional de la Universidad de El Salvador, hasta construir un asistente
basado en recuperación aumentada (RAG) con búsqueda semántica sobre una base vectorial
FAISS, y documentar con evidencia experimental qué funciona, qué no, y por qué.

# Objetivos

## Objetivo general

Construir y evaluar experimentalmente un sistema de Question Answering extractivo en
español capaz de responder consultas sobre el corpus normativo de la Universidad de El
Salvador, citando la fuente de cada respuesta.

## Objetivos específicos

1. Implementar QA extractivo con modelos preentrenados de Hugging Face, tanto de forma
   manual —a partir de los *logits* del modelo— como mediante el objeto `pipeline`, y
   validar que ambas vías coinciden.
2. Caracterizar experimentalmente el `score` de confianza: qué mide, de qué depende y en
   qué condiciones deja de ser interpretable.
3. Comparar cuantitativamente varios modelos QA en español sobre tres contextos de
   naturaleza distinta, midiendo exactitud, F1, score y tiempo de inferencia.
4. Cuantificar el efecto del *chunking*, del solapamiento y del tamaño de fragmento sobre la
   calidad y el coste de las respuestas.
5. Implementar un sistema RAG completo —embeddings, FAISS, búsqueda semántica, Top-K y QA
   sobre los recuperados— y compararlo con la alternativa exhaustiva.
6. Construir el asistente de normativa UES y mejorarlo mediante experimentación sistemática
   sobre sus parámetros y su estrategia de fragmentación.
7. Documentar las limitaciones y distinguir con evidencia los modos de fallo del sistema.

# Fundamentos teóricos

## Question Answering y QA extractivo

Formalmente, un sistema QA extractivo recibe un contexto $C$ y una pregunta $Q$ y devuelve
un intervalo $C[i:j]$ con una medida de confianza. Variantes: **extractivo** (la respuesta
es subcadena literal del contexto), **abstractivo** (el modelo redacta, gana fluidez y
arriesga alucinación), **closed domain** (corpus dado, como este trabajo) y **open domain**
(cualquier tema, recuperando primero; RAG es la vía habitual para acercar un modelo
extractivo a ese escenario).

## Arquitectura Transformer

Los modelos usados son **codificadores** tipo BERT. Su elemento central es la
**autoatención**: cada token calcula un peso respecto a todos los demás de la secuencia, lo
que resuelve dependencias a distancia sin recurrencia. Para QA la entrada es
`[CLS] pregunta [SEP] contexto [SEP]`, y sobre la última capa se colocan **dos cabezas
lineales** que producen, para cada posición $t$, `start_logits[t]` y `end_logits[t]`. La
respuesta es el par $(i, j)$ con $i \le j$ que maximiza su combinación. Como la autoatención
tiene coste cuadrático en la longitud de la secuencia, estos modelos se entrenaron con una
ventana fija de **512 tokens**.

## Tokenización y modelos preentrenados

El *tokenizer* convierte texto en identificadores numéricos usando un vocabulario de
subpalabras (31 002 entradas en los modelos empleados). Una palabra ausente del
vocabulario se descompone en piezas marcadas con `##`. Produce además los
`token_type_ids`, que distinguen el segmento de la pregunta del del contexto —necesarios
para restringir la respuesta al contexto—. Se emplean modelos BETO
(`bert-base-spanish-wwm-cased`) afinados sobre corpus de QA en español.

## Score de confianza

El pipeline devuelve un `score` calculado como el producto de dos distribuciones softmax
independientes sobre las posiciones de la secuencia:

$$\text{score}(i,j) = \frac{e^{\text{start}_i}}{\sum_t e^{\text{start}_t}} \cdot \frac{e^{\text{end}_j}}{\sum_t e^{\text{end}_t}}$$

**No es una probabilidad calibrada de que la respuesta sea correcta.** Mide cuán
concentrada está la apuesta del modelo sobre un *span* concreto. Este trabajo cuantifica
tres consecuencias de esa definición.

**`top_k`.** Por defecto el pipeline devuelve un único *span*; con `top_k = n` devuelve los
$n$ mejores. Su utilidad es triple: diagnóstico (si la posición 1 falla y la 2 acierta, el
problema es de desempate y no de comprensión), robustez, y medida de ambigüedad a través del
margen entre el primer y el segundo candidato.

## Chunking, overlap, embeddings y búsqueda semántica

*Chunking* es la partición de un documento en fragmentos manejables; *overlap* es la
repetición de los últimos caracteres de un fragmento al inicio del siguiente, para que una
respuesta situada en el borde aparezca completa en al menos uno.

Un modelo de embeddings representa cada fragmento como un vector denso en un espacio donde
la proximidad corresponde a similitud de significado. Con vectores normalizados, el
producto interno coincide con la similitud coseno, acotada en $[-1, 1]$. Esto permite
recuperar un artículo sobre "cuota de escolaridad" a partir de una pregunta sobre
"matrícula", sin ninguna palabra en común.

**FAISS.** Biblioteca de búsqueda de vecinos más cercanos sobre vectores densos. Se usa
`IndexFlatIP`: producto interno con búsqueda **exhaustiva y exacta**. Los índices
aproximados (IVF, HNSW) ofrecen tiempo sublineal a cambio de pérdida de exactitud, y el
experimento de escalabilidad de este trabajo determina a partir de qué tamaño ese cambio
estaría justificado.

**RAG.** *Retrieval-Augmented Generation*, aquí en variante extractiva: antes de responder, se
recuperan por similitud semántica los $K$ fragmentos más relevantes, y el modelo de QA se
ejecuta solo sobre ellos. El número de inferencias por consulta pasa de ser proporcional
al tamaño del documento a ser constante.

# Herramientas y tecnologías

Python 3.11, PyTorch 2.13 (CPU), Transformers 4.57, Sentence Transformers 3.4,
FAISS 1.15 (CPU), pypdf 3.17, pandas 3.0, NumPy 2.4, Matplotlib 3.10, Jupyter y VS Code.

## Restricción de versión no negociable

`transformers` **5.x eliminó la tarea `question-answering` del objeto `pipeline`**.
Verificado: con la versión 5.15.1, `pipeline("question-answering", ...)` lanza
`KeyError: "Unknown task question-answering"`. Como todo el laboratorio se construye sobre
ese pipeline, `requirements.txt` fija la rama `>=4.44,<5.0`, y también
`sentence-transformers <4.0`, porque las versiones superiores arrastran `transformers` 5.x.
El notebook incluye una celda de guarda que detiene la ejecución con el comando de
corrección exacto si la versión instalada es incompatible, en lugar de fallar decenas de
celdas más adelante.

## Disponibilidad de los modelos

Los modelos `PlanTL-GOB-ES/roberta-base-bne-sqac` y
`PlanTL-GOB-ES/roberta-large-bne-sqac`, propuestos en el cuaderno original de la práctica,
**ya no son accesibles** en el Hub de Hugging Face: la API responde con error para ambos
identificadores. El notebook verifica por adelantado la disponibilidad de todos los
modelos que va a usar, de modo que un repositorio retirado se detecte antes de invertir
tiempo en un experimento y no a mitad de él.

## Corpus documental

| Documento | Páginas | Caracteres extraídos | Uso |
|:--|--:|--:|:--|
| Reglamento General de Procesos de Graduación | 5 | 19 560 | Documento extenso, 10 preguntas |
| Reglamento General de la Ley Orgánica | 22 | 89 417 | Corpus del asistente |
| Reglamento de la Gestión Académico-Administrativa | 46 | 179 572 | Proyecto RAG (≥ 20 páginas) |

Los tres son documentos oficiales públicos con capa de texto extraíble, verificado con
`pypdf`. Se incluyen en el repositorio por ser livianos y necesarios para reproducir los
experimentos. Los pesos de los modelos no se incluyen: se descargan de Hugging Face.

# Desarrollo de Question Answering

## Implementación manual y validación cruzada

Se implementó QA por dos vías. La **manual** carga el tokenizer y el modelo, ejecuta la
pasada hacia adelante, aplica softmax a los *logits* de inicio y fin, recorre las
combinaciones válidas restringidas al segmento del contexto y devuelve los mejores
*spans*. La **automática** usa el `pipeline` de Hugging Face.

Comparar ambas no es redundante: valida que la interpretación teórica del score y del
mecanismo de extracción coincide con lo que el pipeline hace internamente. Las respuestas
coinciden en las cuatro preguntas de prueba; los scores difieren ligeramente porque el
pipeline descarta el *span* nulo asociado a `[CLS]` y acota la longitud máxima de
respuesta, lo que renormaliza los valores.

# Experimentos iniciales

## Hallazgo: la ventana efectiva del pipeline no es 512

El `pipeline` de QA **no usa 512 tokens por defecto, sino `max_seq_len=384` con
`doc_stride=128`**. Cuando el contexto excede 384 tokens, el pipeline lo divide en ventanas
solapadas sin emitir advertencia alguna, y los scores del mismo *span* pueden acumularse
entre ventanas. Se reprodujo el caso extremo: sobre un contexto de 400 tokens, la pregunta
"¿Quién formuló el teorema CAP?" devuelve la respuesta correcta con `score = 1.7724`, un
valor imposible para una probabilidad. Fijando `max_seq_len=512` el contexto entra en una
sola ventana y el score vuelve a estar acotado en 0.8606.

Por eso **todas** las llamadas al pipeline en este trabajo fijan `max_seq_len=512` de
forma explícita. Un score mayor que 1 es la señal más clara de que el valor no puede
tratarse como probabilidad.

## Calidad del texto extraído del PDF

Antes de cualquier experimento hubo que resolver un problema que la práctica no anticipa:
los PDF de normativa UES presentan dos artefactos de maquetado que degradan tanto la
extracción como los embeddings.

**Encabezados y pies repetidos.** Se extrae página por página y se descarta toda línea
presente en al menos el 30 % de las páginas, más las líneas que solo contienen un número de
página. Detectarlas exige comparar **sin dígitos**: el encabezado lleva el número de
página pegado al texto (`…FINANCIERA66`, `…FINANCIERA67`), de modo que sin esa
normalización cada aparición parecería distinta.

**Palabras partidas por espacios espurios.** El extractor inserta espacios dentro de las
palabras: `Educ ación`, `q ue`, `tod o`. Se implementó una reparación basada en el
vocabulario del propio corpus: dos piezas adyacentes se unen cuando la forma unida existe
en el corpus **y**, además, o bien una de las piezas es rara (frecuencia ≤ 3), o bien la
forma unida es al menos el doble de frecuente que la más frecuente de las piezas. La
segunda condición es la que recupera casos como `q` + `ue`, donde ambas piezas aparecen
varias veces pero `que` es dos órdenes de magnitud más frecuente.

A esas dos se añadió una tercera, la **letra suelta**: en español solo `a`, `e`, `o`, `u` e
`y` son palabras de una letra, así que cualquier otra letra aislada es casi con seguridad un
fragmento. Es la que recupera `Investigació` + `n`, `Salvado` + `r` y `Di` + `rectiva`
—casos que llegaron a aparecer como respuestas literales del asistente, `"la Junta Di
rectiva"` y `"Universidad de El Salvado r"`—. Lleva dos salvaguardas: se excluye el marcador
de enumeración legal, porque sin ella `"...; y g)"` se uniría en `"yg)"`, y se exige que la
forma unida aparezca al menos dos veces, para no fabricar no-palabras. Fue necesario además
**tolerar la puntuación**: sin ello `Investigació n.` y `Salvado r,` quedaban sin reparar,
porque `n.` y `r,` no son palabras puras.

Una auditoría del conjunto completo de uniones aplicadas no encontró falsos positivos más
allá de dos casos residuales de una ocurrencia cada uno.

**El impacto de esta corrección resultó ser mayor de lo esperado**, y merece destacarse
como resultado en sí mismo: al reparar el texto, la exactitud sobre el documento de cinco
páginas subió del 60 % al 90 %, y la conclusión sobre el efecto del solapamiento **cambió
de signo**. Es la demostración más directa de que la calidad del texto de entrada
condiciona el techo de todo el sistema.

Un detalle de implementación que resultó decisivo: la reparación **no** puede hacerse con
un `re.sub` sobre un patrón de pares. Al ser la sustitución no solapada, el motor consume
la primera pieza de un par que sí debía unirse —evalúa `("curriculares", "q")`, lo
descarta, y ya no llega a evaluar `("q", "ue")`—. La versión final recorre el texto como
secuencia de piezas y separadores y vuelve a evaluar la misma posición tras cada fusión, lo
que además recompone palabras partidas en tres trozos.

| Documento | Páginas | Líneas de plantilla eliminadas | Palabras recompuestas | Ruido residual |
|:--|--:|--:|--:|--:|
| Procesos de Graduación | 5 | 5 | 187 | 0,000 % |
| Ley Orgánica | 22 | 21 | 337 | 0,133 % |
| Gestión Académico-Administrativa | 46 | 46 | 43 | 0,280 % |

**Lo que no se corrigió, y por qué.** En algunos puntos el encabezado aparece en la misma
línea que el contenido, partiendo una palabra: `"…es el órgano co -REGLAMENTO GENERAL DE
LA LEY ORGÁNICA… legiado…"`. El filtrado por líneas no lo alcanza porque esa línea es
única. Se implementó y se probó una eliminación basada en secuencias de palabras en
mayúsculas repetidas entre páginas, pero ese criterio también borraba texto legítimo en
mayúsculas —los encabezamientos de los acuerdos, del tipo `"LA ASAMBLEA GENERAL
UNIVERSITARIA DE LA UNIVERSIDAD DE EL SALVADOR, CONSIDERANDO:"`—, por lo que se descartó:
**perder contenido es peor que conservar ruido**. El residual se mide en lugar de
silenciarse, y no supera el 0,3 % del texto en el peor caso.

Que este ruido no es inocuo se comprueba en los resultados: el asistente llegó a devolver
`"VADOR3"` como respuesta a una pregunta sobre los órganos colegiados de la Universidad —un
fragmento de encabezado incrustado, no contenido normativo.

# Actividad de laboratorio: contexto propio

## Diseño

Se eligió como tema **bases de datos relacionales**, dentro del ámbito de la Ingeniería de
Sistemas Informáticos. El contexto (296 palabras, 400 tokens) se redactó deliberadamente
con tres clases de información distintas, para que el experimento fuera informativo en
lugar de limitarse a confirmar que el modelo funciona:

| Clase | Ejemplos | Dificultad esperada |
|:--|:--|:--|
| Datos puntuales | `Edgar Frank Codd`, `1970`, `SQL`, `Eric Brewer` | Baja: *span* corto y delimitado |
| Enumeraciones | Las cuatro propiedades ACID, árboles B+ | Media: hay que decidir dónde termina la lista |
| Definiciones | Qué exige la tercera forma normal, qué asegura la atomicidad | Alta: el *span* es una cláusula larga |

La hipótesis a contrastar era que el score decrece al pasar de datos puntuales a
definiciones, porque el modelo tiene más posiciones plausibles donde cerrar la respuesta.

## Métrica de evaluación

Se registran **dos** métricas por respuesta, y esta decisión es tan relevante como el
modelo elegido:

- **Exactitud binaria**: coincidencia de subcadena normalizada (minúsculas, sin tildes,
  sin puntuación). Acepta `"la integridad referencial"` frente a `"integridad
  referencial"`. Responde a: ¿sirve la respuesta tal cual?
- **F1 al estilo SQuAD**: solapamiento de conjuntos de tokens normalizados. Responde a:
  ¿cuánto se acercó? La binaria por sí sola penaliza igual una respuesta completamente
  equivocada y una que acierta el 80 % de una cláusula larga.

## Resultados

**Exactitud 100 % (10 de 10), F1 medio 0,928, score medio 0,72.**

| Clase de información | Preguntas | Score medio | Longitud media del *span* |
|:--|--:|--:|--:|
| Dato puntual | 4 | 0,910 | 8,5 caracteres |
| Enumeración | 3 | 0,700 | 27,7 caracteres |
| Definición | 3 | 0,486 | 49,0 caracteres |

![Confianza del modelo por pregunta sobre el contexto propio](../results/graficos/b3_scores_contexto_propio.png){width=57%}

La hipótesis se confirma con precisión notable, y la tabla anterior es la evidencia
central: el score cae monótonamente de 0,910 a 0,486 al pasar de datos puntuales a
definiciones, mientras la longitud del *span* crece de 8,5 a 49 caracteres. Las diez
respuestas son correctas. El score mide **nitidez del span**, no veracidad: cuando la
respuesta correcta es una cláusula subordinada larga, el modelo acierta pero duda de dónde
cerrar, y el score refleja esa duda y no un error.

El caso que un umbral de confianza no puede filtrar es la respuesta **incorrecta con score
alto**. En este contexto no se produjo ninguno; sí se produce más adelante, sobre el
corpus normativo, y es el modo de fallo que hay que vigilar en producción.

# Análisis del score y uso de `top_k`

## De qué depende el score

Se diseñó un experimento controlado: se mantiene fija la pregunta y la frase que contiene
la respuesta, y se alarga el contexto añadiendo texto irrelevante. La respuesta devuelta
es la misma y es correcta en todas las filas, pero el score decae al crecer el contexto.

![El score de una misma respuesta correcta decae al crecer el contexto](../results/graficos/b4_score_vs_longitud.png){width=57%}

La causa es estructural, no un defecto del modelo: el score es el producto de dos softmax
**sobre las posiciones de la secuencia**. Al añadir tokens crece el denominador de ambas y
la masa de probabilidad se reparte entre más candidatos.

De aquí se deriva una regla que se respeta en todo el trabajo: **los scores solo son
comparables entre contextos de longitud similar**. Por eso en los experimentos de chunking
todas las comparaciones se hacen con fragmentos del mismo tamaño.

## Utilidad de `top_k`

Con `top_k = 5` sobre las diez preguntas del contexto propio, las diez respuestas correctas
ya estaban en la posición 1, de modo que `top_k` no recuperó ninguna respuesta adicional.
Ese resultado no lo hace inútil: el **margen** entre el primer y el segundo candidato
funciona como medida de ambigüedad. Márgenes de 0,94–0,97 en los datos puntuales indican
respuestas nítidas; el margen de 0,35 en `"¿Qué asegura la atomicidad?"` indica que el
modelo está dudando entre dos lecturas del mismo texto.

## Preguntas sin respuesta y umbral de confianza

Un modelo extractivo **no puede abstenerse por diseño**: ante una pregunta cuya respuesta
no está en el contexto devuelve igualmente un *span*. Se comprobó con cinco preguntas
deliberadamente ajenas al contexto. El umbral es el mecanismo para suplir esa carencia, y
se eligió con datos en lugar de fijarlo a mano: se barren umbrales y se mide la exactitud
de la decisión aceptar/rechazar sobre las quince preguntas (diez contestables, cinco no).

![Separación de los dos grupos por score y elección del umbral](../results/graficos/b4_umbral_confianza.png){width=57%}

Los umbrales de 0,05 a 0,40 clasifican correctamente los quince casos. Cuando varios
umbrales empatan forman un **tramo óptimo**, y tomar el primero elegiría su extremo
inferior, que es la opción menos robusta. Se toma la mediana del tramo.

## La escala del score depende del modelo

Este punto es fácil de pasar por alto y produce un error silencioso. Al seleccionar un
modelo distinto tras la comparación, el umbral calibrado quedó obsoleto: sobre las mismas
quince preguntas, el nuevo modelo produce un score medio de **0,5964** en las contestables
y **0,0004** en las que no tienen respuesta, una separación mucho más limpia pero en otra
escala. El tramo óptimo se desplazó a 0,01–0,23 y el umbral pasó de 0,20 a **0,12**.

Un umbral heredado de otro modelo no falla con un error: simplemente abstiene o acepta mal.
Por eso el notebook recalibra explícitamente tras la selección del modelo.

\newpage

# Comparación de modelos QA

## Modelos comparados

| Etiqueta | Identificador | Afinado en |
|:--|:--|:--|
| BETO-SQuAD2 (mrm8488) | `mrm8488/bert-base-spanish-wwm-cased-finetuned-spa-squad2-es` | SQuAD2 traducido |
| BETO-SQuAD2 (MMG) | `MMG/bert-base-spanish-wwm-cased-finetuned-squad2-es` | SQuAD2-es |
| BETO-SQAC (MMG) | `MMG/bert-base-spanish-wwm-cased-finetuned-sqac` | SQAC (nativo en español) |
| BETO-SQuAD2 "distill" | `mrm8488/distill-bert-base-spanish-wwm-cased-finetuned-spa-squad2-es` | SQuAD2 traducido |

## Dos hallazgos previos a la comparación

**Las etiquetas del cuaderno original no corresponden a las arquitecturas.** Los nombres
*RoBERTa-BNE*, *BETO-XQuAD* y *BETO-SQuAD* sugieren arquitecturas distintas, pero los
identificadores efectivamente disponibles son todos BETO (`bert-base-spanish-wwm-cased`);
ninguno es RoBERTa. Mantener esas etiquetas habría llevado a atribuir a la arquitectura un
efecto que corresponde al afinado.

**El modelo con prefijo `distill-` no está destilado.** Se verificó la configuración real
de los cuatro modelos antes de compararlos, en lugar de deducirla del nombre:

| Modelo | Tipo | Capas | Cabezas | Dim. oculta | Parámetros | Vocabulario |
|:--|:--|--:|--:|--:|--:|--:|
| Los cuatro | `bert` | 12 | 12 | 768 | 109,3 M | 31 002 |

Son **idénticos**. El prefijo del nombre es engañoso, y la única variable entre los cuatro
es el proceso de afinado. Si se hubiera aceptado el nombre como especificación, cualquier
diferencia de velocidad se habría explicado con una causa inexistente.

## Metodología de medición del tiempo

Una primera versión del experimento cronometraba una sola inferencia por pregunta y
arrojaba diferencias de hasta **8×** entre modelos que son arquitectónicamente idénticos.
Ese resultado era un artefacto: la primera inferencia de un modelo recién cargado paga
inicialización diferida. La versión final ejecuta una inferencia de calentamiento que se
descarta y toma la **mediana** de tres mediciones. Con esa metodología las diferencias
desaparecen, como debe ser: el tiempo deja de ser un criterio de selección y se convierte
en un control de que la medición es correcta.

## Diseño y resultados

Cada modelo se evaluó sobre tres contextos de naturaleza distinta —normativa real de la
UES, texto técnico sobre IA y redes neuronales, y la introducción del artículo
"Aprendizaje profundo" de Wikipedia en español— con 17 preguntas en total.

| Modelo | Exactitud | F1 medio | Score medio | Tiempo (s) |
|:--|--:|--:|--:|--:|
| BETO-SQuAD2 (MMG) | 100,0 % | 0,9258 | 0,4720 | 0,235 |
| BETO-SQuAD2 "distill" | 100,0 % | 0,8912 | 0,4642 | 0,245 |
| BETO-SQuAD2 (mrm8488) | 94,1 % | 0,8881 | 0,3897 | 0,244 |
| BETO-SQAC (MMG) | 94,1 % | 0,8856 | 0,7841 | 0,236 |

Los cuatro tiempos caen en 0,235–0,245 s, un rango del 4 %: exactamente lo que cabe esperar
de modelos idénticos medidos correctamente.

Desglose por contexto (exactitud):

| Modelo | Normativa UES | Técnico (IA/RNA) | Wikipedia (es) |
|:--|--:|--:|--:|
| BETO-SQuAD2 (MMG) | 100,0 % | 100,0 % | 100,0 % |
| BETO-SQuAD2 "distill" | 100,0 % | 100,0 % | 100,0 % |
| BETO-SQuAD2 (mrm8488) | 83,3 % | 100,0 % | 100,0 % |
| BETO-SQAC (MMG) | 83,3 % | 100,0 % | 100,0 % |

![Exactitud por modelo y tipo de contexto](../results/graficos/b5_exactitud_modelos.png){width=57%}

![Confianza media y coste por consulta](../results/graficos/b5_score_tiempo_modelos.png){width=57%}

# Experimentos con diferentes contextos

Los resultados anteriores agregan los tres contextos. Esta sección los separa, porque es
donde se comprueba si el mejor modelo sigue siendo el mismo al cambiar de dominio, tal como
pide la actividad.

**Segundo contexto (Bases de Datos / IA / Redes Neuronales / Ciencia de Datos).** Texto de
234 palabras redactado sobre aprendizaje automático, retropropagación, funciones de
activación, sobreajuste, validación cruzada, bases vectoriales y la arquitectura
Transformer, con seis preguntas. Es el contexto de dificultad intermedia: vocabulario
técnico pero sintaxis declarativa.

**Artículo de Wikipedia en español.** Se usó la introducción de *Aprendizaje profundo*,
obtenida mediante la API de MediaWiki (`action=query&prop=extracts&explaintext=1`) y
guardada en `data/wikipedia_aprendizaje_profundo.txt` junto con su URL, licencia CC BY-SA y
fecha de descarga, de modo que el notebook sea reproducible sin depender de la red. Se
formularon **cinco preguntas** sobre ese texto. Es el contexto más favorable de los tres:
oraciones declarativas cortas y respuestas delimitadas.

**Contexto normativo real.** El artículo 4 del Reglamento General de Procesos de Graduación,
con seis preguntas. Es el más exigente: cláusulas largas con subordinación, respuestas que a
menudo son enumeraciones numeradas, y ruido de extracción residual.

La conclusión de esta comparación cruzada es que **un ranking obtenido con un solo texto no
es transferible**. El desglose por contexto está en la tabla del notebook (celda 5.10) y en
`results/comparacion_modelos.csv`, que contiene las 68 evaluaciones individuales.

## Análisis comparativo

**Qué explica las diferencias.** No la arquitectura, que es idéntica, sino el corpus de
afinado. El caso más ilustrativo es BETO-SQAC: obtiene el score medio más alto con
diferencia (0,784 frente a 0,39–0,47 de los demás) y a la vez una de las exactitudes más
bajas. Es la demostración más limpia de que **el score no mide corrección**: un modelo
afinado sobre un corpus nativo en español produce apuestas más concentradas, lo que se
traduce en scores altos, sin que eso implique acertar más.

**Dónde se produce la única diferencia.** El desglose por contexto lo localiza con
precisión: los cuatro modelos aciertan el 100 % en el contexto técnico y en el de
Wikipedia, y toda la diferencia se concentra en el **contexto normativo**, donde dos
modelos bajan al 83,3 %. Es decir, la comparación solo discrimina en el dominio difícil.
Un ranking obtenido únicamente con Wikipedia habría declarado los cuatro modelos
equivalentes.

**Modelo seleccionado.** BETO-SQuAD2 (MMG), por exactitud (100 %) y F1 (0,9219). Es el
que se usa en el resto del trabajo.

**Qué características debe tener un buen modelo QA para este proyecto.** A partir de lo
medido: haber sido afinado sobre un corpus de QA en el idioma objetivo; producir *spans*
con límites estables en oraciones largas; mantener el score bajo cuando la respuesta no
está presente, para que el umbral funcione; y tener un coste por consulta compatible con
la latencia objetivo, ya que en el enfoque de chunking ese coste se multiplica por el
número de fragmentos.

# Question Answering sobre documentos extensos

## Hallazgo central: el pipeline no trunca

La justificación habitual del chunking es que, si el contexto excede el límite del modelo,
el resto queda truncado y es invisible. **Se comprobó, y es falso.**

Prueba: se pregunta por un dato situado al **96 % del documento** (la cláusula de vigencia,
carácter 18 683 de 19 560, en un documento de 3 953 tokens frente a una ventana de 512).

| Condición | Respuesta | Score |
|:--|:--|--:|
| Documento completo al pipeline | `ocho días después de su publicación en el Diario Oficial` | 0,5699 |
| Truncamiento real a 512 tokens | `74 / 99 - 2001` | 0,0139 |

El pipeline **desliza una ventana** de `max_seq_len` con paso `doc_stride` por todo el
contexto, evalúa cada ventana y devuelve el mejor *span*. Es decir, ya implementa chunking
internamente. Con truncamiento real, la misma pregunta falla.

Este hallazgo obligó a reescribir la justificación del bloque. El chunking explícito no
sirve para evitar un truncamiento inexistente; compra tres cosas distintas:

1. **Trazabilidad.** El ventaneo interno es opaco: devuelve un *span* y su posición, pero
   no de qué unidad documental proviene. Con fragmentos propios se les asocia documento y
   artículo, y se puede **citar la fuente**.
2. **Recuperación.** No se puede indexar en una base vectorial lo que no se ha
   fragmentado. Sin fragmentos propios no hay RAG.
3. **Control del coste.** Sobre fragmentos propios se puede decidir **cuáles** evaluar.

## Resultados sobre el documento de cinco páginas

Diez preguntas distribuidas deliberadamente por todo el articulado, de modo que ninguna
estrategia pudiera acertar por el simple hecho de que las respuestas estuvieran al
principio.

| Estrategia | Fragmentos | Exactitud | F1 medio | Score medio | Tiempo/pregunta |
|:--|--:|--:|--:|--:|--:|
| Documento completo (ventaneo interno) | — | **90,0 %** | 0,8106 | 0,4299 | 4,44 s |
| Chunking explícito sin overlap | 40 | 80,0 % | 0,6931 | 0,1408 | 4,07 s |
| Chunking explícito con overlap 100 | 49 | **90,0 %** | 0,8598 | 0,1957 | 5,10 s |

![Coste y beneficio del solapamiento](../results/graficos/b6_overlap_costo_beneficio.png){width=57%}

# Evaluación del overlap

## El efecto del solapamiento y su fragilidad

Con el texto reparado, el solapamiento **mejora** la exactitud del chunking explícito:
90,0 % frente a 80,0 %, y el F1 medio sube de 0,693 a 0,860. Su coste es proporcional y
seguro: 49 fragmentos frente a 40 (+22 %) y 5,10 s frente a 4,07 s por pregunta (+25 %).

Conviene detenerse aquí, porque este resultado ilustra algo más importante que el propio
resultado. **En una iteración anterior de este mismo trabajo, con el texto sin reparar por
completo, el solapamiento empeoraba la exactitud (60 % → 50 %).** La explicación de aquel
comportamiento era razonable: más fragmentos son más oportunidades de que uno equivocado
gane por score máximo. Al mejorar la calidad del texto, la conclusión se invirtió.

Con diez preguntas, una diferencia de un punto de acierto son diez puntos porcentuales, y
el signo de una conclusión puede depender de un preprocesamiento. Lo que sí queda
establecido con solidez, porque se observa en ambas iteraciones, es la **fragilidad del
criterio de selección por score máximo**: elige el fragmento donde el modelo está más
seguro, no el que contiene la respuesta correcta. El caso persistente es la pregunta por la
duración del proceso de graduación, cuya respuesta correcta es "entre 6 meses y un año"
(artículo 15) y donde gana un fragmento que habla de la duración de la *calidad de
egresado* —"tres años", artículo 4—, con score 0,877. Falla en las dos iteraciones y en las
tres estrategias.

## El chunking explícito no mejora la calidad, y eso es el resultado

La línea base —entregar el documento completo y dejar que el pipeline ventanee— alcanza el
90,0 %, exactamente lo mismo que el chunking explícito con solapamiento, y con un F1 muy
próximo. La conclusión correcta no es que el chunking sea inútil, sino que **su valor no
está en la precisión**: está en la trazabilidad, en poder indexar y en controlar el coste,
que son cosas que la línea base no ofrece.

## Tamaño de fragmento

![Exactitud y coste según el tamaño de fragmento](../results/graficos/b6_tamano_fragmento.png){width=57%}

Las dos fuerzas son opuestas. Fragmentos pequeños concentran el score —menos posiciones
candidatas— pero corren más riesgo de partir la respuesta y multiplican las llamadas al
modelo. Fragmentos grandes conservan mejor el contexto de una cláusula jurídica larga y
diluyen el score. No existe un tamaño universalmente óptimo; existe un óptimo por
documento.

## La limitación de fondo

El coste crece **linealmente** con el tamaño del documento: cada consulta exige una pasada
del modelo por cada fragmento. Sobre las 46 páginas del proyecto final son 450 inferencias
por pregunta, medidas en 45,2 s. Esto es lo que motiva RAG.

# Sistema RAG con FAISS

## Arquitectura implementada

```
Documento → 1. Fragmentación        → N fragmentos
          → 2. Modelo de embeddings → N vectores densos (384 dim)
          → 3. Índice FAISS         → base vectorial

Pregunta  → 4. Embedding de la pregunta  → 1 vector
          → 5. Búsqueda semántica FAISS  → similitudes coseno
          → 6. Recuperación Top-K        → K fragmentos (K ≪ N)
          → 7. QA sobre esos K           → respuesta + score + fuente
```

## Elección del índice

`IndexFlatIP` sobre vectores normalizados: con norma 1, el producto interno **es** la
similitud coseno, acotada en $[-1,1]$ e interpretable directamente. `IndexFlatL2` daría
distancias euclídeas, correctas pero menos legibles. "Flat" implica búsqueda exhaustiva y
exacta; con 450 fragmentos la búsqueda tarda ~20 ms, de modo que un índice aproximado solo
introduciría pérdida de exactitud sin ganancia apreciable.

Métricas de la base vectorial: 450 fragmentos, dimensión 384, tiempo de codificación del
corpus 12,2 s, tiempo de indexación 0,35 ms, memoria 0,66 MB.

## RAG frente a chunking exhaustivo

Mismo documento, mismas diez preguntas, mismos fragmentos. La única diferencia es si se
ejecuta QA sobre todos los fragmentos o solo sobre los $K$ recuperados.

| Enfoque | Inferencias/pregunta | Exactitud | F1 medio | Tiempo/pregunta |
|:--|--:|--:|--:|--:|
| Chunking exhaustivo | 450 | 60,0 % | 0,5136 | 45,00 s |
| RAG con FAISS, K=3 | 3 | 40,0 % | 0,5397 | 0,36 s |

![Coste y exactitud de los dos enfoques](../results/graficos/b7_rag_vs_chunking.png){width=57%}

**Reducción de inferencias: 150×. Aceleración medida: 126×. Coste: 20 puntos de
exactitud.**

Nótese que el F1 medio de RAG es incluso ligeramente **superior** (0,540 frente a 0,514):
cuando acierta, se acerca más a la respuesta esperada. Lo que pierde es en aciertos plenos,
y la causa es el nuevo modo de fallo que introduce: **si la recuperación falla, el QA no
puede acertar**. Un fragmento que no llega al Top-K es tan invisible para el modelo como si
no existiera. Con $K=3$ y la configuración por defecto, RAG es 126 veces más rápido y
menos exacto; el experimento 4 muestra que ese déficit se cierra subiendo $K$.

## Diagnóstico de los dos modos de fallo

La columna de similitud es el instrumento que permite distinguirlos. Una respuesta
incorrecta con **similitud baja** indica fallo de recuperación; con **similitud alta**
indica que el fragmento correcto se recuperó y fue el QA el que falló. Son averías
distintas y se arreglan de forma distinta: la primera subiendo $K$ o cambiando el modelo
de embeddings; la segunda cambiando el modelo de QA o el criterio de selección.

En la evaluación de RAG con $K=3$, siete de diez preguntas quedaron por debajo del umbral y
el sistema se abstuvo, con scores del orden de 0,001–0,02: el modelo no encontró un *span*
defendible en los fragmentos que se le dieron. La similitud media fue 0,644, es decir que
se recuperó texto temáticamente relacionado pero no el artículo que contenía la respuesta.
Eso apunta a fallo de **recuperación**, no de extracción, y el experimento 4 lo confirma:
subiendo $K$ de 3 a 5 la exactitud pasa del 40 % al 50 % sin tocar el modelo de QA.

# Proyecto final: asistente de normativa UES

## Versión 1

Corpus de los tres reglamentos, fragmentación de longitud fija (500 caracteres, overlap
100), 722 fragmentos, $K = 5$, con metadatos de documento y artículo para citar la fuente,
y doble umbral de abstención: por similitud (pregunta ajena al corpus) y por score
(contexto pertinente pero sin *span* defendible).

| Métrica | Valor |
|:--|--:|
| Fragmentos indexados | 722 |
| Exactitud (mejor *span*) | 58,3 % |
| F1 medio | 0,613 |
| Documento citado correctamente | 50,0 % |
| Abstenciones (de 12) | 6 |
| Tiempo medio por consulta | 0,561 s |

![Diagnóstico del asistente: recuperación frente a extracción](../results/graficos/b8_diagnostico_asistente.png){width=57%}

El control con preguntas deliberadamente ajenas al corpus ("¿Cuál es la capital de
Japón?") funciona: el umbral de similitud las rechaza antes de invocar al modelo de QA.

## Análisis de errores de la versión 1

Los fallos se clasificaron por su causa, no por su síntoma:

- **Documento equivocado** (por ejemplo, la calificación mínima de graduación citada desde
  el Reglamento de Gestión Académico-Administrativa en lugar del de Graduación): fallo de
  recuperación. Ocurre porque los tres reglamentos comparten vocabulario, y un fragmento de
  otro documento puede parecerse más a la pregunta que el correcto.
- **Ruido de extracción en la respuesta**: la respuesta `"VADOR3"` a la pregunta por los
  órganos colegiados. Evidencia directa de que el ruido residual del PDF no es cosmético.
- **Cita de artículo aproximada**: en la versión 1 el artículo se deduce del último número
  que aparece antes del fragmento, heurística que falla cuando el propio texto cita
  artículos de otras leyes.

## Versión 2: fragmentación por artículo

La mejora identificada como prioritaria fue cambiar la **estrategia** de fragmentación en
lugar de seguir ajustando sus parámetros: en un reglamento, la unidad de significado no
son 500 caracteres, es el artículo. Se implementó `dividir_por_articulo`, que delimita
fragmentos por marcador de artículo y subdivide con solapamiento únicamente los artículos
que exceden 1 400 caracteres.

Combinada con los mejores parámetros hallados experimentalmente (modelo de embeddings
`distiluse-base-multilingual-cased-v1` y $K = 10$):

| Versión | Fragmentos | Exactitud | F1 medio | Documento citado | Tiempo |
|:--|--:|--:|--:|--:|--:|
| v1: longitud fija, K=5, MiniLM | 722 | 58,3 % | 0,613 | 50,0 % | 0,561 s |
| v2: por artículo, K=5, DistilUSE | 501 | **66,7 %** | **0,662** | **83,3 %** | 0,687 s |

**+8,4 puntos de exactitud, +0,049 de F1 y +33,3 puntos en cita correcta de la fuente**,
con un 31 % menos de fragmentos indexados y solo un 22 % más de tiempo por consulta.

La mejora en exactitud es de una sola pregunta y, con doce, no es concluyente por sí sola.
La mejora en **cita de la fuente** sí lo es, y es además la que importa más en este dominio:
pasa de la mitad a cinco sextos, y no por azar, sino porque el artículo dejó de deducirse
por heurística.

Además del efecto en las métricas, hay un beneficio que no depende de ellas: la cita del
artículo pasa de deducirse por heurística a ser **exacta por construcción**, porque el
número de artículo es lo que delimita el fragmento. Para un asistente de normativa, donde
una respuesta sin referencia verificable no sirve, eso importa por sí solo.

## Limitaciones del asistente

1. **La abstención depende de dos umbrales fijos**, calibrados con quince preguntas. Con un
   corpus mayor habría que recalibrarlos con un conjunto de validación propio.
2. **El QA extractivo no puede sintetizar entre artículos.** Si la respuesta completa exige
   combinar dos artículos de dos reglamentos, el sistema devuelve el *span* de uno solo.
   Ningún valor de $K$ arregla eso: es una limitación del enfoque, no de la recuperación.
3. **Los reglamentos incluyen reformas y derogatorias.** El corpus contiene artículos
   marcados como derogados y notas de reforma; el asistente puede devolver texto vigente y
   texto derogado sin distinguirlos, lo que en normativa es un error con consecuencias
   reales.
4. **El techo lo marca la calidad del texto extraído**, como demuestra la respuesta
   `"VADOR3"`.

## Mejoras propuestas, por relación coste-beneficio

1. **Recuperación híbrida**: combinar similitud densa con BM25 léxico. La búsqueda
   semántica falla justamente donde el léxico acierta: siglas y valores exactos como *CUM*,
   *PERA*, *NPE* o *6.0*. Es la mejora con mayor retorno esperado sobre los errores
   observados.
2. **Reordenamiento con un *cross-encoder***: recuperar un $K$ mayor y reordenar puntuando
   cada par pregunta-fragmento conjuntamente. Ataca directamente el modo de fallo en que el
   fragmento correcto se recupera pero no queda primero, y permitiría bajar $K$ de nuevo
   para recuperar latencia.
3. **Sustituir la selección por score máximo** por un criterio combinado de score y
   similitud. El caso "tres años" frente a "entre 6 meses y un año" muestra que el score
   solo no basta.
4. **Marcar el estado de vigencia en los metadatos**, detectando en la indexación las
   marcas de derogatoria y reforma.
5. **Modelo generativo sobre los fragmentos recuperados**: permitiría sintetizar varios
   artículos, a cambio de asumir riesgo de alucinación. Por eso la cita de la fuente
   pasaría de recomendable a imprescindible.

# Experimentos adicionales

Todos sobre el mismo documento de 46 páginas y las mismas diez preguntas, con una función
de evaluación única para que las cifras sean comparables entre experimentos.

## Experimento 1 — Modelo de embeddings

| Modelo | Dimensión | Exactitud | F1 medio | Codificación del corpus |
|:--|--:|--:|--:|--:|
| `paraphrase-multilingual-MiniLM-L12-v2` | 384 | 40,0 % | **0,5397** | 12,2 s |
| `distiluse-base-multilingual-cased-v1` | 512 | **50,0 %** | 0,5254 | 20,6 s |

El modelo alternativo gana 10 puntos de exactitud —una pregunta— y pierde ligeramente en
F1, a cambio de un 68 % más de tiempo de codificación, coste que se paga una sola vez por
indexación. Las dos métricas apuntan en direcciones distintas, lo que con diez preguntas
significa que la diferencia no es concluyente.

**Advertencia metodológica:** la similitud media **no** es comparable entre modelos
distintos (0,673 frente a 0,395). Cada espacio vectorial tiene su propia escala de coseno,
y un valor más alto no significa mejor recuperación. Lo comparable es la exactitud final.

## Experimento 2 — Tamaño de fragmento

| Tamaño | Fragmentos | Tokens/fragmento | Exactitud | F1 medio | Tiempo QA |
|--:|--:|--:|--:|--:|--:|
| 300 | 899 | 61 | **50,0 %** | **0,5856** | 251 ms |
| 500 | 450 | 100 | 40,0 % | 0,5397 | 324 ms |
| 800 | 257 | 159 | 40,0 % | 0,5104 | 476 ms |

Aquí sí hay una tendencia coherente en las dos métricas: al reducir el fragmento mejoran
exactitud y F1. Y es la única configuración que además **abarata** el QA, porque cada
fragmento recuperado es más corto: 251 ms frente a 476 ms. El tiempo de QA crece
linealmente con el tamaño del fragmento, y esa relación sí es sistemática.

## Experimento 3 — Solapamiento

| Solapamiento | % | Fragmentos | Redundancia | Exactitud | F1 medio |
|--:|--:|--:|--:|--:|--:|
| 0 | 0 % | 360 | 1,000 | 30,0 % | 0,4055 |
| 50 | 10 % | 400 | 1,111 | 30,0 % | 0,3822 |
| 100 | 20 % | 450 | 1,250 | **40,0 %** | **0,5397** |
| 200 | 40 % | 599 | 1,665 | 30,0 % | 0,4255 |

El óptimo está en el 20 %, y subir al 40 % empeora. La interpretación es que el
solapamiento excesivo llena el Top-K de fragmentos casi idénticos entre sí: en lugar de
recuperar tres pasajes distintos, se recuperan tres ventanas del mismo pasaje, y se pierde
diversidad. La columna de redundancia cuantifica además el precio: con solapamiento 200 se
indexa un 66 % más de texto del que tiene el documento, y ese sobrecoste se paga en
codificación, en memoria y en cada consulta.

## Experimento 4 — Valor de K

| K | Exactitud | F1 medio | Tiempo búsqueda | Tiempo QA |
|--:|--:|--:|--:|--:|
| 1 | 20,0 % | 0,3322 | 20,2 ms | 111 ms |
| 2 | 20,0 % | 0,3170 | 19,1 ms | 213 ms |
| 3 | 40,0 % | 0,5397 | 19,9 ms | 333 ms |
| 5 | **50,0 %** | **0,6197** | 20,3 ms | 543 ms |
| 10 | 40,0 % | 0,5197 | 19,5 ms | 1 099 ms |
| 20 | 40,0 % | 0,4414 | 20,3 ms | 2 271 ms |

Es el experimento con la conclusión operativa más clara, y confirma el diagnóstico de la
sección anterior: **el problema de RAG con $K=3$ era de recuperación, no de extracción**.
Subiendo a $K=5$ la exactitud pasa del 40 % al 50 % sin tocar el modelo de QA.

Pero la curva **no es monótona**: a partir de $K=5$ empeora. Con más fragmentos, el
criterio de score máximo tiene más candidatos entre los que equivocarse, y el efecto neto
se vuelve negativo. Es el mismo mecanismo que en el chunking exhaustivo, ahora dentro de
RAG. El tiempo de búsqueda es esencialmente constante —FAISS devuelve $K$ vecinos al mismo
coste— mientras que el tiempo de QA crece linealmente en $K$. Por tanto el $K$ recomendable
no es "el mayor posible" sino un óptimo intermedio: aquí, 5.

## Experimento 5 — Tamaño de la base vectorial

| Vectores | Memoria | Tiempo de búsqueda | Búsquedas/segundo |
|--:|--:|--:|--:|
| 500 | 0,73 MB | 0,018 ms | 56 000 |
| 1 000 | 1,46 MB | 0,032 ms | 31 000 |
| 5 000 | 7,32 MB | 0,314 ms | 3 200 |
| 20 000 | 29,3 MB | 1,709 ms | 585 |
| 50 000 | 73,2 MB | 6,060 ms | 165 |
| 100 000 | 146,5 MB | 13,459 ms | 74 |

`IndexFlatIP` hace búsqueda exhaustiva, así que el tiempo crece linealmente con el número
de vectores. La conclusión práctica es un umbral de diseño: mientras la latencia de
búsqueda quede muy por debajo del tiempo de QA (del orden de cientos de milisegundos), el
índice plano es la opción correcta porque es **exacto**. Incluso con 100 000 vectores la
búsqueda son 13 ms frente a 543 ms de QA con $K=5$: el índice no es el cuello de botella. Solo cuando la base creciera uno o dos órdenes de magnitud más habría que pasar a
IVF o HNSW, aceptando pérdida de exactitud a cambio de tiempo sublineal.

*Advertencia:* los vectores añadidos son réplicas perturbadas de los reales. Sirven para
medir tiempo de búsqueda, que es el objetivo, pero no dicen nada sobre la calidad de la
recuperación a esa escala.

## Experimento 6 — Fragmentación por artículo

| Estrategia | Fragmentos | Exactitud | F1 medio | Score medio | Codificación |
|:--|--:|--:|--:|--:|--:|
| Longitud fija 500 + overlap 100 | 450 | 40,0 % | 0,5397 | 0,0558 | 12,2 s |
| Por artículo | 309 | 30,0 % | 0,3988 | **0,1697** | **7,3 s** |

Sobre el documento aislado y con $K=3$, la fragmentación por artículo **empeora** la
exactitud en una pregunta. Lo que sí cambia de forma inequívoca es el **score medio, que se
triplica** (0,056 → 0,170): el modelo encuentra *spans* mucho más defendibles cuando el
fragmento es una unidad jurídica completa en lugar de un corte arbitrario. Y el corpus se
codifica en un 40 % menos de tiempo con un 31 % menos de fragmentos.

El balance se invierte al pasar del documento aislado al **corpus de tres reglamentos**, que
es el escenario real del proyecto: allí la fragmentación por artículo sube la exactitud del
58,3 % al 66,7 % y, sobre todo, la cita correcta del documento del 50 % al 83,3 %. La razón
es que con varios documentos la desambiguación importa mucho más, y un fragmento que
coincide con un artículo completo es una unidad mucho menos ambigua que un corte de 500
caracteres a caballo entre dos disposiciones.

![Efecto de la estrategia de fragmentación y comparación de las dos versiones del asistente](../results/graficos/b9_fragmentacion_articulo.png){width=57%}

## Experimento 7 — Configuración combinada

Los experimentos anteriores varían un factor cada vez. Combinar lo mejor de cada uno no
garantiza que las mejoras se acumulen, porque los factores interactúan: cambiar el tamaño
de fragmento altera qué $K$ conviene, y cambiar el modelo de embeddings altera qué tamaño
recupera mejor. Se comprobó explícitamente.

| Configuración | Fragmentos | Exactitud | F1 medio | Score medio |
|:--|--:|--:|--:|--:|
| Referencia (MiniLM, longitud fija 500, K=3) | 450 | 40,0 % | **0,5397** | 0,0558 |
| Combinada (DistilUSE, longitud fija 300, K=5) | 749 | 40,0 % | 0,3825 | 0,0574 |

**La combinación no mejora nada: iguala la exactitud de la referencia y empeora el F1.** Y
queda por debajo del mejor factor individual (50 %, alcanzado por separado tanto con
$K=5$ como con fragmentos de 300 caracteres).

Este resultado negativo es uno de los más informativos del trabajo, porque refuta
explícitamente el supuesto que casi nunca se comprueba: **que las mejoras individuales se
acumulan**. No lo hacen, porque los factores interactúan. Fragmentos de 300 caracteres
recuperados de a cinco entregan al modelo de QA cinco trozos cortos y descontextualizados;
cada decisión era buena por separado y juntas se estorban. La lección práctica es que la
configuración hay que optimizarla **conjuntamente**, no factor a factor.

![Resumen de los experimentos adicionales](../results/graficos/b9_experimentos_adicionales.png){width=57%}

## Advertencia sobre el tamaño de la muestra

Todas las cifras de esta sección se calculan sobre **diez preguntas**. Una sola pregunta
mueve la exactitud diez puntos porcentuales, de modo que las diferencias pequeñas entre
configuraciones están dentro del ruido y no constituyen un ranking fiable. El F1 medio es
algo más estable porque es continuo, pero no resuelve el problema de fondo. Esta sección
identifica **tendencias y órdenes de magnitud**, no valores definitivos.

# Conclusiones

## Resultados principales

| Etapa | Exactitud | Observación |
|:--|--:|:--|
| Contexto propio, 10 preguntas | 100,0 % | 296 palabras; F1 0,928 |
| Umbral de confianza | 100,0 % | 15 casos; umbral recalibrado a 0,12 |
| Mejor modelo QA | 100,0 % | BETO-SQuAD2 (MMG), 3 contextos, 17 preguntas |
| Documento completo (ventaneo interno) | 90,0 % | Sin fragmentación explícita |
| Chunking explícito con overlap | 90,0 % | 49 fragmentos por pregunta |
| RAG con FAISS, K=3 | 40,0 % | 450 fragmentos; 126× más rápido |
| Asistente UES v1 (3 reglamentos) | 58,3 % | 722 fragmentos de longitud fija; cita 50,0 % |
| **Asistente UES v2 (3 reglamentos)** | **66,7 %** | **501 fragmentos por artículo; cita 83,3 %** |

Las tres primeras filas se miden sobre contextos que caben en la ventana del modelo; las
tres siguientes, sobre un documento de cinco páginas; las dos últimas, sobre el corpus
completo de tres reglamentos. **No son comparables entre grupos**, y el gráfico siguiente
solo compara las que sí lo son.

![Progresión de la exactitud según la estrategia](../results/graficos/b10_progresion_exactitud.png){width=57%}

## Sobre la forma de estos resultados

Conviene empezar por lo que las cifras **no** dicen. La progresión no es una escalera
ascendente. Sobre el documento de cinco páginas, entregarlo completo al pipeline alcanza el
90 %, el chunking explícito con solapamiento iguala ese 90 %, y RAG con $K=3$ baja al 40 %.
Subir a $K=5$ lo lleva al 50 %, y ninguna configuración probada le hace alcanzar a la línea
base en ese documento.

Lo que RAG compra no es exactitud: son **126× de velocidad y la trazabilidad de la
respuesta**. Esa es la lección central, y es la contraria a la expectativa de que RAG
mejora la calidad. En un documento pequeño, RAG es un intercambio desfavorable en calidad y
favorable en coste; su ventaja se vuelve decisiva cuando el corpus crece, porque el coste
de la alternativa exhaustiva escala linealmente y el de RAG no.

Sobre el corpus real de tres reglamentos, donde la alternativa exhaustiva sería inviable, el
asistente por artículo alcanza el 66,7 % de exactitud con el 83,3 % de citas correctas.

## El hallazgo que cambió el planteamiento

El pipeline de Hugging Face **no trunca** los contextos largos: desliza una ventana con
solapamiento por todo el texto y devuelve el mejor *span*, localizando de hecho una
respuesta situada al 96 % de un documento veinte veces mayor que su ventana. El chunking
explícito no sirve, por tanto, para evitar un truncamiento inexistente; sirve para citar la
fuente, para poder indexar y para controlar el coste. Una versión anterior de este mismo
trabajo afirmaba lo contrario, y se deja constancia del cambio porque es una suposición que
circula sin verificarse.

Los números lo confirman por la vía indirecta: si el pipeline truncara, la línea base no
podría alcanzar el 90 %, el mejor resultado de todo el bloque.

## Modelo QA más adecuado

BETO-SQuAD2 (MMG), con 100 % de exactitud y F1 0,9258 sobre 17 preguntas en tres contextos.
Pero tres resultados de esa comparación importan más que el ganador concreto:

- Los cuatro modelos son **arquitectónicamente idénticos** (12 capas, 109,3 M de
  parámetros), incluido el que lleva `distill-` en el nombre. Las diferencias vienen del
  afinado, no de la arquitectura.
- Medir el tiempo con una sola inferencia por modelo producía diferencias de 8× entre
  modelos idénticos. Con calentamiento y mediana quedan todos en 0,235–0,245 s, un rango
  del 4 %.
- Toda la diferencia de exactitud se concentra en el **contexto normativo**: en el técnico y
  en el de Wikipedia los cuatro modelos aciertan el 100 %. Una comparación hecha solo con
  Wikipedia los habría declarado equivalentes.

Las tres cosas se habrían dado por buenas sin comprobarlas.

## El score y su calibración

El score no es una probabilidad de corrección sino una medida de nitidez del *span*.
Depende de la longitud del contexto, de cómo el pipeline lo fragmente en ventanas —hasta el
punto de superar 1 y dejar de ser una probabilidad— y, lo menos evidente y más peligroso,
**de qué modelo se usa**. El umbral de abstención calibrado con un modelo quedó obsoleto al
cambiar de modelo, lo que obligó a recalibrarlo. Un umbral heredado no produce un error
visible: solo abstiene o acepta mal. El caso de BETO-SQAC lo resume: el score medio más
alto de los cuatro modelos y una de las exactitudes más bajas.

## Efecto del chunking y del overlap

El tamaño de fragmento actúa en sentidos opuestos sobre las dos etapas del sistema:
fragmentos pequeños favorecen la extracción y perjudican la recuperación, porque pierden el
contexto que los hace semejantes a la pregunta.

El solapamiento mejora el chunking explícito (80 % → 90 %) y tiene un **óptimo intermedio**
en RAG (40 % al 20 % de solapamiento, 30 % al 0 % y también al 40 %): en exceso llena el
Top-K de ventanas casi idénticas del mismo pasaje y se pierde diversidad. Lo mismo le ocurre
a $K$, que tiene su óptimo en 5 y empeora en 10 y en 20. Los dos casos responden al mismo
mecanismo: **más candidatos son más oportunidades de equivocarse cuando la selección se hace
por score máximo**.

Ese criterio de selección es el cuello de botella real, y el caso que lo prueba es
persistente: el fragmento sobre la duración de la *calidad de egresado* ("tres años", score
0,877) gana al que contiene la duración del *proceso de graduación* ("entre 6 meses y un
año"). Falla con y sin solapamiento, y con las tres estrategias de fragmentación.

**Una advertencia sobre la solidez de estas conclusiones.** En una iteración anterior de
este trabajo, con el texto del PDF menos reparado, el solapamiento **empeoraba** el chunking
explícito en lugar de mejorarlo. Con diez preguntas, mejorar el preprocesamiento invirtió el
signo de la conclusión. Lo que sobrevive a las dos iteraciones —la fragilidad de la
selección por score máximo, la existencia de óptimos intermedios, el coste proporcional del
solapamiento— es lo que puede defenderse; el signo de una diferencia de una pregunta, no.

## Fragmentar por artículo es la mejora decisiva

Sobre el corpus real de tres reglamentos fue la intervención más rentable: +8,4 puntos de
exactitud, +33,3 puntos de cita correcta, un 31 % menos de fragmentos y un 40 % menos de
tiempo de codificación. Sobre el documento aislado, en cambio, **empeoró** la exactitud en
una pregunta, lo que delimita su alcance: su valor está en desambiguar entre documentos, no
en extraer mejor dentro de uno.

Lo que sí mejora en todos los escenarios es el score medio, que se triplica (0,056 → 0,170):
el modelo encuentra *spans* mucho más defendibles cuando el fragmento es una unidad jurídica
completa. Y tiene un beneficio independiente de toda métrica: la cita del artículo pasa de
deducirse por heurística a ser exacta por construcción.

**Combinar lo mejor de cada experimento no funcionó.** La configuración que reunía el mejor
modelo de embeddings, el mejor tamaño de fragmento y el mejor $K$ igualó la exactitud de la
referencia y empeoró su F1, quedando por debajo del mejor factor individual. Los factores
interactúan: fragmentos de 300 caracteres recuperados de a cinco entregan al modelo cinco
trozos cortos y descontextualizados. La optimización debe hacerse conjuntamente, no factor a
factor, y este resultado negativo es uno de los más útiles del trabajo.

## Efectividad de la búsqueda semántica

Funciona porque opera sobre significado y no sobre coincidencia de palabras, lo que en
texto normativo es determinante: el vocabulario del reglamento rara vez coincide con el del
estudiante que pregunta. Su punto débil es simétrico y quedó visible en los errores: falla
justo donde el léxico acierta, con siglas y valores exactos como *CUM*, *PERA*, *NPE* o
*6.0*. De ahí que la mejora más recomendable sea la recuperación híbrida densa + BM25.

## Ventajas de RAG

1. **Escalabilidad.** Las inferencias de QA por consulta pasan a ser constantes en lugar de
   proporcionales al documento: 150× menos inferencias y 126× menos tiempo medidos. Es la
   única razón por la que el asistente sobre tres reglamentos es viable.
2. **Trazabilidad.** Se sabe qué fragmento produjo la respuesta y, por tanto, se puede
   citar documento y artículo.
3. **Actualización.** Añadir un reglamento consiste en codificar e indexar sus fragmentos,
   sin reentrenar nada.

## Limitaciones encontradas

- El QA extractivo no puede sintetizar entre artículos ni abstenerse de forma nativa: la
  abstención hay que construirla con umbrales, y esos umbrales dependen del modelo.
- RAG añade un modo de fallo propio: si el fragmento correcto no entra en el Top-K, ninguna
  calidad de modelo de QA lo recupera.
- La calidad del texto extraído del PDF marca el techo de todo lo demás, y esta es la
  conclusión que más sorprendió: reparar los espacios espurios dentro de las palabras subió
  la exactitud sobre el documento de cinco páginas del 60 % al 90 %. Antes de la reparación,
  el sistema devolvía literalmente `"la Junta Di rectiva"` y `"Universidad de El Salvado r"`.
  Parte del ruido (encabezados incrustados a media frase) no puede eliminarse sin arriesgar
  contenido legítimo, y se documentó en lugar de silenciarse.
- Y la limitación que condiciona la lectura de todas las cifras anteriores: **el conjunto de
  evaluación son diez o doce preguntas**. Una sola pregunta mueve la exactitud entre ocho y
  diez puntos porcentuales. Este trabajo identifica tendencias y órdenes de magnitud, no
  valores definitivos. Afirmar con solidez que una configuración es mejor que otra exigiría
  un conjunto anotado de varios cientos de preguntas, y ese sería el primer paso de
  cualquier continuación seria.

# Referencias bibliográficas

1. Vaswani, A. et al. (2017). *Attention Is All You Need*. Advances in Neural Information
   Processing Systems 30. arXiv:1706.03762.
2. Devlin, J., Chang, M.-W., Lee, K., Toutanova, K. (2019). *BERT: Pre-training of Deep
   Bidirectional Transformers for Language Understanding*. NAACL-HLT. arXiv:1810.04805.
3. Cañete, J., Chaperon, G., Fuentes, R., Ho, J.-H., Kang, H., Pérez, J. (2020).
   *Spanish Pre-Trained BERT Model and Evaluation Data* (BETO). PML4DC at ICLR 2020.
4. Rajpurkar, P., Jia, R., Liang, P. (2018). *Know What You Don't Know: Unanswerable
   Questions for SQuAD* (SQuAD 2.0). ACL. arXiv:1806.03822.
5. Gutiérrez-Fandiño, A. et al. (2022). *MarIA: Spanish Language Models* — incluye el
   corpus SQAC (Spanish Question Answering Corpus). Procesamiento del Lenguaje Natural, 68.
6. Lewis, P. et al. (2020). *Retrieval-Augmented Generation for Knowledge-Intensive NLP
   Tasks*. NeurIPS 33. arXiv:2005.11401.
7. Reimers, N., Gurevych, I. (2019). *Sentence-BERT: Sentence Embeddings using Siamese
   BERT-Networks*. EMNLP. arXiv:1908.10084.
8. Johnson, J., Douze, M., Jégou, H. (2019). *Billion-scale similarity search with GPUs*
   (FAISS). IEEE Transactions on Big Data.
9. Robertson, S., Zaragoza, H. (2009). *The Probabilistic Relevance Framework: BM25 and
   Beyond*. Foundations and Trends in Information Retrieval, 3(4).
10. Wolf, T. et al. (2020). *Transformers: State-of-the-Art Natural Language Processing*.
    EMNLP: System Demonstrations.
11. Asamblea General Universitaria, Universidad de El Salvador. *Reglamento General de
    Procesos de Graduación de la Universidad de El Salvador*. Acuerdo No. 74/99-2001 (IV).
12. Asamblea General Universitaria, Universidad de El Salvador. *Reglamento General de la
    Ley Orgánica de la Universidad de El Salvador*. Acuerdo No. 70/99-2001 (VI).
13. Asamblea General Universitaria, Universidad de El Salvador. *Reglamento de la Gestión
    Académico-Administrativa de la Universidad de El Salvador*. Acuerdo N.º 106/2011-2013 (V).
14. Wikipedia. *Aprendizaje profundo*. Wikipedia en español, CC BY-SA 4.0.
    Consultado mediante la API de MediaWiki.

\newpage

# Anexos

## Enlace al repositorio

[URL DEL REPOSITORIO GITHUB]

## Estructura del repositorio

```
LaboratorioML/
├── README.md
├── LaboratorioML.ipynb          Notebook completo y ejecutado (112 celdas)
├── requirements.txt
├── data/
│   ├── README.md
│   ├── reglamento_graduacion.pdf              (5 páginas)
│   ├── reglamento_general_ley_organica.pdf    (22 páginas)
│   ├── rgaa_ues.pdf                           (46 páginas)
│   └── wikipedia_aprendizaje_profundo.txt
├── src/
│   └── funciones_qa.py          Funciones reutilizables
├── SETUP.md                     Instalación paso a paso
├── results/                     8 CSV de resultados
│   ├── resultados_qa.csv
│   ├── comparacion_modelos.csv
│   ├── ventajas_desventajas_modelos.csv
│   ├── chunking_overlap.csv
│   ├── resultados_rag.csv
│   ├── resultados_proyecto_final.csv
│   ├── experimentos_adicionales.csv
│   ├── asistente_v1_vs_v2.csv
│   ├── resumen_final.csv
│   └── graficos/               12 figuras PNG
└── docs/
    └── informe.pdf
```

## Archivos de resultados

Todas las tablas de este informe provienen de los CSV generados por el notebook, listados
arriba. Cada figura del informe es un archivo PNG de `results/graficos/`, producido por la
celda del notebook indicada en su nombre (`b3_`, `b4_`, … corresponden a los bloques).

## Reproducción

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute LaboratorioML.ipynb
```

El notebook completo se ejecuta sin errores en las 82 celdas de código. En CPU, la
ejecución completa toma del orden de 45 minutos, dominada por el chunking exhaustivo del
Bloque 7 (4 500 inferencias) y por los experimentos adicionales.

## Guion de la defensa

**Demostración (5–10 min).**

1. Mostrar el asistente v2 respondiendo tres preguntas de reglamentos distintos, señalando
   la fuente citada en cada caso.
2. Mostrar una pregunta fuera del alcance del corpus y la abstención por umbral de
   similitud.
3. Mostrar la celda 6.5: el pipeline no trunca.
4. Mostrar la tabla v1 frente a v2 y explicar por qué la fragmentación por artículo mejora
   sobre todo la cita de la fuente.
5. Mostrar el experimento 7: combinar lo mejor de cada factor no mejoró nada.

**Puntos a defender.**

- Por qué se sustituyeron los modelos del cuaderno original y por qué se renombraron las
  etiquetas.
- Qué mide el score y por qué su umbral debe recalibrarse al cambiar de modelo.
- Por qué el solapamiento y K tienen óptimos intermedios en lugar de crecer indefinidamente.
- Por qué reparar el texto del PDF subió la exactitud del 60 % al 90 %.
- Por qué la cita de la fuente es un requisito y no un adorno.
- Cuál es la validez estadística de las cifras con diez preguntas y qué haría falta para
  afirmar más.
