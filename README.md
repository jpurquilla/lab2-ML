# Laboratorio No. 2 — Question Answering utilizando Transformers

Sistema de Question Answering extractivo en español sobre la normativa institucional de la
Universidad de El Salvador, hasta un asistente basado en RAG con búsqueda semántica sobre
una base vectorial FAISS.

## Datos generales

|                 |                                                |
| --------------- | ---------------------------------------------- |
| **Universidad** | Universidad de El Salvador                     |
| **Facultad**    | Facultad de Ingeniería y Arquitectura          |
| **Escuela**     | Escuela de Ingeniería de Sistemas Informáticos |
| **Estudiante**  | Pedro Juan Pablo Urquilla Ruiz - UR04002       |

## Objetivo

Implementar, medir y comparar sistemas de Question Answering extractivo en español sobre
normativa institucional de la UES, y construir un asistente capaz de responder preguntas en
lenguaje natural **citando el documento y el artículo** de procedencia de cada respuesta.

## Descripción del proyecto

El notebook recorre diez bloques, cada uno de los cuales resuelve una limitación **medida**
del anterior:

| Bloque | Contenido                                                                    |
| ------ | ---------------------------------------------------------------------------- |
| 0      | Verificación del entorno y disponibilidad de los modelos en el Hub           |
| 1      | Fundamentos de QA y Transformers, con evidencia ejecutable                   |
| 2      | QA manual a partir de los *logits* y validación cruzada contra el `pipeline` |
| 3      | Contexto propio de 296 palabras y diez preguntas                             |
| 4      | Análisis del score, `top_k`, preguntas sin respuesta y umbral de abstención  |
| 5      | Comparación de cuatro modelos QA sobre tres contextos distintos              |
| 6      | Documentos extensos: chunking, overlap y tamaño de fragmento                 |
| 7      | Sistema RAG: embeddings, FAISS, búsqueda semántica y Top-K                   |
| 8      | Proyecto final: asistente de normativa UES con cita de la fuente             |
| 9      | Siete experimentos adicionales y configuración optimizada                    |
| 10     | Conclusiones consolidadas                                                    |

## Documentos utilizados

| Documento                                                   | Páginas | Caracteres |
| ----------------------------------------------------------- | ------- | ---------- |
| Reglamento General de Procesos de Graduación de la UES      | 5       | 19 560     |
| Reglamento General de la Ley Orgánica de la UES             | 22      | 89 417     |
| Reglamento de la Gestión Académico-Administrativa de la UES | 46      | 179 572    |
| Artículo "Aprendizaje profundo" de Wikipedia en español     | —       | 7 318      |

Fuentes y enlaces en [`data/README.md`](data/README.md).

## Modelos utilizados

| Tipo       | Modelo                                                                | Uso                                   |
| ---------- | --------------------------------------------------------------------- | ------------------------------------- |
| QA         | `MMG/bert-base-spanish-wwm-cased-finetuned-squad2-es`                 | **Seleccionado** (100 % exactitud)    |
| QA         | `mrm8488/bert-base-spanish-wwm-cased-finetuned-spa-squad2-es`         | Comparación                           |
| QA         | `MMG/bert-base-spanish-wwm-cased-finetuned-sqac`                      | Comparación                           |
| QA         | `mrm8488/distill-bert-base-spanish-wwm-cased-finetuned-spa-squad2-es` | Comparación                           |
| Embeddings | `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`         | RAG (línea base)                      |
| Embeddings | `sentence-transformers/distiluse-base-multilingual-cased-v1`          | **Seleccionado** para el asistente v2 |

Los pesos **no** están en el repositorio: se descargan de Hugging Face al ejecutar el
notebook (≈ 2 GB en `~/.cache/huggingface`).

## Cómo ejecutar el notebook

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

En VS Code: abrir `LaboratorioML.ipynb`, seleccionar el kernel `.venv` y *Run All*.
Instrucciones detalladas en [`SETUP.md`](SETUP.md).

**Restricción de versión no negociable.** `transformers` 5.x eliminó la tarea
`question-answering` del objeto `pipeline`; con la versión 5.15.1,
`pipeline("question-answering", ...)` lanza `KeyError`. Por eso `requirements.txt` fija
`transformers>=4.44,<5.0` y `sentence-transformers<4.0`. La celda 0.0 del notebook detiene
la ejecución con el comando de corrección si la versión instalada es incompatible.

La ejecución completa en CPU toma del orden de 45 minutos y termina sin errores en las 82
celdas de código.

## Dependencias principales

`transformers` (4.x), `torch`, `sentence-transformers` (3.x), `faiss-cpu`, `pypdf`,
`pandas`, `numpy`, `matplotlib`, `scikit-learn`. Versiones exactas en `requirements.txt`.

## Estructura del repositorio

```
LaboratorioML/
├── README.md
├── SETUP.md                     Instalación paso a paso en VS Code
├── LaboratorioML.ipynb          112 celdas, 82 de código, todas ejecutadas
├── requirements.txt
├── data/                        3 PDF oficiales + extracto de Wikipedia + README
├── src/funciones_qa.py          Funciones reutilizables (limpieza, chunking, métricas)
├── results/                     8 CSV + 12 gráficos PNG
└── docs/
    ├── informe.md               Fuente del informe
    └── informe.pdf              Informe técnico (25 páginas sin anexos)
```

## Resultados principales

Sobre contextos que caben en la ventana del modelo:

| Etapa                                       | Exactitud | F1 medio | Observación       |
| ------------------------------------------- | --------- | -------- | ----------------- |
| Contexto propio (10 preguntas)              | 100,0 %   | 0,928    | Score medio 0,72  |
| Mejor modelo QA (17 preguntas, 3 contextos) | 100,0 %   | 0,926    | BETO-SQuAD2 (MMG) |

Sobre el documento de 5 páginas (10 preguntas):

| Estrategia                                        | Exactitud  | F1 medio | Tiempo/pregunta |
| ------------------------------------------------- | ---------- | -------- | --------------- |
| Documento completo al pipeline (ventaneo interno) | **90,0 %** | 0,811    | 4,44 s          |
| Chunking explícito sin overlap                    | 80,0 %     | 0,693    | 4,07 s          |
| Chunking explícito con overlap 100                | **90,0 %** | 0,860    | 5,10 s          |

Sobre el documento de 46 páginas (10 preguntas):

| Enfoque             | Inferencias/pregunta | Exactitud | F1 medio | Tiempo/pregunta |
| ------------------- | -------------------- | --------- | -------- | --------------- |
| Chunking exhaustivo | 450                  | 60,0 %    | 0,514    | 45,0 s          |
| RAG con FAISS, K=3  | 3                    | 40,0 %    | 0,540    | 0,36 s          |
| RAG con FAISS, K=5  | 5                    | 50,0 %    | 0,620    | 0,56 s          |

Sobre el corpus completo de 3 reglamentos (12 preguntas):

| Versión del asistente                | Fragmentos | Exactitud  | F1 medio  | Cita correcta |
| ------------------------------------ | ---------- | ---------- | --------- | ------------- |
| v1: longitud fija, K=5, MiniLM       | 722        | 58,3 %     | 0,613     | 50,0 %        |
| **v2: por artículo, K=5, DistilUSE** | 501        | **66,7 %** | **0,662** | **83,3 %**    |

**RAG frente a chunking exhaustivo:** 150× menos inferencias de QA por pregunta
(450 → 3) y 126× menos tiempo (45,0 s → 0,36 s).

## Conclusiones

**El pipeline de Hugging Face no trunca los contextos largos.** Desliza una ventana con
solapamiento por todo el texto y devuelve el mejor *span*; encuentra una respuesta situada
al 96 % de un documento veinte veces mayor que su ventana, mientras que con truncamiento
real la misma pregunta falla. El chunking explícito no sirve para evitar un truncamiento
inexistente: sirve para citar la fuente, para poder indexar y para controlar el coste.

**RAG no compra exactitud, compra velocidad y trazabilidad.** Sobre el documento de 46
páginas obtuvo 40 % frente al 60 % del chunking exhaustivo, a cambio de ser 126× más rápido.
Su ventaja se vuelve decisiva cuando el corpus crece, porque el coste de la alternativa
exhaustiva escala linealmente y el de RAG no.

**Fragmentar por artículo mejora sobre todo la trazabilidad.** En el corpus de tres
reglamentos sube la exactitud 8,4 puntos y la cita correcta del documento **33,3 puntos**,
con un 31 % menos de fragmentos. Sobre un documento aislado, en cambio, no mejora la
exactitud: su valor está en desambiguar entre documentos.

**Combinar lo mejor de cada experimento no funcionó.** La configuración que reunía el mejor
modelo de embeddings, el mejor tamaño de fragmento y el mejor K igualó la exactitud de la
referencia y empeoró su F1. Los factores interactúan; la optimización debe hacerse
conjuntamente, no factor a factor.

**El score no es una probabilidad de corrección.** Depende de la longitud del contexto, de
cómo el pipeline lo fragmente en ventanas —hasta superar 1 y dejar de ser una
probabilidad— y del modelo empleado. El umbral de abstención hubo que recalibrarlo al
cambiar de modelo. BETO-SQAC lo resume: el score medio más alto de los cuatro modelos y una
de las exactitudes más bajas.

**El solapamiento y K tienen óptimos intermedios**, no crecen indefinidamente: el
solapamiento mejora el chunking explícito (80 % → 90 %) pero en RAG su óptimo está en el
20 %, y K tiene el suyo en 5 y empeora en 10 y 20. El mecanismo es el mismo: más candidatos
son más oportunidades de equivocarse cuando la selección se hace por score máximo. Ese
criterio es el cuello de botella real.

**Los cuatro modelos comparados son arquitectónicamente idénticos**, incluido el que lleva
`distill-` en el nombre: 12 capas y 109,3 M de parámetros. Las diferencias vienen del
afinado. Y medir el tiempo con una sola inferencia por modelo producía diferencias de 8×
entre modelos idénticos; con calentamiento y mediana desaparecen.

**La calidad del texto del PDF marca el techo de todo lo demás.** Reparar los espacios
espurios dentro de las palabras subió la exactitud sobre el documento de 5 páginas del 60 %
al 90 %. Antes de la reparación el sistema devolvía literalmente `"la Junta Di rectiva"` y
`"Universidad de El Salvado r"`.

**Limitación que condiciona todas las cifras:** el conjunto de evaluación son diez o doce
preguntas. Una sola pregunta mueve la exactitud entre ocho y diez puntos porcentuales, y de
hecho al mejorar el preprocesamiento el signo de la conclusión sobre el solapamiento se
invirtió. El trabajo identifica tendencias y órdenes de magnitud, no valores definitivos.

## Informe técnico

`docs/informe.pdf` (25 páginas sin anexos). Para regenerarlo tras editar `docs/informe.md`:

```bash
cd docs
pandoc informe.md -o informe.pdf --pdf-engine=xelatex \
  -V mainfont="DejaVu Serif" -V monofont="DejaVu Sans Mono" \
  --resource-path=.:..:../results/graficos
```

