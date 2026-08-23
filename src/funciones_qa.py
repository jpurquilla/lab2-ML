"""
Funciones reutilizables del Laboratorio No. 2 — Question Answering con Transformers
Universidad de El Salvador — Curso de Especialización

Este módulo concentra la lógica que se reutiliza a lo largo de todo el notebook:
extracción de texto de PDF, fragmentación (chunking) con y sin solapamiento,
ejecución de QA sobre múltiples fragmentos y métricas de evaluación.

Se mantiene fuera del notebook para evitar duplicar código entre bloques y para
que las funciones puedan probarse de forma independiente.
"""

from __future__ import annotations

import re
import time
import unicodedata
from pathlib import Path

import pandas as pd

# =====================================================================
# 1. Extracción y limpieza de texto
# =====================================================================


def extraer_texto_pdf(
    ruta: str | Path,
    quitar_repetidos: bool = True,
    umbral_repeticion: float = 0.30,
    devolver_informe: bool = False,
):
    """Extrae el texto de un PDF eliminando encabezados y pies de página.

    Problema que resuelve
    ---------------------
    Los PDF de la normativa UES repiten en cada página un encabezado con el
    nombre del reglamento y un pie con el número de página y el nombre del libro.
    Al concatenar páginas, esas líneas quedan **incrustadas a media frase**:

        "...es el órgano co -REGLAMENTO GENERAL DE LA LEY ORGÁNICA... 66 legiado
         de nivel central..."

    El resultado es texto que ningún modelo puede interpretar y fragmentos
    contaminados con ruido que degradan tanto el QA como los embeddings.

    Solución
    --------
    Se extrae página por página y se cuenta con qué frecuencia aparece cada
    línea en el documento. Una línea presente en al menos ``umbral_repeticion``
    de las páginas es, por construcción, un elemento de plantilla y no contenido,
    por lo que se descarta. También se descartan las líneas que son únicamente un
    número de página.

    Parámetros
    ----------
    quitar_repetidos : bool
        Desactivarlo permite medir el efecto de esta limpieza (ver Bloque 6).
    devolver_informe : bool
        Si es True devuelve ``(texto, informe)`` con el detalle de lo eliminado.
    """
    from collections import Counter

    from pypdf import PdfReader

    lector = PdfReader(str(ruta))
    paginas = [(pagina.extract_text() or "") for pagina in lector.pages]
    total_paginas = max(len(paginas), 1)

    lineas_por_pagina = [
        [linea.strip() for linea in pagina.split("\n") if linea.strip()]
        for pagina in paginas
    ]

    informe = {
        "paginas": total_paginas,
        "lineas_totales": sum(len(p) for p in lineas_por_pagina),
        "lineas_eliminadas": 0,
        "plantillas_detectadas": [],
    }

    def clave_plantilla(linea: str) -> str:
        """Clave de comparación de una línea, sin dígitos.

        Los encabezados de estos PDF llevan el número de página pegado al texto
        (``...FINANCIERA66``, ``...FINANCIERA67``), por lo que serían todos
        distintos entre sí. Eliminar los dígitos es lo que permite reconocerlos
        como una misma plantilla.
        """
        return re.sub(r"\d+", "", normalizar(linea)).strip()

    if quitar_repetidos:
        # Una línea cuenta una sola vez por página: interesa en cuántas páginas
        # aparece, no cuántas veces en total.
        presencia = Counter()
        for lineas in lineas_por_pagina:
            for clave in set(clave_plantilla(l) for l in lineas):
                presencia[clave] += 1

        minimo = max(2, int(umbral_repeticion * total_paginas))
        # Longitud mínima de 25 caracteres: evita descartar líneas de contenido
        # legítimamente repetidas y cortas como "CAPITULO I" o "Reglamento".
        plantillas = {
            clave
            for clave, veces in presencia.items()
            if veces >= minimo and len(clave) >= 25
        }
        informe["plantillas_detectadas"] = sorted(plantillas)

        filtradas = []
        for lineas in lineas_por_pagina:
            conservadas = []
            for linea in lineas:
                es_plantilla = clave_plantilla(linea) in plantillas
                es_numero_pagina = bool(re.fullmatch(r"[\d\s.\-–]{1,10}", linea))
                if es_plantilla or es_numero_pagina:
                    informe["lineas_eliminadas"] += 1
                    continue
                conservadas.append(linea)
            filtradas.append(conservadas)
        lineas_por_pagina = filtradas

    texto = limpiar_texto("\n".join("\n".join(p) for p in lineas_por_pagina))

    if devolver_informe:
        return texto, informe
    return texto


def medir_ruido_residual(texto: str, minimo_palabras: int = 4) -> dict:
    """Cuantifica el ruido de maquetado que la limpieza por líneas no alcanza.

    En estos PDF el encabezado de página aparece a veces **en la misma línea** que
    el contenido, partiendo una palabra en dos:

        "...es el órgano co -REGLAMENTO GENERAL DE LA LEY ORGÁNICA... legiado..."

    Ese caso no se puede eliminar filtrando líneas repetidas, porque la línea es
    única (contiene contenido). Se probó una eliminación por secuencias de
    palabras repetidas en mayúsculas, pero borraba también texto legítimo en
    mayúsculas —los encabezamientos de los acuerdos, del tipo "LA ASAMBLEA
    GENERAL UNIVERSITARIA DE LA UNIVERSIDAD DE EL SALVADOR, CONSIDERANDO:"—, por
    lo que se descartó: perder contenido es peor que conservar ruido.

    Esta función mide el fenómeno para poder reportarlo con cifras en lugar de
    afirmarlo: cuenta los tramos de ``minimo_palabras`` o más palabras en
    mayúsculas que aparecen incrustados entre texto en minúsculas.
    """
    patron = re.compile(
        r"[a-záéíóúüñ]\s*-?\s*((?:[A-ZÁÉÍÓÚÜÑ][A-ZÁÉÍÓÚÜÑ.,:0-9-]*\s+){%d,})"
        % (minimo_palabras - 1)
    )
    coincidencias = [m.group(1).strip() for m in patron.finditer(texto)]
    caracteres_ruido = sum(len(c) for c in coincidencias)
    return {
        "Tramos incrustados": len(coincidencias),
        "Caracteres afectados": caracteres_ruido,
        "Porcentaje del texto": round(100 * caracteres_ruido / max(len(texto), 1), 3),
        "Ejemplos": coincidencias[:3],
    }


def limpiar_texto(texto: str) -> str:
    """Normaliza el texto extraído de un PDF.

    Los PDF de normativa institucional introducen tres problemas que degradan
    tanto el QA como los embeddings:

    1. Guiones de corte de línea que parten palabras (``UNI-\\nVERSIDAD``).
    2. Saltos de línea dentro de un mismo párrafo.
    3. Espacios múltiples producidos por el maquetado en columnas.
    """
    # 1. Reunir palabras cortadas por guion al final de línea
    texto = re.sub(r"-\s*\n\s*", "", texto)
    # 2. Convertir saltos simples en espacios, preservando el doble salto (párrafo)
    texto = re.sub(r"\n{2,}", "¶", texto)  # marcador temporal de párrafo
    texto = re.sub(r"\s*\n\s*", " ", texto)
    texto = texto.replace("¶", "\n\n")
    # 3. Colapsar espacios repetidos
    texto = re.sub(r"[ \t ]{2,}", " ", texto)
    return texto.strip()


TOKEN = re.compile(r"[a-záéíóúüñ]+", re.IGNORECASE)


def construir_frecuencias(textos: list[str]) -> "Counter":
    """Cuenta la frecuencia de cada palabra del corpus (en minúsculas).

    El vocabulario del propio corpus es la referencia que permite decidir si dos
    piezas adyacentes deben unirse (ver ``reparar_espacios_intrapalabra``).
    """
    from collections import Counter

    contador = Counter()
    for texto in textos:
        contador.update(t.lower() for t in TOKEN.findall(texto))
    return contador


def reparar_espacios_intrapalabra(
    texto: str,
    frecuencias,
    umbral_fragmento: int = 3,
    minimo_union: int = 1,
    factor_dominancia: float = 2.0,
    pasos: int = 2,
) -> tuple[str, int]:
    """Repara espacios espurios insertados dentro de palabras por el extractor de PDF.

    Los PDF de la normativa UES presentan un artefacto sistemático de maquetado:
    aparecen espacios en medio de las palabras (``"Educ ación"``, ``"r egirá"``,
    ``"tod o"``). Esto degrada el QA porque el modelo debe localizar una respuesta
    dentro de tokens que no existen en su vocabulario, y degrada los embeddings
    porque cambia la representación de la frase.

    Se unen dos piezas adyacentes ``a`` y ``b`` cuando la forma unida ``ab``
    aparece al menos ``minimo_union`` veces en el corpus —es decir, es una palabra
    que el documento realmente usa— **y** además se cumple una de estas dos
    condiciones:

    1. **Pieza rara.** Al menos una de las piezas tiene frecuencia
       <= ``umbral_fragmento``, lo que indica que no es una palabra por derecho
       propio (``"educ" + "ación"``).
    2. **Dominancia de la forma unida.** ``freq(ab)`` es al menos
       ``factor_dominancia`` veces mayor que ``max(freq(a), freq(b))``. Esta
       condición recupera los casos en que el propio artefacto es frecuente:
       ``"q" + "ue" -> "que"`` no cumple (1), porque ambas piezas aparecen varias
       veces, pero ``freq("que")`` es dos órdenes de magnitud mayor.

    Ambas condiciones exigen evidencia en el corpus, y ninguna se cumple para
    pares legítimos como ``"a un"``: ``"aun"`` es raro frente a ``"a"``, así que
    la dominancia falla, y ninguna de las dos piezas es rara, así que (1) también
    falla.

    Se aplica en varias pasadas (``pasos``) porque una misma palabra puede haber
    quedado partida en tres piezas (``"f acul tades"``).

    Retorna
    -------
    tuple[str, int]
        Texto reparado y número total de uniones aplicadas.
    """
    # Letras que por sí solas son palabras válidas en español. Cualquier otra
    # letra aislada es, con altísima probabilidad, un fragmento partido por el
    # extractor: "Salvado r", "Investigació n", "q ue".
    LETRAS_VALIDAS_SOLAS = {"a", "e", "o", "u", "y"}

    def debe_unir(a: str, b: str, sufijo: str = "") -> bool:
        frecuencia_a = frecuencias.get(a.lower(), 0)
        frecuencia_b = frecuencias.get(b.lower(), 0)
        frecuencia_unida = frecuencias.get((a + b).lower(), 0)

        if frecuencia_unida < minimo_union:
            return False

        pieza_rara = min(frecuencia_a, frecuencia_b) <= umbral_fragmento
        domina = frecuencia_unida >= factor_dominancia * max(frecuencia_a, frecuencia_b)

        # Regla de la letra suelta, con dos salvaguardas:
        #  - se excluye el marcador de enumeración legal ("...; y g) ..."), que
        #    se reconoce por el paréntesis de cierre: sin esta guarda, "y g)" se
        #    uniría en "yg)" y se corrompería el articulado;
        #  - se exige que la forma unida aparezca al menos dos veces, para no
        #    fabricar no-palabras como "def" o "des".
        es_enumeracion = ")" in sufijo
        letra_suelta = (
            not es_enumeracion
            and frecuencia_unida >= 2
            and (
                (len(a) == 1 and a.lower() not in LETRAS_VALIDAS_SOLAS)
                or (len(b) == 1 and b.lower() not in LETRAS_VALIDAS_SOLAS)
            )
        )
        return pieza_rara or domina or letra_suelta

    # La pieza izquierda puede llevar puntuación delante y la derecha detrás. Sin
    # esto, casos como "Salvado r," o "Investigació n." quedarían sin reparar,
    # porque el token "r," no es una palabra pura.
    IZQUIERDA = re.compile(r"^([^\w]*)([a-záéíóúüñ]+)$", re.IGNORECASE)
    DERECHA = re.compile(r"^([a-záéíóúüñ]+)([^\w]*)$", re.IGNORECASE)

    total_uniones = 0

    for _ in range(pasos):
        # Se recorre el texto como una secuencia alternada de piezas y separadores.
        # Un re.sub() con un patrón de pares NO sirve aquí: al ser no solapado,
        # consume la primera pieza de un par que sí debía unirse
        # ("curriculares q ue" -> evalúa ("curriculares","q"), descarta, y ya no
        # llega a evaluar ("q","ue")).
        piezas = re.split(r"(\s+)", texto)
        indice, uniones_pasada = 0, 0

        while indice + 2 < len(piezas):
            actual, separador, siguiente = (
                piezas[indice],
                piezas[indice + 1],
                piezas[indice + 2],
            )
            izquierda = IZQUIERDA.match(actual) if separador == " " else None
            derecha = DERECHA.match(siguiente) if izquierda else None

            if derecha:
                prefijo, nucleo_a = izquierda.groups()
                nucleo_b, sufijo = derecha.groups()
                if debe_unir(nucleo_a, nucleo_b, sufijo):
                    # Fusiona y vuelve a evaluar en la misma posición, lo que
                    # permite recomponer palabras partidas en tres o más piezas.
                    piezas[indice : indice + 3] = [
                        prefijo + nucleo_a + nucleo_b + sufijo
                    ]
                    uniones_pasada += 1
                    continue
            indice += 2

        texto = "".join(piezas)
        total_uniones += uniones_pasada
        if uniones_pasada == 0:
            break

    return texto, total_uniones


def normalizar(texto: str) -> str:
    """Normaliza una cadena para comparar respuestas: minúsculas, sin tildes,
    sin signos de puntuación y con espacios colapsados.

    Se usa en la evaluación automática para que ``"16 de febrero de 1841"`` y
    ``"el 16 de Febrero de 1841."`` se consideren equivalentes.
    """
    texto = texto.lower().strip()
    texto = unicodedata.normalize("NFD", texto)
    texto = "".join(c for c in texto if unicodedata.category(c) != "Mn")
    texto = re.sub(r"[^\w\s]", " ", texto)
    return re.sub(r"\s+", " ", texto).strip()


# =====================================================================
# 2. Fragmentación (chunking)
# =====================================================================


def dividir_texto(texto: str, tamano: int = 500) -> list[str]:
    """Divide el texto en fragmentos de longitud fija, SIN solapamiento.

    Es la estrategia más simple para superar el límite de 512 tokens de los
    Transformers. Su debilidad conocida es que puede partir una respuesta
    exactamente en el borde entre dos fragmentos.
    """
    if tamano <= 0:
        raise ValueError("tamano debe ser mayor que 0")
    return [texto[i : i + tamano] for i in range(0, len(texto), tamano)]


def dividir_con_solapamiento(
    texto: str,
    tamano: int = 500,
    solapamiento: int = 100,
) -> list[str]:
    """Divide el texto en fragmentos con solapamiento (*overlap*).

    Cada fragmento repite los últimos ``solapamiento`` caracteres del anterior,
    de modo que una respuesta situada en el borde aparezca completa en al menos
    uno de los fragmentos.

    Parámetros
    ----------
    tamano : int
        Longitud de cada fragmento en caracteres.
    solapamiento : int
        Caracteres compartidos entre fragmentos consecutivos. Debe ser menor
        que ``tamano``, de lo contrario el avance sería nulo o negativo.
    """
    if solapamiento >= tamano:
        raise ValueError("solapamiento debe ser menor que tamano")

    paso = tamano - solapamiento
    fragmentos = []
    for inicio in range(0, len(texto), paso):
        fragmento = texto[inicio : inicio + tamano]
        if fragmento.strip():
            fragmentos.append(fragmento)
        if inicio + tamano >= len(texto):
            break
    return fragmentos


def estadisticas_fragmentos(fragmentos: list[str]) -> dict:
    """Resumen descriptivo de una fragmentación, para las tablas comparativas."""
    longitudes = [len(f) for f in fragmentos]
    total_caracteres = sum(longitudes)
    return {
        "Fragmentos": len(fragmentos),
        "Longitud media": (
            round(sum(longitudes) / len(longitudes), 1) if fragmentos else 0
        ),
        "Longitud mínima": min(longitudes) if fragmentos else 0,
        "Longitud máxima": max(longitudes) if fragmentos else 0,
        "Caracteres totales": total_caracteres,
    }


# =====================================================================
# 3. Question Answering sobre múltiples fragmentos
# =====================================================================


def responder_sobre_fragmentos(
    qa_pipeline,
    pregunta: str,
    fragmentos: list[str],
    lote: int = 8,
) -> pd.DataFrame:
    """Ejecuta QA de una pregunta contra todos los fragmentos.

    El pipeline de Hugging Face acepta listas, lo que permite procesar por lotes
    y reducir de forma notable el tiempo total respecto a llamarlo fragmento a
    fragmento.

    Retorna
    -------
    pandas.DataFrame
        Columnas: ``Fragmento``, ``Respuesta``, ``Score``, ordenado por score
        descendente.
    """
    preguntas = [pregunta] * len(fragmentos)
    salidas = qa_pipeline(question=preguntas, context=fragmentos, batch_size=lote)

    # Con una sola entrada el pipeline devuelve un dict, no una lista
    if isinstance(salidas, dict):
        salidas = [salidas]

    filas = [
        {
            "Fragmento": indice,
            "Respuesta": salida["answer"],
            "Score": salida["score"],
        }
        for indice, salida in enumerate(salidas)
    ]
    return (
        pd.DataFrame(filas).sort_values("Score", ascending=False).reset_index(drop=True)
    )


def mejor_respuesta(
    qa_pipeline, pregunta: str, fragmentos: list[str], lote: int = 8
) -> dict:
    """Devuelve la respuesta de mayor score entre todos los fragmentos.

    Incluye el tiempo total, necesario para las comparaciones de la rúbrica.
    """
    inicio = time.time()
    tabla = responder_sobre_fragmentos(qa_pipeline, pregunta, fragmentos, lote=lote)
    transcurrido = time.time() - inicio

    fila = tabla.iloc[0]
    return {
        "Pregunta": pregunta,
        "Respuesta": fila["Respuesta"],
        "Score": float(fila["Score"]),
        "Fragmento": int(fila["Fragmento"]),
        "Tiempo (s)": round(transcurrido, 3),
        "Fragmentos evaluados": len(fragmentos),
    }


# =====================================================================
# 4. Evaluación
# =====================================================================


def es_correcta(respuesta: str, esperado: str | list[str]) -> bool:
    """Evalúa una respuesta por coincidencia de subcadena normalizada.

    Criterio (documentado en el informe): la respuesta se considera correcta si,
    tras normalizar, contiene el término esperado o el término esperado la
    contiene. Esto tolera diferencias de artículos y puntuación
    (``"el 16 de febrero de 1841"`` vs ``"16 de febrero de 1841"``) sin llegar a
    ser tan laxo como una coincidencia por palabras sueltas.

    Cuando ``esperado`` es una lista, basta con que se cumpla para un elemento.
    """
    candidatos = [esperado] if isinstance(esperado, str) else esperado
    r = normalizar(respuesta)
    if not r:
        return False
    for candidato in candidatos:
        e = normalizar(candidato)
        if e and (e in r or r in e):
            return True
    return False


def f1_squad(respuesta: str, esperado: str | list[str]) -> float:
    """F1 por solapamiento de tokens, la métrica estándar de SQuAD.

    ``es_correcta`` es binaria y penaliza igual una respuesta completamente
    equivocada y una que acierta parcialmente el *span*. En QA extractivo eso
    oculta información: si la respuesta esperada es una cláusula larga, el modelo
    puede devolver el 80 % de ella y contar como fallo.

    El F1 de SQuAD compara los conjuntos de tokens normalizados de respuesta y
    referencia. Se reporta junto a la métrica binaria, no en su lugar: la binaria
    dice si la respuesta sirve tal cual, el F1 dice cuánto se acercó.
    """
    candidatos = [esperado] if isinstance(esperado, str) else esperado
    tokens_respuesta = normalizar(respuesta).split()

    mejor = 0.0
    for candidato in candidatos:
        tokens_esperado = normalizar(candidato).split()
        if not tokens_respuesta or not tokens_esperado:
            mejor = max(mejor, float(tokens_respuesta == tokens_esperado))
            continue

        from collections import Counter

        comunes = Counter(tokens_respuesta) & Counter(tokens_esperado)
        coincidencias = sum(comunes.values())
        if coincidencias == 0:
            continue

        precision = coincidencias / len(tokens_respuesta)
        exhaustividad = coincidencias / len(tokens_esperado)
        mejor = max(mejor, 2 * precision * exhaustividad / (precision + exhaustividad))
    return round(mejor, 4)


def dividir_por_articulo(texto: str, tamano_maximo: int = 1400) -> list[dict]:
    """Fragmenta texto normativo por artículo en lugar de por número de caracteres.

    Es la mejora estructural más relevante para este corpus. Un fragmento de
    longitud fija corta cláusulas por la mitad y obliga a deducir el artículo de
    procedencia; un fragmento que coincide con un artículo es una **unidad
    jurídica completa** y su cita es exacta por construcción.

    Los artículos que exceden ``tamano_maximo`` se subdividen, porque de lo
    contrario no cabrían en la ventana del modelo.

    Retorna
    -------
    list[dict]
        Cada elemento con ``texto`` y ``articulo``.
    """
    patron = re.compile(r"(Art(?:ículo|\.)\s*\d+(?:-[A-Z])?)\s*[.\-]?", re.IGNORECASE)
    coincidencias = list(patron.finditer(texto))

    if not coincidencias:
        return [{"texto": t, "articulo": "n/d"} for t in dividir_texto(texto, 500)]

    fragmentos = []

    # Texto anterior al primer artículo (considerandos, encabezamiento)
    if coincidencias[0].start() > 200:
        preambulo = texto[: coincidencias[0].start()].strip()
        for trozo in dividir_texto(preambulo, tamano_maximo):
            if trozo.strip():
                fragmentos.append({"texto": trozo.strip(), "articulo": "preámbulo"})

    for orden, coincidencia in enumerate(coincidencias):
        inicio = coincidencia.start()
        fin = (
            coincidencias[orden + 1].start()
            if orden + 1 < len(coincidencias)
            else len(texto)
        )
        cuerpo = texto[inicio:fin].strip()
        if not cuerpo:
            continue

        encontrado = re.search(r"\d+(?:-[A-Za-z])?", coincidencia.group(1))
        numero = encontrado.group(0).upper() if encontrado else "n/d"

        if len(cuerpo) <= tamano_maximo:
            fragmentos.append({"texto": cuerpo, "articulo": numero})
        else:
            # Artículo demasiado largo: se subdivide con solapamiento para no
            # perder la continuidad entre sus incisos.
            for trozo in dividir_con_solapamiento(cuerpo, tamano_maximo, 150):
                fragmentos.append({"texto": trozo, "articulo": numero})

    return fragmentos


def resumen_evaluacion(tabla: pd.DataFrame, columna_correcta: str = "Correcta") -> dict:
    """Métricas agregadas de una tabla de resultados de QA."""
    total = len(tabla)
    correctas = int(tabla[columna_correcta].sum())
    return {
        "Preguntas": total,
        "Correctas": correctas,
        "Incorrectas": total - correctas,
        "Exactitud": round(correctas / total, 4) if total else 0.0,
        "Score medio": round(float(tabla["Score"].mean()), 4) if total else 0.0,
        "Score medio (correctas)": (
            round(float(tabla.loc[tabla[columna_correcta], "Score"].mean()), 4)
            if correctas
            else 0.0
        ),
        "Score medio (incorrectas)": (
            round(float(tabla.loc[~tabla[columna_correcta], "Score"].mean()), 4)
            if total - correctas
            else 0.0
        ),
    }
