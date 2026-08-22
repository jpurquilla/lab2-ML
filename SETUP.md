# Paso 0 — Preparación del entorno local (VS Code)

Guía de instalación para ejecutar el laboratorio en macOS con Visual Studio Code.
Este archivo es de apoyo: **no** forma parte de los entregables obligatorios (puedes
borrarlo antes de la entrega final o dejarlo, no resta puntos).

---

## 1. Ubicar el proyecto

Descomprime `LaboratorioML.zip` en donde guardes tus proyectos, por ejemplo:

```bash
cd ~/Documentos
# la carpeta resultante debe llamarse LaboratorioML
cd LaboratorioML
```

Estructura que debes ver:

```
LaboratorioML/
├── .gitignore
├── LaboratorioML.ipynb
├── requirements.txt
├── SETUP.md
├── data/
│   ├── README.md
│   ├── reglamento_graduacion.pdf              (5 páginas)
│   ├── reglamento_general_ley_organica.pdf    (22 páginas)
│   └── rgaa_ues.pdf                           (46 páginas)
├── docs/
├── results/
│   └── graficos/
└── src/
```

---

## 2. Crear el entorno virtual

```bash
python3 --version          # debe ser 3.10 o superior
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

El prompt debe quedar con el prefijo `(.venv)`.

---

## 3. Instalar dependencias

```bash
pip install -r requirements.txt
```

Tarda entre 3 y 8 minutos: `torch` pesa cerca de 200 MB en macOS.

### Si `faiss-cpu` falla en la instalación

En Apple Silicon puede ocurrir. Alternativa por conda:

```bash
# solo si el pip install de faiss-cpu falló
pip install faiss-cpu --no-cache-dir
```

Si sigue fallando, avísame: el Bloque 7 se puede implementar con
`numpy` + producto interno como respaldo, pero **la rúbrica pide FAISS
explícitamente (3 de los 15 puntos del criterio 9)**, así que conviene resolverlo.

---

## 4. Configurar VS Code

1. Instala las extensiones **Python** y **Jupyter** (ambas de Microsoft).
2. Abre la carpeta: `File > Open Folder...` → `LaboratorioML`.
3. Abre `LaboratorioML.ipynb`.
4. Arriba a la derecha, clic en **Select Kernel** → **Python Environments** →
   selecciona el que diga `.venv (Python 3.x)`.

Si el kernel no aparece:

```bash
source .venv/bin/activate
python -m ipykernel install --user --name lab-ml --display-name "Python (LaboratorioML)"
```

Luego recarga VS Code (`Cmd+Shift+P` → *Developer: Reload Window*) y vuelve a elegir el kernel.

---

## 5. Inicializar el repositorio Git

La rúbrica exige **evidencia del proceso de desarrollo mediante commits**, así que hay
que ir haciendo un commit por bloque, no uno solo al final.

```bash
git init
git add .
git commit -m "chore: add project structure, dependencies and UES source documents"
```

Luego crea el repositorio vacío en GitHub y conéctalo:

```bash
git remote add origin https://github.com/TU_USUARIO/LaboratorioML.git
git branch -M main
git push -u origin main
```

---

## 6. Ejecutar el Bloque 0

Ejecuta las cuatro celdas de código del notebook en orden (`Shift+Enter`).

La celda **0.4** descarga el primer modelo (~500 MB) — la primera vez tarda unos
minutos, después lee la caché local.

### Qué debes obtener

| Celda | Salida esperada |
|---|---|
| 0.1 | Todas las librerías con versión, ninguna con `NO INSTALADA` |
| 0.2 | Dispositivo `mps` (Apple Silicon) o `cpu` (Intel) |
| 0.3 | Tabla con 5, 22 y 46 páginas y `Texto extraíble = Sí` en las tres filas |
| 0.4 | Respuesta `16 de febrero de 1841` con score alto |

---

## 7. Reportarme el resultado

Cuando termines, pégame:

1. La salida de la celda **0.1** (versiones).
2. La salida de la celda **0.2** (dispositivo).
3. La salida de la celda **0.4** (respuesta, score y tiempos).

Con eso ajusto los bloques siguientes a tu hardware real y continúo con el
**Paso 2: Bloques 1–4** (fundamentos, QA básica, contexto propio de 300 palabras con
10 preguntas, y análisis de score y `top_k`).

También necesito los datos de portada:

- Nombre completo y carné
- Nombre del docente
- Nombre exacto de la asignatura o curso de especialización
- Fecha de entrega
- URL del repositorio GitHub

---

## Commit sugerido al cerrar este paso

```bash
git add .
git commit -m "feat: add environment verification block and source document validation"
```
