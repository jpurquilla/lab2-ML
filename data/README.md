# Documentos fuente

Documentos oficiales de la Universidad de El Salvador utilizados como corpus del laboratorio.
Todos son documentos públicos con capa de texto extraíble (no escaneados), verificado con `pypdf`.

| Archivo | Páginas | Caracteres extraídos | Uso en el laboratorio |
|---|---|---|---|
| `reglamento_graduacion.pdf` | 5 | ~20,200 | Bloque 6 — Actividad Individual: documento de al menos 5 páginas, chunking y 10 preguntas |
| `reglamento_general_ley_organica.pdf` | 22 | ~92,500 | Bloque 8 — documento extenso, parte del corpus del asistente UES |
| `rgaa_ues.pdf` | 46 | ~182,300 | Bloques 7 y 9 — RAG: documento técnico de al menos 20 páginas |

## Fuentes

- **Reglamento General de Procesos de Graduación de la Universidad de El Salvador**
  Acuerdo No. 74/99-2001 (IV), Asamblea General Universitaria.
  Descargado de: <https://www.jurisprudencia.ues.edu.sv/rrii/documentos/REGLAMENTO%20GENERAL%20DE%20PROCESOS%20DE%20GRADUACI%C3%93N%20DE%20LA%20UNIVERSIDAD%20DE%20EL%20SALVADOR.pdf>

- **Reglamento General de la Ley Orgánica de la Universidad de El Salvador**
  Acuerdo No. 70/99-2001 (VI), Asamblea General Universitaria.
  Descargado de: <https://secretariageneral.ues.edu.sv/index.php?option=com_phocadownload&view=category&id=1%3Aleyes&download=18%3Areglamentoues&Itemid=119>

- **Reglamento de la Gestión Académico-Administrativa de la Universidad de El Salvador**
  Acuerdo N° 106/2011-2013, Asamblea General Universitaria.
  Descargado de: <https://genero.ues.edu.sv/wp-content/uploads/sites/15/2024/09/REGLAMENTO-DE-LA-GESTION-ACADEMICO-ADMINISTRATIVA-DE-LA-UES.pdf>

## Nota

Los PDF se conservan en el repositorio porque son livianos (< 300 KB cada uno) y son
necesarios para reproducir los experimentos. Los pesos de los modelos Transformer y
Sentence Transformer **no** se incluyen: se descargan automáticamente desde Hugging Face
al ejecutar el notebook.
