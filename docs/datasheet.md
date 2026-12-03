# Datasheet del conjunto de datos

Estructura basada en *Datasheets for Datasets* (Gebru et al., 2021). Describe dos cosas:

1. el conjunto original **Severstal: Steel Defect Detection** (Kaggle);
2. el **conjunto derivado** que genera este proyecto: particiones sin fuga y tiles en formato YOLO-seg.

Las cifras se calcularon sobre los archivos descargados (`data/raw/`) y los generados por el proyecto (`data/splits/`, `data/yolo/`), salvo donde se indica otra fuente. Lo que el proveedor no documenta se marca como **no documentado**.

---

## 1. Motivación

**¿Para qué se creó el conjunto original?**
Para la competencia de Kaggle *Severstal: Steel Defect Detection*, organizada por Severstal, empresa siderúrgica. El objetivo era localizar y clasificar defectos superficiales en imágenes de láminas de acero para automatizar la inspección visual.

**¿Quién lo creó y quién lo financió?**
Severstal, a través de Kaggle. No se publicaron detalles sobre el equipo de anotación ni sobre la financiación.

**¿Para qué lo usa este proyecto?**
Para entrenar y evaluar un sistema que, a partir de una imagen de la lámina, detecte, segmente y clasifique cuatro tipos de defecto en tiempo real en CPU. Es un proyecto académico, sin fines comerciales.

---

## 2. Composición

**¿Qué representa cada instancia?**
Una fotografía de la superficie de una lámina de acero plana, de 1600×256 px.

- **Formato del archivo:** JPG de 3 canales, pero los tres canales son idénticos. Lo comprobamos en una muestra de 50 imágenes, así que en la práctica son imágenes en escala de grises.
- **Etiquetas de cada imagen:** cero o más máscaras de defecto, cada una asociada a una de 4 clases.

**¿Cuántas instancias hay?**

| Elemento | Cantidad |
|---|---|
| Imágenes etiquetadas (`train_images/`) | 12,568 |
| Imágenes con al menos un defecto | 6,666 (53.0 %) |
| Imágenes sin defecto | 5,902 (47.0 %) |
| Filas de anotación (`train.csv`, una por imagen y clase presente) | 7,095 |
| Imágenes de test de Kaggle **sin etiquetas** (`test_images/`) | 5,506 (no se usan en este proyecto) |

**¿Qué etiquetas tiene?**
- `train.csv` tiene tres columnas: `ImageId`, `ClassId` (de 1 a 4) y `EncodedPixels`.
- La máscara de cada clase se codifica en **RLE** (*run-length encoding*): pares de posición inicial y longitud. Las posiciones van de arriba hacia abajo y después de izquierda a derecha, empezando en 1.
- La decodificación se verificó visualmente en `notebooks/01_eda.ipynb` (sección 4).
- Las imágenes sin defecto no aparecen en `train.csv`.

**¿Qué significan las clases?**
**No documentado.** Severstal no publicó qué tipo físico de defecto corresponde a cada `ClassId`. Por eso en el proyecto se llaman `defecto_1` a `defecto_4`.

**Distribución de clases (imágenes que contienen cada clase):**

| Clase | Imágenes | % del total | Regiones (componentes conexos) | Área media (px) | Área mediana (px) | Área p95 (px) |
|---|---|---|---|---|---|---|
| defecto_1 | 897 | 7.1 % | 3,082 | 1,269 | 878 | 3,515 |
| defecto_2 | 247 | 2.0 % | 321 | 2,600 | 2,278 | 5,709 |
| defecto_3 | 5,150 | 41.0 % | 14,648 | 8,964 | 4,206 | 35,614 |
| defecto_4 | 801 | 6.4 % | 1,907 | 14,438 | 7,701 | 50,860 |

- **Desbalance:** la clase más común (defecto_3) aparece en 20.9 veces más imágenes que la más rara (defecto_2).
- **Clases por imagen:** 6,239 imágenes tienen una sola clase, 425 tienen dos y 2 tienen tres. Es decir, el 93.6 % de las imágenes con defecto tiene una sola clase. La combinación más frecuente es defecto_3 con defecto_4, presente en 284 imágenes.
- **Tamaño de los defectos:** varía mucho. Va desde regiones de 1 px (defecto_3 y defecto_4) hasta 329,859 px en defecto_3, que equivale al 80 % de la imagen. defecto_1 tiene las regiones más pequeñas (mediana de 878 px).
- **Defectos más anchos que un tile de 320 px:** el 5.4 % de las regiones.
- Figuras: [`eda_distribucion_clases.png`](figuras/eda_distribucion_clases.png), [`eda_coocurrencia.png`](figuras/eda_coocurrencia.png), [`eda_area_defectos.png`](figuras/eda_area_defectos.png), [`eda_ejemplos_por_clase.png`](figuras/eda_ejemplos_por_clase.png).



**¿Hay relaciones entre instancias?**
El conjunto **no incluye** ID de bobina, de lámina ni de posición, pero hay imágenes casi duplicadas: recortes contiguos o repetidos de la misma lámina. Para detectarlas usamos el hash perceptual (ver sección 4):

- 95 grupos tienen más de una imagen y suman 359 imágenes en total.
- El grupo más grande tiene 99 imágenes.
- En total quedan 12,304 grupos.

**¿Es una muestra?**
Sí, de la producción de Severstal. El proveedor **no documenta** cómo se seleccionaron las imágenes. La proporción cercana al 50 % de imágenes con defecto sugiere que la muestra está enriquecida respecto a una línea real, donde los defectos deberían ser menos frecuentes.

**¿Hay ruido o errores en las etiquetas?**
- Hay regiones muy pequeñas (desde 1 px) que pueden ser ruido. El 0.33 % de las regiones mide menos de 30 px y se descarta al generar los tiles.
- La precisión de las máscaras y el acuerdo entre anotadores **no están documentados**.
- En la inspección de errores de este proyecto (`docs/figuras/*_errores/`) aparecen casos de "mala localización" en los que la anotación cubre zonas mucho más amplias o más estrechas que el defecto visible. No se cuantificó cuántos se deben a errores de etiqueta.

**¿Hay datos personales o sensibles?**
No. Son imágenes de superficies metálicas, sin personas, texto identificable ni metadatos de operarios.

---

## 3. Proceso de recolección

- **Captura:** cámaras de inspección en la línea de producción de Severstal. Hardware, iluminación, velocidad de la línea y tipo de acero: **no documentados**.
- **Periodo:** **no documentado**. La competencia se publicó en Kaggle en 2019.
- **Anotación:** máscaras de segmentación por clase. Quién anotó, con qué herramienta y con qué protocolo: **no documentado**.
- **Consentimiento:** no aplica (no hay personas).

---

## 4. Preprocesamiento y conjunto derivado (este proyecto)

Todo el proceso es determinista con semilla 42 y se reproduce con:

```bash
python data/download.py
python src/prepare_split.py
python src/make_yolo_dataset.py
```

### 4.1 Particiones sin fuga (`src/prepare_split.py`)

1. **Hash perceptual:** se calcula un dHash de 256 bits por imagen.
2. **Agrupación:** dos imágenes con una distancia de Hamming ≤ 12 se consideran del mismo grupo. Los grupos son las componentes conexas (union-find).
3. **Asignación por grupos:** `StratifiedGroupKFold` con 20 folds. Cada grupo completo cae en una sola partición.
   - Se estratifica por la **clase más rara presente** en la imagen, o "sin defecto".
   - Así la clase 2 aparece en las tres particiones.
4. **Reparto de folds:** 3 a test, 3 a val y 14 a train.
5. **Verificación:** el script comprueba con un `assert` que ningún grupo quede repartido en dos particiones.

| Partición | Imágenes | Con defecto | defecto_1 | defecto_2 | defecto_3 | defecto_4 |
|---|---|---|---|---|---|---|
| train | 8,905 (70.9 %) | 4,766 (53.5 %) | 622 | 175 | 3,704 | 575 |
| val | 1,795 (14.3 %) | 927 (51.6 %) | 126 | 26 | 715 | 114 |
| test | 1,868 (14.9 %) | 973 (52.1 %) | 149 | 46 | 731 | 112 |

- **Archivos generados:** `data/splits/split.csv`, con la asignación de cada imagen, y `data/splits/split_summary.csv`. Ambos están versionados en git.
- **Uso de cada partición:**
  - test se usó **una sola vez**, para el reporte final.
  - Los umbrales por clase y la selección de modelos se hicieron en val.

### 4.2 Tiles para YOLO-seg (`src/make_yolo_dataset.py`)

- **Por qué tiles:** redimensionar 1600×256 a un cuadrado hace que se pierdan los defectos finos. Cortar la imagen en **5 tiles de 320×256** sin solapamiento conserva la resolución nativa.
- **Conversión de etiquetas:**
  1. Se decodifica la máscara RLE de cada clase.
  2. Se recorta al tile.
  3. Se extraen sus componentes conexos con `cv2.findContours`.
  4. Cada componente se simplifica a un polígono con `approxPolyDP` (ε = 1 px) y se escribe con coordenadas normalizadas.
- **Filtro de ruido:** se descartan las regiones de menos de 30 px de área (`--min-area 30`).
- **Submuestreo de fondo:**
  - En train solo se conserva el 25 % de los tiles sin defecto (`--neg-keep 0.25`).
  - En val y test se conservan **todos** los tiles, para que la evaluación sea realista.
- **Formato:** JPG con calidad 95, una sola banda (escala de grises).

| Partición | Tiles | Tiles con defecto | Instancias (polígonos) |
|---|---|---|---|
| train | 19,050 | 10,494 | 17,408 |
| val | 8,975 | 2,087 | 3,541 |
| test | 9,340 | 2,045 | 3,310 |

**Efectos secundarios conocidos:**
- Un defecto que cruza el borde entre dos tiles se convierte en dos instancias. Afecta al 5.4 % de las regiones originales, las más anchas que un tile.
- El filtro de 30 px elimina el 0.33 % de las regiones.
- La U-Net (E2) **no usa** los tiles: trabaja con la imagen completa de 1600×256 y las máscaras decodificadas directamente desde el RLE.

### 4.3 Aumento de datos (solo en entrenamiento)

- **YOLO:**
  - Volteo horizontal y vertical (p = 0.5), brillo (`hsv_v` 0.3), escala (±25 %) y mosaico (se desactiva en las últimas 5 épocas).
  - No se usa rotación ni variación de tono o saturación, porque las imágenes son en escala de grises.
- **U-Net:** volteo horizontal y vertical (p = 0.5 cada uno) y, con p = 0.5, ajuste lineal de contraste (×0.8–1.2) y brillo (±20 niveles) (`src/unet.py`).

### 4.4 ¿Se conservan los datos crudos?

Sí. `data/raw/` no se modifica; el conjunto derivado se regenera desde cero en cada ejecución. Ni los datos crudos ni los tiles se suben a git (ver [`data/README.md`](../data/README.md)).

---

## 5. Usos

**Usos en este proyecto:** entrenamiento y comparación de YOLO26n-seg, YOLO26s-seg y U-Net ResNet34, más la demo en tiempo real. Ver [`experimentos.md`](experimentos.md).

**Usos apropiados:** investigación y docencia en detección y segmentación de defectos industriales, desbalance de clases y segmentación de objetos alargados.

**Usos no recomendados o con precaución:**
- **Desplegar en otra planta, cámara o tipo de acero sin reentrenar ni validar.** Todo el conjunto viene de una sola fuente y se desconocen las condiciones de captura.
- **Estimar la tasa real de defectos.** La proporción de defectuosas (~53 %) probablemente no refleja la de la producción.
- **Interpretar las clases como tipos de defecto concretos** (por ejemplo, "rayón" o "picadura"). El proveedor no publicó ese significado.
- **Tomar decisiones de rechazo automático sin supervisión humana.** El modelo final tiene 102 falsos negativos en test (ver [`experimentos.md`](experimentos.md#evaluación-final-en-test-final_e1_openvino_testjson)).

**Riesgos de sesgo:**
- defecto_2 tiene solo 247 imágenes (26 en val y 46 en test), así que sus métricas tienen mucha varianza.
- defecto_3 domina el entrenamiento y la mayoría de los errores.

---

## 6. Distribución

- **Fuente oficial:** <https://www.kaggle.com/competitions/severstal-steel-defect-detection/data>
- **Acceso:** requiere una cuenta de Kaggle, **aceptar las reglas de la competencia** y un token de API. El script `data/download.py` automatiza la descarga.
- **Licencia:** la que establecen las reglas de la competencia en Kaggle. Este repositorio **no redistribuye** las imágenes ni las anotaciones. Solo publica:
  - `data/splits/split.csv`, que contiene únicamente los nombres de archivo y la asignación de cada imagen a una partición;
  - las figuras derivadas en `docs/figuras/`.

---

## 7. Mantenimiento

- **Conjunto original:** la competencia terminó y Kaggle no anuncia actualizaciones. No hay un canal de erratas conocido.
- **Conjunto derivado:** lo mantiene el equipo del proyecto. Cualquier cambio en los umbrales de duplicados, el reparto de particiones, `--neg-keep` o `--min-area` debe:
  1. regenerar `split.csv` y los tiles;
  2. volver a entrenar y evaluar;
  3. documentarse en [`experimentos.md`](experimentos.md).

