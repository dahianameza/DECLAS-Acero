# Detección y clasificación de defectos en láminas de acero


## 1. Problema y usuario

Inspección visual automática de láminas de acero planas en la línea de producción.

El usuario es el operador o ingeniero de calidad, que necesita detectar, localizar y clasificar defectos superficiales en tiempo real para separar el material defectuoso. El sistema recibe una imagen de la lámina y devuelve:

- qué tipos de defecto hay (4 clases);
- dónde están (caja y máscara);
- con qué confianza.

La pantalla muestra uno de tres estados: **SIN DEFECTOS**, **REVISAR: confianza baja** o **DEFECTO DETECTADO**.

## 2. Integrantes

| Nombre completo | Código |
|---|---|
| Dahiana Meryssu Meza Martínez | 221858722 |

## 3. Conjunto de datos

- **Fuente:** [Severstal: Steel Defect Detection (Kaggle)](https://www.kaggle.com/competitions/severstal-steel-defect-detection/data). Son 12,568 imágenes etiquetadas de 1600×256 px en escala de grises, con 4 clases de defecto anotadas como máscaras RLE.
- **Licencia de uso:** reglas de la competencia de Kaggle. Los datos no se redistribuyen; cada usuario los descarga con su propia cuenta mediante `data/download.py`.
- **Particiones:** 70/15/15. Los casi duplicados se agrupan por hash perceptual para que no queden repartidos entre particiones, y la división se estratifica por la clase más rara presente (ver `src/prepare_split.py`). El conjunto de test solo se usó para el reporte final.

| Partición | Imágenes | Con defecto | defecto_1 | defecto_2 | defecto_3 | defecto_4 |
|---|---|---|---|---|---|---|
| train | 8,905 | 4,766 (53.5 %) | 622 | 175 | 3,704 | 575 |
| val | 1,795 | 927 (51.6 %) | 126 | 26 | 715 | 114 |
| test | 1,868 | 973 (52.1 %) | 149 | 46 | 731 | 112 |

- **Desbalance:** defecto_3 domina el conjunto y defecto_2 es muy escaso. El análisis exploratorio está en [`notebooks/01_eda.ipynb`](notebooks/01_eda.ipynb), con figuras en [`docs/figuras/`](docs/figuras/) (`eda_*.png`).
- **Datasheet:** [`docs/datasheet.md`](docs/datasheet.md)

## 4. Arquitectura

```mermaid
flowchart LR
    A[Imagen 1600×256<br/>escala de grises] --> B[YOLO26n-seg<br/>OpenVINO FP32]
    B --> C[Detecciones:<br/>clase + caja + máscara + confianza]
    C --> D{Umbral por clase<br/>elegido en val}
    D -->|ninguna ≥ umbral| E[SIN DEFECTOS]
    D -->|solo entre umbral/2 y umbral| F[REVISAR: confianza baja]
    D -->|alguna ≥ umbral| G[DEFECTO DETECTADO]
```

- **Modelo principal (E1):** YOLO26n-seg, un modelo de segmentación de instancias que da clase, caja, máscara y confianza en una sola pasada y sin NMS.
  - Fine-tuning desde COCO sobre tiles de 320×256 a resolución nativa. Cortar en tiles evita que los defectos finos se pierdan al redimensionar.
  - En inferencia procesa la imagen completa de 1600×256.
  - Se exporta a OpenVINO para la CPU.
- **Alternativas comparadas:**
  - E2: U-Net con encoder ResNet34 y una cabeza de clasificación, sobre la imagen completa.
  - E3: YOLO26s-seg, la variante más grande de la misma familia.
- **Por qué E1:** su calidad es prácticamente igual a la de E3 (F1 macro 0.911 frente a 0.912 en val), es el único que supera 10 FPS en CPU tras exportarse y es el más liviano.
- Justificación completa y todos los experimentos: [`docs/experimentos.md`](docs/experimentos.md).

## 5. Resultados principales

### Comparación de modelos en val (1,795 imágenes)

| Modelo | mask mAP@0.5 | mask mAP@0.5:0.95 | box mAP@0.5 | Dice Kaggle | Dice en positivas | F1 macro | ms/imagen (CPU) | Tamaño (MB) |
|---|---|---|---|---|---|---|---|---|
| **E1 YOLO26n-seg** | 0.542 | 0.249 | 0.569 | 0.943 | 0.647 | 0.911 | 140.4 | 6.5 |
| E2 U-Net ResNet34 | — | — | — | 0.906 | 0.255 | 0.645 | 633.6 | 97.9 |
| E3 YOLO26s-seg | 0.576 | 0.266 | 0.621 | 0.943 | 0.667 | 0.912 | 326.6 | 23.3 |

### Modelo final en test (1,868 imágenes, umbrales elegidos en val)

| Modelo | Dice Kaggle | Dice en positivas | F1 macro | Exactitud binaria (¿hay defecto?) | ms/imagen (CPU) | FPS |
|---|---|---|---|---|---|---|
| **E1 YOLO26n-seg + OpenVINO** | **0.937** | **0.608** | **0.881** | **0.933** | 121.8 | 8.2 |

### Latencia en CPU antes y después de exportar (E1, 100 imágenes de val)

| Formato | Tamaño (MB) | ms media | ms p95 | FPS |
|---|---|---|---|---|
| PyTorch | 6.5 | 144.9 | 189.3 | 6.9 |
| ONNX | 11.1 | 89.0 | 130.1 | 11.2 |
| OpenVINO | 11.3 | 79.6 | 110.9 | 12.6 |

**Notas:**
- **Dice Kaggle:** cuenta como acierto las parejas imagen-clase sin defecto real ni predicho, por eso sale alto en todos los modelos.
- **Dice en positivas:** se calcula solo sobre las imágenes que tienen el defecto; es la métrica que distingue a los modelos.
- **mAP:** se calcula a nivel de tile. No aplica a la U-Net porque no produce instancias.
- **Precisión del modelo exportado:** OpenVINO da las mismas predicciones que PyTorch (F1 y Dice idénticos en val).
- **Detalle de latencia:** ver [`docs/robustez_y_despliegue.md`](docs/robustez_y_despliegue.md).

## 6. Instalación y reproducción

**Hardware usado:**
- **Entrenamiento de E1–E3:** GPU en la nube (Linux). La U-Net registró una Tesla T4. Usamos Python 3.13, PyTorch 2.11 y Ultralytics 8.4.52.
- **Evaluación, latencia y demo:** portátil con AMD Ryzen 7 7730U, 15.4 GB de RAM y Windows 11, sin GPU dedicada. Usamos Python 3.11, PyTorch 2.5.1 (CPU), Ultralytics 8.4.52 y OpenVINO 2026.5.

**Instalación y datos:**

```bash
python -m venv .venv && .venv\Scripts\activate        # Windows  (Linux/Mac: source .venv/bin/activate)
pip install -r requirements.txt
python data/download.py                                # requiere token de Kaggle, ver el docstring del script
python src/prepare_split.py && python src/make_yolo_dataset.py
```

**Entrenamiento (se recomienda GPU):**

```bash
python src/train_yolo.py                                                     # E1 -> runs/segment/e1_yolo26n_seg
python src/train_unet.py --name e2_unet                                      # E2 -> runs/unet/e2_unet
python src/train_yolo.py --model yolo26s-seg.pt --name e3_yolo26s_seg        # E3 -> runs/segment/e3_yolo26s_seg
```

**Evaluación en val y exportación:**

```bash
python src/evaluate_yolo.py --weights runs/segment/e1_yolo26n_seg/weights/best.pt --name e1_yolo26n_seg --split val
python src/evaluate_unet.py --weights runs/segment/e2_unet/weights/best.pt --name e2_unet --split val
python src/evaluate_yolo.py --weights runs/segment/e3_yolo26s_seg/weights/best.pt --name e3_yolo26s_seg --split val
python src/export_benchmark.py --weights runs/segment/e1_yolo26n_seg/weights/best.pt --name e1_yolo26n_seg   # E4
```

**Evaluación final en test.** Primero se corre en val para fijar los umbrales y después en test:

```bash
python src/evaluate_yolo.py --weights runs/segment/e1_yolo26n_seg/weights/best_openvino_model --name final_e1_openvino --split val --skip-tiles
python src/evaluate_yolo.py --weights runs/segment/e1_yolo26n_seg/weights/best_openvino_model --name final_e1_openvino --split test --skip-tiles
```

Los resultados se guardan en `eval/results/` y las figuras en `docs/figuras/`.

**Detalles a tener en cuenta:**
- `train_unet.py` guarda en `runs/unet/<nombre>`. En este repositorio los pesos de E2 se movieron a mano a `runs/segment/e2_unet/`.
- `openvino` no está en `requirements.txt`. Ultralytics lo instala automáticamente la primera vez que se exporta a ese formato.

[POR COMPLETAR: consolidar en ≤5 comandos con un script `reproduce`]

## 7. Demo en tiempo real

```bash
python app/demo.py                      # banda simulada con imágenes de test
python app/demo.py --solo-defectos      # banda solo con imágenes que tienen defectos
python app/demo.py --source 0           # cámara web (también acepta una carpeta o un .mp4)
```

- **Funcionamiento:**
  - La demo simula una cámara sobre la línea: las imágenes de test se apilan como una lámina continua que avanza.
  - Usa por defecto el modelo E1 exportado a OpenVINO.
  - El umbral se ajusta en vivo con la barra o con las teclas `+` y `-`. `p` pausa y `q` o `Esc` cierra la ventana.
- **Rendimiento medido en el portátil (595 cuadros, `eval/results/demo_rendimiento.json`):**
  - 8.0 FPS de media.
  - 124.5 ms por cuadro (p95 173.7 ms), de los cuales 103.4 ms corresponden al modelo.

## 8. Video de respaldo

[`docs/figuras/demo_respaldo.mp4`](docs/figuras/demo_respaldo.mp4), generado con:

```bash
python app/demo.py --save docs/figuras/demo_respaldo.mp4 --max-frames 600
```

## 9. Limitaciones

- **Velocidad en uso real:**
  - El objetivo de 10 FPS en CPU solo se cumple en el benchmark aislado con OpenVINO (12.6 FPS).
  - Con la imagen completa y la interfaz de la demo, el sistema queda en unos 8 FPS en el portátil usado.
  - No se probó la cuantización INT8.
- **Defectos que pasan sin detectarse:**
  - En test hubo 102 falsos negativos frente a 90 falsos positivos.
  - Las clases con menos ejemplos (defecto_1 y defecto_2) son las que más empeoran de val a test: el recall de defecto_1 baja de 0.873 a 0.792 y el Dice en positivas de defecto_2 de 0.644 a 0.538.
- **Calidad de las máscaras:** el Dice en positivas de 0.61 en test indica que la forma exacta del defecto es aproximada. El sistema es más fiable para decir *si* hay un defecto y de qué tipo (F1 macro 0.88) que para delimitarlo con precisión.
- **Entrenamiento incompleto de E1:** su mejor época fue la última (40), así que probablemente no llegó a su techo.
- **U-Net (E2):** colapsó a máscaras vacías en las clases minoritarias desde la época 2. La comparación con esa arquitectura no es concluyente y habría que reentrenarla con muestreo balanceado.
- **Dominio de los datos:**
  - Todas las imágenes vienen de una sola fuente (Severstal), en escala de grises y con resolución fija.
  - No se evaluó con otra cámara, otra iluminación ni otro tipo de acero.
  - La "banda" de la demo es una simulación hecha con imágenes estáticas.

## 10. Uso de IA generativa y créditos

Se usó Claude (Anthropic) como apoyo para estructurar el repositorio, escribir código base y redactar la documentación a partir de los resultados obtenidos. El equipo revisó, ejecutó y validó todo el código.

**Créditos:**
- Ultralytics YOLO (AGPL-3.0).
- segmentation-models-pytorch.
- OpenVINO.
- Severstal y Kaggle, por el conjunto de datos.
