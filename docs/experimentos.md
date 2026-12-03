# Bitácora de experimentos

Los umbrales de confianza por clase se eligen en **val** (rejilla de umbrales que maximiza el F1 de cada clase) y se congelan antes de evaluar. El conjunto de **test** se usó una sola vez, con el modelo ganador ya exportado (sección [Resultado final en test](#resultado-final-en-test)). Por eso la comparación entre modelos se hace en **val**.

## Resumen

### Comparación de modelos (val: 1,795 imágenes completas de 1600×256, 927 con defecto)

| ID | Carpeta en `runs/segment/` | Modelo | Entrada de entrenamiento | Épocas (mejor) | mask mAP@0.5 | mask mAP@0.5:0.95 | box mAP@0.5 | Dice Kaggle | Dice en positivas (media) | F1 macro | ms/img CPU | Tamaño (MB) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| E1-smoke (val, 300 img) | `e1_smoke` | YOLO26n-seg | tiles 320×256, 25 % de train | 10 (9) | 0.251 | 0.101 | 0.261 | 0.906 | 0.394 | 0.564 | 140.7 | 6.5 |
| E1 | `e1_yolo26n_seg` | YOLO26n-seg | tiles 320×256 | 40 (40) | 0.542 | 0.249 | 0.569 | 0.943 | 0.647 | 0.911 | 140.4 | 6.5 |
| E2 | `e2_unet` | U-Net ResNet34 + cabeza de clasificación | 1600×256 | 8 (1), early stopping | — | — | — | 0.906 | 0.255 | 0.645 | 633.6 | 97.9 |
| E3 | `e3_yolo26s_seg` | YOLO26s-seg | tiles 320×256 | 40 (37) | 0.576 | 0.266 | 0.621 | 0.943 | 0.667 | 0.912 | 326.6 | 23.3 |
| E4 | `e1_yolo26n_seg/weights/best_openvino_model` | E1 exportado a OpenVINO (FP32) | — | — | — | — | — | 0.943 | 0.647 | 0.911 | 126.1 | 11.3 |

**Cómo leer la tabla:**
- **mAP de máscara y de caja:** se calculan a nivel de tile con `model.val` de Ultralytics. No aplican a la U-Net, que no produce instancias. Para E4 no se recalcularon porque el modelo exportado da las mismas predicciones (ver [E4](#e4-exportación-y-latencia-en-cpu)).
- **Dice Kaggle:** promedio sobre todas las parejas imagen-clase. Cuenta como 1 los casos donde no hay defecto real ni predicho. Como la mayoría de las parejas están vacías, el valor queda inflado (≥ 0.90 en todos los modelos).
- **Dice en positivas:** promedio de las 4 clases del Dice calculado solo en las imágenes que sí tienen el defecto. Es la métrica que mejor separa los modelos.
- **ms/img CPU:** latencia medida durante la evaluación, con imagen completa y máscaras a resolución completa, en el portátil del equipo (AMD Ryzen 7 7730U). Para E1–E3 corresponde al modelo en PyTorch.

### Resultado final en test

| Modelo | Split | Dice Kaggle | Dice en positivas (media) | F1 macro | Exactitud binaria (¿hay defecto?) | ms/img CPU | FPS |
|---|---|---|---|---|---|---|---|
| E1 + OpenVINO (umbrales de val) | val | 0.943 | 0.647 | 0.911 | 0.958 | 112.8 | 8.9 |
| E1 + OpenVINO (umbrales de val) | **test** | **0.937** | **0.608** | **0.881** | **0.933** | 121.8 | 8.2 |

## Hardware

- **Entrenamiento de E1-smoke:** CPU local (AMD Ryzen 7 7730U, 15.4 GB de RAM, Windows, sin GPU dedicada).
- **Entrenamiento de E1, E2 y E3:** GPU en la nube (Linux). E2 registró una Tesla T4. Usamos Python 3.13, Ultralytics 8.4.52 y PyTorch 2.11.
- **Evaluación, latencia y demo:** CPU local (AMD Ryzen 7 7730U, Windows).

### Prueba corta (e1_smoke)

- **Configuración:** 25 % de los datos de entrenamiento, 10 épocas, batch 16, tiles de 320 px, CPU.
- **Hardware:** AMD Ryzen 7 7730U, 15.4 GB de RAM, Windows, sin GPU dedicada.
- **Tiempo:** ~91.57 minutos por época, ~915.72 minutos en total.
- **Interrupción:** se detuvo después de la época 8 y se reanudó desde el respaldo `last.pt` con `yolo train resume`. Por eso esta corrida no tiene `experiment.json`.
- **Resultados en validación (300 imágenes):**
  - mask mAP@0.5 = 0.251 y F1 macro = 0.564.
  - Dice en positivas: defecto_1 0.35, defecto_2 0.00, defecto_3 0.61, defecto_4 0.62.
  - defecto_2 tenía solo 2 imágenes positivas y el modelo no detectó ninguna.
  - **Conclusión:** el pipeline completo funcionaba de punta a punta (datos → tiles → entrenamiento → evaluación). Con tan pocos datos y épocas el modelo no aprende las clases raras, y en CPU un entrenamiento completo no era viable. Por eso E1–E3 se entrenaron en GPU.
  - **Figuras:** [curvas](figuras/e1_smoke_curvas_entrenamiento.png), [confusión](figuras/e1_smoke_val_confusion.png), [errores](figuras/e1_smoke_val_errores/).

## E1: YOLO26n-seg

- **Hipótesis:** un modelo de segmentación de instancias ligero alcanza un Dice competitivo y más de 10 FPS en CPU.
- **Configuración:**
  - Pesos iniciales: `yolo26n-seg.pt` (preentrenado en COCO).
  - Tiles de 320×256 a resolución nativa. En train se conserva el 25 % de los tiles sin defecto.
  - 40 épocas, patience 10, batch 16, `lr0` 0.01, semilla 42.
  - Aumentos: volteo horizontal y vertical (0.5), brillo (`hsv_v` 0.3), escala 0.25 y mosaico (se desactiva en las últimas 5 épocas). No se usa rotación ni color porque las imágenes son en escala de grises.
- **Entrenamiento:** 245 min en GPU. La mejor época fue la **40**, es decir, la última. El modelo seguía mejorando y probablemente se beneficiaría de más épocas.
- **Resultados en val:**

| Clase | mask AP@0.5 | Dice en positivas | IoU global | Precisión | Recall | F1 | Positivas |
|---|---|---|---|---|---|---|---|
| defecto_1 | 0.500 | 0.586 | 0.434 | 0.973 | 0.873 | 0.921 | 126 |
| defecto_2 | 0.563 | 0.644 | 0.523 | 0.846 | 0.846 | 0.846 | 26 |
| defecto_3 | 0.609 | 0.663 | 0.478 | 0.917 | 0.943 | 0.930 | 715 |
| defecto_4 | 0.496 | 0.694 | 0.543 | 0.955 | 0.939 | 0.947 | 114 |

- **Errores (185 en total):** 73 falsos positivos, 68 falsos negativos y 44 de mala localización. Defecto_3 concentra la mayoría (61 FP, 41 FN, 38 ML) por ser la clase más frecuente y de forma más variable.
- **Hipótesis:** se cumple en parte. La calidad es la mejor relación precisión/costo de los tres modelos. En CPU con PyTorch se queda en ~7 FPS y solo pasa de 10 FPS después de exportarlo (E4).
- **Figuras:** [curvas](figuras/e1_yolo26n_curvas_entrenamiento.png), [confusión](figuras/e1_yolo26n_seg_val_confusion.png), [errores](figuras/e1_yolo26n_seg_val_errores/).

## E2: U-Net ResNet34 + cabeza de clasificación

> Nota: dentro de `experiment.json` y `e2_unet_val.json` esta corrida aparece con el nombre interno `e3_unet_r34`, que corresponde a la numeración anterior de los experimentos.

- **Hipótesis:** un enfoque en dos etapas sobre la imagen completa evita los cortes de los tiles y segmenta mejor los defectos alargados.
  - La primera etapa es una cabeza de clasificación que decide qué clases hay en la imagen.
  - La segunda es una U-Net con encoder ResNet34 que genera una máscara por clase.
- **Configuración:**
  - Entrada de 1600×256 completa, encoder preentrenado en ImageNet, 24.4 M de parámetros.
  - Pérdida: BCE + Dice para las máscaras, más BCE (peso 0.4) para la clasificación.
  - Adam con lr 3e-4, batch 8, hasta 30 épocas, early stopping con patience 7 sobre el Dice medio en positivas de val. Semilla 42.
  - En la inferencia, la máscara de una clase se vacía si la probabilidad de la cabeza de clasificación queda por debajo del umbral de esa clase.
- **Entrenamiento:** 56.3 min en una Tesla T4. La mejor época fue la **1** (Dice medio en positivas 0.307) y el early stopping cortó en la época 8.

| Época | Pérdida train | Pérdida val | Dice pos. defecto_1 | defecto_2 | defecto_3 | defecto_4 |
|---|---|---|---|---|---|---|
| 1 | 1.100 | 1.016 | 0.146 | 0.000 | 0.625 | 0.457 |
| 2 | 0.776 | 0.513 | 0.000 | 0.000 | 0.667 | 0.000 |
| 3 | 0.347 | 0.340 | 0.000 | 0.000 | 0.000 | 0.000 |
| 8 | 0.257 | 0.214 | 0.000 | 0.000 | 0.533 | 0.000 |

- **Diagnóstico:**
  - La pérdida baja de forma constante, pero el Dice de las clases minoritarias (1, 2 y 4) cae a 0 desde la época 2.
  - Es decir, el modelo colapsó a predecir máscaras vacías para esas clases, porque es el mínimo fácil cuando más del 90 % de los píxeles son fondo.
  - Solo defecto_3, la clase mayoritaria, se recupera.
  - Posibles correcciones que no alcanzamos a probar: muestreo balanceado por clase, Dice calculado por clase y solo en imágenes positivas, recortes aleatorios de la imagen, más épocas con un lr menor.
- **Resultados en val:**

| Clase | Dice en positivas | IoU global | Precisión | Recall | F1 |
|---|---|---|---|---|---|
| defecto_1 | 0.101 | 0.040 | 0.483 | 0.690 | 0.569 |
| defecto_2 | 0.000 | 0.000 | 0.250 | 0.538 | 0.341 |
| defecto_3 | 0.536 | 0.442 | 0.877 | 0.817 | 0.846 |
| defecto_4 | 0.381 | 0.265 | 0.830 | 0.816 | 0.823 |

- **Errores (595 en total, 3.2 veces los de E1):** 236 falsos positivos, 203 falsos negativos y 156 de mala localización.
- **Costo:** 633.6 ms por imagen en CPU (1.6 FPS) y 97.9 MB.
- **Hipótesis:** se rechaza con esta configuración. El Dice Kaggle (0.906) parece aceptable solo porque predecir vacío acierta en las imágenes sin defecto. El Dice en positivas (0.255) muestra que el modelo casi no segmenta las clases 1, 2 y 4. Además es el más lento y el más pesado.
- **Figuras:** [confusión](figuras/e2_unet_val_confusion.png), [errores](figuras/e2_unet_val_errores/).

## E3: YOLO26s-seg

> Nota: dentro de `experiment.json` esta corrida aparece con el nombre interno `e2_yolo26s_seg`.

- **Hipótesis:** un modelo de la misma familia pero más grande (variante *s*) mejora la segmentación de las clases difíciles a cambio de más latencia.
- **Configuración:** idéntica a E1 (mismos tiles, aumentos, épocas, patience y semilla). Solo cambian los pesos iniciales, que son `yolo26s-seg.pt`.
- **Entrenamiento:** 253.5 min en GPU. La mejor época fue la 37 de 40.
- **Resultados en val:**

| Clase | mask AP@0.5 | Dice en positivas | IoU global | Precisión | Recall | F1 |
|---|---|---|---|---|---|---|
| defecto_1 | 0.483 | 0.583 | 0.440 | 0.947 | 0.857 | 0.900 |
| defecto_2 | 0.684 | 0.668 | 0.533 | 0.917 | 0.846 | 0.880 |
| defecto_3 | 0.639 | 0.682 | 0.478 | 0.907 | 0.945 | 0.926 |
| defecto_4 | 0.496 | 0.734 | 0.564 | 0.910 | 0.974 | 0.941 |

- **Errores (193 en total):** 88 falsos positivos, 64 falsos negativos y 41 de mala localización.
- **Comparación con E1:**
  - mask mAP@0.5 sube de 0.542 a 0.576 (+0.034) y el Dice en positivas de 0.647 a 0.667 (+0.020). La mejora se concentra en defecto_2 y defecto_4.
  - El F1 macro (0.912 frente a 0.911) y el Dice Kaggle (0.943 en ambos) quedan prácticamente iguales.
  - La latencia en CPU es 2.3 veces mayor (326.6 frente a 140.4 ms) y el modelo pesa 3.6 veces más (23.3 frente a 6.5 MB).
- **Hipótesis:** se cumple en parte. Las máscaras mejoran algo, pero la clasificación no. Además, ni siquiera exportado llega a 10 FPS (4.6 FPS como máximo, ver E4).
- **Figuras:** [confusión](figuras/e3_yolo26s_seg_val_confusion.png), [errores](figuras/e3_yolo26s_seg_val_errores/).

## E4: Exportación y latencia en CPU

- **Hipótesis:** exportar el modelo a un runtime optimizado para CPU reduce la latencia lo suficiente para superar 10 FPS sin perder precisión.
- **Configuración:**
  - Script `src/export_benchmark.py`.
  - Se exportó a ONNX y a OpenVINO, ambos en FP32, con entrada fija de 1600×256 y batch 1.
  - La latencia se midió con 100 imágenes de val, máscaras a resolución completa y 5 imágenes de calentamiento.
  - Las variantes **INT8 y FP16 no se ejecutaron**. El script admite INT8 con `--int8`, pero queda como trabajo pendiente.
- **Latencia (detalle en [robustez_y_despliegue.md](robustez_y_despliegue.md)):**

| Modelo | Formato | Tamaño (MB) | ms media | ms p95 | FPS | Aceleración | ≥ 10 FPS |
|---|---|---|---|---|---|---|---|
| E1 YOLO26n | PyTorch | 6.5 | 144.9 | 189.3 | 6.9 | 1.00× | No |
| E1 YOLO26n | ONNX | 11.1 | 89.0 | 130.1 | 11.2 | 1.63× | Sí |
| E1 YOLO26n | **OpenVINO** | 11.3 | **79.6** | 110.9 | **12.6** | **1.82×** | **Sí** |
| E3 YOLO26s | PyTorch | 23.3 | 303.5 | 357.1 | 3.3 | 1.00× | No |
| E3 YOLO26s | ONNX | 41.8 | 217.5 | 280.0 | 4.6 | 1.40× | No |
| E3 YOLO26s | OpenVINO | 42.0 | 221.1 | 286.3 | 4.5 | 1.37× | No |

- **Precisión tras exportar:** se reevaluó E1 en OpenVINO sobre val (`e4_e1_openvino_val.json`). El F1 macro (0.9108), los umbrales y los conteos de error son idénticos a PyTorch, y el Dice Kaggle difiere en menos de 1e-8. **La exportación no pierde precisión.**
- **Latencia de punta a punta:**
  - En las corridas de evaluación (lectura de imagen + inferencia + máscaras) E1 en OpenVINO midió entre 112.8 y 126.1 ms por imagen (7.9–8.9 FPS), por encima de los 79.6 ms del benchmark aislado. La diferencia se debe a la variación de carga del portátil entre corridas.
  - En la demo ([`app/demo.py`](../app/demo.py), 595 cuadros, `eval/results/demo_rendimiento.json`) el modelo tarda 103.4 ms de media y el cuadro completo con dibujo 124.5 ms (p95 173.7 ms), es decir, **8.0 FPS**.
  - Video de respaldo: [demo_respaldo.mp4](figuras/demo_respaldo.mp4).
- **Hipótesis:** se cumple para E1 en el benchmark controlado (12.6 FPS con OpenVINO, 1.82× más rápido y sin pérdida de precisión). En el uso real, con la imagen completa y el dibujo de la interfaz, queda en ~8 FPS. E3 no alcanza el objetivo con ningún formato.

## Decisión: modelo ganador

**E1 (YOLO26n-seg) exportado a OpenVINO.**

1. Su calidad es prácticamente igual a la de E3 en las métricas de imagen: F1 macro 0.911 frente a 0.912 y Dice Kaggle 0.943 en ambos. E3 solo gana algo en mAP y en Dice en positivas (+0.02).
2. Es el único modelo que supera 10 FPS en CPU (12.6 FPS con OpenVINO). E3 es 2.8 veces más lento después de exportar.
3. Es el más liviano (6.5 MB en PyTorch y 11.3 MB en OpenVINO).
4. La U-Net (E2) queda descartada por su colapso en las clases minoritarias y su latencia de 634 ms.

### Evaluación final en test (`final_e1_openvino_test.json`)

El conjunto de test tiene 1,868 imágenes, 973 con defecto. Se usaron los umbrales elegidos en val: defecto_1 0.15, defecto_2 0.15, defecto_3 0.25 y defecto_4 0.20.

| Clase | Dice Kaggle | Dice en positivas | IoU global | Precisión | Recall | F1 | Positivas |
|---|---|---|---|---|---|---|---|
| defecto_1 | 0.957 | 0.535 | 0.429 | 0.915 | 0.792 | 0.849 | 149 |
| defecto_2 | 0.984 | 0.538 | 0.395 | 0.826 | 0.826 | 0.826 | 46 |
| defecto_3 | 0.827 | 0.647 | 0.472 | 0.914 | 0.926 | 0.920 | 731 |
| defecto_4 | 0.979 | 0.711 | 0.579 | 0.936 | 0.920 | 0.928 | 112 |
| **Global** | **0.937** | **0.608** | | 0.898 (macro) | 0.866 (macro) | **0.881 (macro)** | 1038 |

- **Generalización:**
  - De val a test el F1 macro baja de 0.911 a 0.881 y el Dice Kaggle de 0.943 a 0.937. Es una caída moderada que confirma que los umbrales no se sobreajustaron demasiado a val.
  - La mayor pérdida está en el recall de defecto_1 (0.873 → 0.792) y en el Dice en positivas de defecto_2 (0.644 → 0.538), las clases con menos ejemplos.
- **Errores en test (234 en total):** 102 falsos negativos, 90 falsos positivos y 42 de mala localización.
  - En test predominan los falsos negativos, a diferencia de val. Para inspección de calidad esto es lo más costoso (un defecto que pasa sin detectarse).
  - Bajar los umbrales de defecto_1 y defecto_3 cambiaría falsos negativos por falsos positivos.
- **Figuras:** [confusión en test](figuras/final_e1_openvino_test_confusion.png), [errores en test](figuras/final_e1_openvino_test_errores/).

## Trabajo pendiente

- Entrenar E1 más de 40 épocas, ya que la mejor época fue la última.
- Probar la cuantización INT8 en OpenVINO (`python src/export_benchmark.py --int8`) y medir su impacto en latencia y Dice.
- Reentrenar la U-Net con muestreo balanceado y un criterio de early stopping más estable, para una comparación justa.
