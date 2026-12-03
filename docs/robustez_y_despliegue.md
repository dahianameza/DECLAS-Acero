# Robustez y despliegue

## Latencia: e1_yolo26n_seg

CPU: AMD64 Family 25 Model 80 Stepping 0, AuthenticAMD · Windows-10-10.0.26200-SP0 · 100 imágenes de val de 1600×256, máscaras a resolución completa.

| Formato | Tamaño (MB) | ms/imagen (media) | ms p95 | FPS | Aceleración | ¿≥ 10 FPS? |
|---|---|---|---|---|---|---|
| pytorch | 6.5 | 144.9 | 189.3 | 6.9 | 1.0× | No |
| onnx | 11.1 | 89.0 | 130.1 | 11.2 | 1.63× | Sí |
| openvino | 11.3 | 79.6 | 110.9 | 12.6 | 1.82× | Sí |

## Latencia: e3_yolo26s_seg

CPU: AMD64 Family 25 Model 80 Stepping 0, AuthenticAMD · Windows-10-10.0.26200-SP0 · 100 imágenes de val de 1600×256, máscaras a resolución completa.

| Formato | Tamaño (MB) | ms/imagen (media) | ms p95 | FPS | Aceleración | ¿≥ 10 FPS? |
|---|---|---|---|---|---|---|
| pytorch | 23.3 | 303.5 | 357.1 | 3.3 | 1.0× | No |
| onnx | 41.8 | 217.5 | 280.0 | 4.6 | 1.4× | No |
| openvino | 42.0 | 221.1 | 286.3 | 4.5 | 1.37× | No |
