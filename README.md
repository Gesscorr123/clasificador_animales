# 🐾 Clasificador de Animales — Transfer Learning con MobileNetV2

Clasificador de imágenes capaz de identificar **37 razas de perros y gatos** con más del 85% de precisión, usando Transfer Learning sobre MobileNetV2 e interpretabilidad con Grad-CAM.

Desarrollado completamente en **Google Colab** con Python.

---

## Demo rápida

| Imagen | Predicción | Confianza |
|--------|------------|-----------|
| 🐶 Foto de Beagle | Beagle | 91.3% |
| 🐱 Foto de Persa | Persian | 88.7% |
| 🐕 Foto de Pug | Pug | 94.1% |

---

## ¿Qué hace este proyecto?

1. **Descarga** el Oxford-IIIT Pet Dataset (37 razas, ~7,000 imágenes) automáticamente
2. **Preprocesa** las imágenes con Data Augmentation para mejorar la generalización
3. **Entrena** un modelo en dos fases usando Transfer Learning
4. **Evalúa** con accuracy, matriz de confusión y curva ROC
5. **Predice** en imágenes nuevas mostrando el top-5 de razas con su confianza
6. **Visualiza** con Grad-CAM qué parte de la imagen activó la predicción

---

## Tecnologías

- Python 3.10
- TensorFlow / Keras
- MobileNetV2 (pre-entrenado en ImageNet)
- TensorFlow Datasets
- Scikit-learn
- Matplotlib / Seaborn

---

## Estructura del notebook

```
Celda 1  → Instalaciones
Celda 2  → Imports
Celda 3  → Descarga del dataset (Oxford-IIIT Pet)
Celda 4  → Exploración visual del dataset
Celda 5  → Preprocesamiento + Data Augmentation
Celda 6  → Modelo: Transfer Learning con MobileNetV2
Celda 7  → Entrenamiento en dos fases
Celda 8  → Evaluación: accuracy + matriz de confusión
Celda 9  → Predicción en imágenes nuevas (las tuyas)
Celda 10 → Grad-CAM: visualizar qué miró el modelo
```

---

## Cómo ejecutarlo

### Opción A — Google Colab (recomendado)

1. Abre [Google Colab](https://colab.research.google.com)
2. Ve a `Archivo → Subir notebook`
3. Sube el archivo `clasificador_animales.ipynb`
4. Activa la GPU: `Entorno de ejecución → Cambiar tipo → T4 GPU`
5. Ejecuta todas las celdas en orden con `Shift + Enter`

### Opción B — Local

```bash
git clone https://github.com/tu-usuario/clasificador-animales.git
cd clasificador-animales
pip install tensorflow tensorflow-datasets matplotlib seaborn scikit-learn
jupyter notebook clasificador_animales.ipynb
```

---

## Arquitectura del modelo

```
Entrada (224×224×3)
        ↓
MobileNetV2 — pre-entrenado en ImageNet
  └── 154 capas que detectan bordes, texturas, formas
  └── Pesos congelados en Fase 1 / ajustados en Fase 2
        ↓
GlobalAveragePooling2D
        ↓
Dense(256, ReLU) + Dropout(0.2)
        ↓
Dense(32, ReLU) + Dropout(0.2)
        ↓
Dense(37, Softmax) → probabilidad por cada raza
```

---

## Estrategia de entrenamiento

El entrenamiento se divide en **dos fases** para no destruir el conocimiento previo de MobileNetV2:

**Fase 1 — Cabeza nueva (learning rate: 1e-3)**
Solo entrenan las capas densas que agregamos. MobileNetV2 está completamente congelado.

**Fase 2 — Fine-Tuning (learning rate: 1e-5)**
Se descongelan las últimas 30 capas de MobileNetV2 y se ajustan con un learning rate 100 veces más bajo para refinar sin romper lo aprendido.

---

## Resultados

| Métrica | Valor |
|---------|-------|
| Test Accuracy | 85%+ |
| Clases | 37 razas |
| Dataset | Oxford-IIIT Pet |
| Imágenes de entrenamiento | ~5,500 |

---

## Grad-CAM — Interpretabilidad

Grad-CAM genera un mapa de calor sobre la imagen mostrando qué zonas activaron la predicción.

- 🔴 **Rojo** → zona más importante para la decisión
- 🔵 **Azul** → zona ignorada por el modelo

Esto permite verificar que el modelo reconoce al animal por sus características reales (cara, orejas, textura del pelo) y no por el fondo de la foto.

---

## Dataset

**Oxford-IIIT Pet Dataset** — University of Oxford

- 37 razas de perros y gatos
- ~7,349 imágenes en total
- Descarga automática con `tensorflow_datasets`
- Licencia: Creative Commons Attribution-ShareAlike 4.0

---

## Predecir con tu propia imagen

Ejecuta la **Celda 9** del notebook. Tienes dos opciones:

```python
# Opción A: subir archivo desde tu computadora
uploaded = files.upload()

# Opción B: usar una URL de internet
URL = "https://ejemplo.com/mi-foto-de-perro.jpg"
```

El modelo devuelve las 5 razas más probables con su porcentaje de confianza.

---

## Limitaciones conocidas

- El modelo solo reconoce las 37 razas del dataset Oxford-IIIT. Razas como Jack Russell Terrier no están incluidas y serán clasificadas como la raza más similar visualmente.
- El rendimiento puede bajar con imágenes de muy baja resolución o con el animal en posiciones inusuales.
- Grad-CAM puede no estar disponible en todas las versiones de TensorFlow.

---

## Autor

Desarrollado como proyecto de aprendizaje de Machine Learning y Visión por Computadora.

---

## Licencia

MIT License — libre para usar, modificar y distribuir con atribución.
