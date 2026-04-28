# Cameo – Captura de Video con Filtros en Tiempo Real

Proyecto para la asignatura de Visión Computacional.  
Implementa la interfaz gráfica de captura de video del **Capítulo 2** y los filtros del **Capítulo 3** del libro *OpenCV Computer Vision with Python* (Howse, Joshi, Beyeler), con un enfoque de programación **orientado a objetos**.

---

## Estructura del proyecto

```
cameo/
├── cameo.py      # Aplicación principal (clase Cameo)
├── managers.py   # CaptureManager + WindowManager (Cap. 2)
├── filters.py    # Todos los filtros de imagen (Cap. 3)
├── utils.py      # Funciones matemáticas auxiliares (curvas, LUT)
└── README.md     # Este archivo
```

---

## Requisitos

- Python 3.8+
- OpenCV (`opencv-python`) con soporte GUI
- NumPy
- SciPy

Si OpenCV da error en `cv2.namedWindow`, reinstala con:

```bash
pip uninstall opencv-python opencv-python-headless opencv-contrib-python opencv-contrib-python-headless
pip install opencv-python
```

Instala las dependencias con:

```bash
pip install opencv-python numpy scipy
```

---

## Ejecución

```bash
python cameo.py
```

Se abrirá una ventana con la imagen de la cámara en tiempo real (espejada).  
En la esquina superior izquierda se muestra el nombre del filtro activo.

---

## Controles de teclado

| Tecla     | Acción |
|-----------|--------|
| `0`       | Sin filtro (imagen original) |
| `1`       | Mezcla de canales **RC** (Rojo-Cian, estilo Technicolor) |
| `2`       | Mezcla de canales **RGV** (Rojo-Verde-Valor) |
| `3`       | Mezcla de canales **CMV** (Cian-Magenta-Valor) |
| `4`       | Curva **Portra** (emula película Kodak Portra) |
| `5`       | Curva **Provia** (emula película Fuji Provia) |
| `6`       | Curva **Velvia** (emula película Fuji Velvia) |
| `7`       | **Cross-Processing** (revelado cruzado) |
| `8`       | **Stroke Edges** (bordes estilo cómic) |
| `9`       | **Sharpen** (enfoque por convolución) |
| `e`       | **Find Edges** (detección de bordes por convolución) |
| `b`       | **Blur** (desenfoque por promedio 5×5) |
| `m`       | **Emboss** (relieve) |
| `ESPACIO` | Captura imagen → `screenshot.png` |
| `TAB`     | Inicia / detiene grabación → `screencast.avi` |
| `ESC`     | Cierra la aplicación |

---

## Descripción de filtros

### Mezcla de canales (Channel Mixing)
Remapea los colores mezclando los canales B, G y R sin procesamiento por píxel explícito, usando operaciones vectoriales de NumPy/OpenCV.

- **RC**: promedia B y G para obtener cian; conserva R. Inspira en Technicolor Process 2.
- **RGV**: reduce B al mínimo de {B, G, R}; desatura los azules.
- **CMV**: eleva B al máximo de {B, G, R}; desatura los amarillos.

### Filtros de curva (Curve Filters)
Cada filtro pre-calcula una **lookup table** de 256 entradas mediante interpolación cúbica (SciPy), lo que permite aplicar curvas de color con coste O(1) por píxel.

- **Portra**: altas luces cálidas (ámbar), sombras frías; ideal para retratos.
- **Provia**: alto contraste con leve tono frío; realza cielo y agua.
- **Velvia**: sombras muy oscuras, colores muy saturados; ideal para paisajes.
- **Cross-Process**: sombras azul-verdosas, luces amarillo-verdosas; look alternativo.

### Realce de bordes (`strokeEdges`)
Combina `medianBlur` + `Laplacian` + inversión para obtener líneas negras sobre la imagen en color, con apariencia de cómic o ilustración.

### Filtros de convolución (Custom Kernels)
Aplican kernels personalizados con `cv2.filter2D()`:

- **Sharpen**: kernel 3×3 con peso central 9 y vecinos −1 (suma = 1).
- **FindEdges**: kernel 3×3 con peso central 8 y vecinos −1 (suma = 0).
- **Blur**: promedio uniforme 5×5 (todos los pesos = 0.04).
- **Emboss**: kernel asimétrico que simula iluminación lateral para dar relieve.

---

## Diseño orientado a objetos

```
Cameo
 ├── WindowManager      – ventana OpenCV + callback de teclado
 └── CaptureManager     – flujo de frames, estimación de FPS, escritura de archivos
      └── cv2.VideoCapture

Jerarquía de filtros:
 VFuncFilter ──► VCurveFilter
 BGRFuncFilter ──► BGRCurveFilter ──► BGRPortraCurveFilter
                                  ──► BGRProviaCurveFilter
                                  ──► BGRVelviaCurveFilter
                                  ──► BGRCrossProcessCurveFilter
 VConvolutionFilter ──► SharpenFilter
                    ──► FindEdgesFilter
                    ──► BlurFilter
                    ──► EmbossFilter
```

---

## Referencias

- Howse, J., Joshi, P., Beyeler, M. (2016). *OpenCV: Computer Vision Projects with Python*. Packt Publishing.
  - Capítulo 2: Handling Files, Cameras, and GUIs
  - Capítulo 3: Filtering Images
