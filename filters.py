"""
filters.py
----------
Filtros de imagen implementados con enfoque orientado a objetos.
Basado en el Capítulo 3 de "OpenCV Computer Vision with Python" de Howse et al.
Adaptado para Python 3 y OpenCV 4.x.

Contenido
---------
Mezcla de canales (channel mixing):
  recolorRC, recolorRGV, recolorCMV

Filtros de curva (curve filters):
  VFuncFilter, VCurveFilter
  BGRFuncFilter, BGRCurveFilter
  BGRPortraCurveFilter  – emula película Kodak Portra
  BGRProviaCurveFilter  – emula película Fuji Provia
  BGRVelviaCurveFilter  – emula película Fuji Velvia
  BGRCrossProcessCurveFilter – efecto cross-processing

Realce de bordes:
  strokeEdges

Filtros de convolución (custom kernels):
  VConvolutionFilter
  SharpenFilter       – enfoque / sharpening
  FindEdgesFilter     – detección de bordes
  BlurFilter          – desenfoque
  EmbossFilter        – relieve / emboss
"""

import cv2
import numpy
import utils


# ============================================================================
# MEZCLA DE CANALES (Channel Mixing)
# ============================================================================

def recolorRC(src, dst):
    """
    Simula la conversión de BGR a espacio de color RC (Rojo, Cian).

    Azules y verdes se fusionan en cian; el rojo se conserva.
    Recuerda al Technicolor Process 2 (décadas de 1920–30).

    Pseudocódigo:
        dst.b = dst.g = 0.5 * (src.b + src.g)
        dst.r = src.r

    Parámetros
    ----------
    src, dst : numpy.ndarray  imagen BGR
    """
    b, g, r = cv2.split(src)
    # Promediar B y G para obtener Cian
    cv2.addWeighted(b, 0.5, g, 0.5, 0, b)
    cv2.merge((b, b, r), dst)


def recolorRGV(src, dst):
    """
    Simula la conversión de BGR a espacio de color RGV (Rojo, Verde, Valor).

    Los azules se desaturan: B se reduce al mínimo entre B, G y R.
    Recuerda al Technicolor Process 1.

    Pseudocódigo:
        dst.b = min(src.b, src.g, src.r)
        dst.g = src.g
        dst.r = src.r

    Parámetros
    ----------
    src, dst : numpy.ndarray  imagen BGR
    """
    b, g, r = cv2.split(src)
    cv2.min(b, g, b)
    cv2.min(b, r, b)
    cv2.merge((b, g, r), dst)


def recolorCMV(src, dst):
    """
    Simula la conversión de BGR a espacio de color CMV (Cian, Magenta, Valor).

    Los amarillos se desaturan: B se aumenta al máximo entre B, G y R.
    Recuerda a la paleta CGA 1.

    Pseudocódigo:
        dst.b = max(src.b, src.g, src.r)
        dst.g = src.g
        dst.r = src.r

    Parámetros
    ----------
    src, dst : numpy.ndarray  imagen BGR
    """
    b, g, r = cv2.split(src)
    cv2.max(b, g, b)
    cv2.max(b, r, b)
    cv2.merge((b, g, r), dst)


# ============================================================================
# FILTROS BASADOS EN FUNCIONES / CURVAS
# ============================================================================

class VFuncFilter:
    """
    Filtro que aplica una función a todos los canales (o al canal V en grises).

    La función se pre-calcula como lookup table (LUT) de 256 entradas para
    máximo rendimiento en tiempo real.

    Parámetros
    ----------
    v_func : callable o None
        Función de mapeo de intensidad.
    dtype : numpy dtype
        Tipo numérico del canal (numpy.uint8 para 8 bpp).
    """

    def __init__(self, v_func=None, dtype=numpy.uint8):
        length = numpy.iinfo(dtype).max + 1
        self._v_lookup = utils.createLookupArray(v_func, length)

    def apply(self, src, dst):
        """
        Aplica el filtro a src y almacena el resultado en dst.

        Funciona con imágenes BGR o en escala de grises.

        Parámetros
        ----------
        src, dst : numpy.ndarray
        """
        src_flat = utils.createFlatView(src)
        dst_flat = utils.createFlatView(dst)
        utils.applyLookupArray(self._v_lookup, src_flat, dst_flat)


class VCurveFilter(VFuncFilter):
    """
    Filtro que aplica una curva interpolada a todos los canales.

    Subclase de VFuncFilter que acepta puntos de control en lugar de
    una función directa.

    Parámetros
    ----------
    v_points : list of (x, y)
        Puntos de control de la curva.
    dtype : numpy dtype
    """

    def __init__(self, v_points, dtype=numpy.uint8):
        super().__init__(
            utils.createCurveFunc(v_points), dtype
        )


class BGRFuncFilter:
    """
    Filtro que aplica funciones independientes a cada canal BGR.

    v_func se aplica a todos los canales; b_func, g_func, r_func se aplican
    al canal correspondiente.  Si se especifica v_func junto con funciones de
    canal, ambas se componen en una sola LUT (más eficiente).

    Parámetros
    ----------
    v_func  : callable o None  función global (todos los canales)
    b_func  : callable o None  función para canal B
    g_func  : callable o None  función para canal G
    r_func  : callable o None  función para canal R
    dtype   : numpy dtype
    """

    def __init__(self, v_func=None, b_func=None,
                 g_func=None, r_func=None, dtype=numpy.uint8):
        length = numpy.iinfo(dtype).max + 1
        self._b_lookup = utils.createLookupArray(
            utils.createCompositeFunc(b_func, v_func), length)
        self._g_lookup = utils.createLookupArray(
            utils.createCompositeFunc(g_func, v_func), length)
        self._r_lookup = utils.createLookupArray(
            utils.createCompositeFunc(r_func, v_func), length)

    def apply(self, src, dst):
        """
        Aplica las LUT independientes a cada canal de src → dst.

        Parámetros
        ----------
        src, dst : numpy.ndarray  imagen BGR
        """
        b, g, r = cv2.split(src)
        utils.applyLookupArray(self._b_lookup, b, b)
        utils.applyLookupArray(self._g_lookup, g, g)
        utils.applyLookupArray(self._r_lookup, r, r)
        cv2.merge([b, g, r], dst)


class BGRCurveFilter(BGRFuncFilter):
    """
    Filtro de curva con puntos de control independientes por canal BGR.

    Subclase de BGRFuncFilter que acepta puntos de control en lugar de
    funciones directas.

    Parámetros
    ----------
    v_points, b_points, g_points, r_points : list of (x, y) o None
    dtype : numpy dtype
    """

    def __init__(self, v_points=None, b_points=None,
                 g_points=None, r_points=None, dtype=numpy.uint8):
        super().__init__(
            utils.createCurveFunc(v_points),
            utils.createCurveFunc(b_points),
            utils.createCurveFunc(g_points),
            utils.createCurveFunc(r_points),
            dtype
        )


# ============================================================================
# EMULACIÓN DE PELÍCULAS FOTOGRÁFICAS
# ============================================================================

class BGRPortraCurveFilter(BGRCurveFilter):
    """
    Emula la película Kodak Portra.

    Portra tiene un amplio rango en altas luces con tendencia cálida (ámbar)
    y sombras más frías (azuladas).  Ideal para retratos, suaviza los tonos
    de piel y realza blancos y azules oscuros.
    """

    def __init__(self, dtype=numpy.uint8):
        super().__init__(
            v_points=[(0, 0), (23, 20), (157, 173), (255, 255)],
            b_points=[(0, 0), (41, 46), (231, 228), (255, 255)],
            g_points=[(0, 0), (52, 47), (189, 196), (255, 255)],
            r_points=[(0, 0), (69, 69), (213, 218), (255, 255)],
            dtype=dtype
        )


class BGRProviaCurveFilter(BGRCurveFilter):
    """
    Emula la película Fuji Provia.

    Provia tiene un contraste elevado y un leve tono frío (azulado) en la
    mayoría de los tonos.  El cielo, el agua y las sombras se realzan más
    que las zonas iluminadas.
    """

    def __init__(self, dtype=numpy.uint8):
        super().__init__(
            b_points=[(0, 0), (35, 25), (205, 227), (255, 255)],
            g_points=[(0, 0), (27, 21), (196, 207), (255, 255)],
            r_points=[(0, 0), (59, 54), (202, 210), (255, 255)],
            dtype=dtype
        )


class BGRVelviaCurveFilter(BGRCurveFilter):
    """
    Emula la película Fuji Velvia.

    Velvia tiene sombras muy profundas y colores muy saturados.  Produce
    cielos de un azul intenso y nubes rojizas al atardecer.  Ideal para
    paisajes.
    """

    def __init__(self, dtype=numpy.uint8):
        super().__init__(
            v_points=[(0, 0), (128, 118), (221, 215), (255, 255)],
            b_points=[(0, 0), (25, 21), (122, 153), (165, 206), (255, 255)],
            g_points=[(0, 0), (25, 21), (95, 102), (181, 208), (255, 255)],
            r_points=[(0, 0), (41, 28), (183, 209), (255, 255)],
            dtype=dtype
        )


class BGRCrossProcessCurveFilter(BGRCurveFilter):
    """
    Efecto de cross-processing (revelado cruzado).

    Produce un fuerte tono azul/verdoso en las sombras y un tono
    amarillo/verdoso en las altas luces.  El contraste es muy elevado y
    la imagen adquiere un aspecto sucio o enfermizo, muy usado en
    fotografía de moda alternativa y bandas de rock.
    """

    def __init__(self, dtype=numpy.uint8):
        super().__init__(
            b_points=[(0, 20), (255, 235)],
            g_points=[(0, 0), (56, 39), (208, 226), (255, 255)],
            r_points=[(0, 0), (56, 22), (211, 255), (255, 255)],
            dtype=dtype
        )


# ============================================================================
# REALCE DE BORDES (Edge Highlighting)
# ============================================================================

def strokeEdges(src, dst, blur_ksize=7, edge_ksize=5):
    """
    Resalta los bordes de la imagen con líneas negras sobre el color original.

    Pasos:
    1. Aplica medianBlur para reducir el ruido de la cámara.
    2. Convierte a escala de grises.
    3. Aplica el filtro Laplaciano para detectar bordes.
    4. Invierte el resultado (bordes = negro, fondo = blanco).
    5. Normaliza y multiplica por la imagen original para oscurecer bordes.

    El resultado tiene un aspecto de cómic o ilustración con rotulador.

    Parámetros
    ----------
    src : numpy.ndarray  imagen BGR de entrada
    dst : numpy.ndarray  imagen BGR de salida
    blur_ksize : int     tamaño del kernel de desenfoque (debe ser impar ≥ 3)
    edge_ksize : int     tamaño del kernel Laplaciano (debe ser impar ≥ 1)
    """
    if blur_ksize >= 3:
        blurred = cv2.medianBlur(src, blur_ksize)
        gray = cv2.cvtColor(blurred, cv2.COLOR_BGR2GRAY)
    else:
        gray = cv2.cvtColor(src, cv2.COLOR_BGR2GRAY)

    # Detectar bordes con Laplaciano
    cv2.Laplacian(gray, cv2.CV_8U, gray, ksize=edge_ksize)

    # Crear máscara de opacidad: bordes → oscuros, fondo → claro
    normalized_inverse_alpha = (1.0 / 255) * (255 - gray)

    # Aplicar la máscara a cada canal de la imagen original
    channels = cv2.split(src)
    for channel in channels:
        channel[:] = channel * normalized_inverse_alpha
    cv2.merge(channels, dst)


# ============================================================================
# FILTROS DE CONVOLUCIÓN (Custom Kernels)
# ============================================================================

class VConvolutionFilter:
    """
    Filtro de convolución genérico que aplica un kernel personalizado.

    Usa cv2.filter2D() para aplicar el kernel de forma eficiente a todos
    los canales de la imagen (BGR o escala de grises).

    Parámetros
    ----------
    kernel : numpy.ndarray
        Matriz de pesos de dimensiones impar×impar.
    """

    def __init__(self, kernel):
        self._kernel = kernel

    def apply(self, src, dst):
        """
        Aplica la convolución a src y almacena el resultado en dst.

        Parámetros
        ----------
        src, dst : numpy.ndarray  imagen BGR o escala de grises
        """
        cv2.filter2D(src, -1, self._kernel, dst)


class SharpenFilter(VConvolutionFilter):
    """
    Filtro de enfoque (sharpening) con radio de 1 píxel.

    El kernel intensifica la diferencia entre cada píxel y sus vecinos,
    resultando en una imagen con bordes más nítidos.

    Kernel:
        [[-1, -1, -1],
         [-1,  9, -1],
         [-1, -1, -1]]
    Los pesos suman 1, por lo que el brillo global no varía.
    """

    def __init__(self):
        kernel = numpy.array([[-1, -1, -1],
                               [-1,  9, -1],
                               [-1, -1, -1]])
        super().__init__(kernel)


class FindEdgesFilter(VConvolutionFilter):
    """
    Filtro de detección de bordes con radio de 1 píxel.

    Similar a SharpenFilter pero los pesos suman 0, de modo que las zonas
    uniformes quedan negras y solo los bordes aparecen blancos.

    Kernel:
        [[-1, -1, -1],
         [-1,  8, -1],
         [-1, -1, -1]]
    """

    def __init__(self):
        kernel = numpy.array([[-1, -1, -1],
                               [-1,  8, -1],
                               [-1, -1, -1]])
        super().__init__(kernel)


class BlurFilter(VConvolutionFilter):
    """
    Filtro de desenfoque por promedio con radio de 2 píxeles.

    Cada píxel de destino es el promedio de un vecindario de 5×5.
    Los 25 pesos de 0.04 suman exactamente 1 (brillo conservado).
    """

    def __init__(self):
        kernel = numpy.array([[0.04, 0.04, 0.04, 0.04, 0.04],
                               [0.04, 0.04, 0.04, 0.04, 0.04],
                               [0.04, 0.04, 0.04, 0.04, 0.04],
                               [0.04, 0.04, 0.04, 0.04, 0.04],
                               [0.04, 0.04, 0.04, 0.04, 0.04]])
        super().__init__(kernel)


class EmbossFilter(VConvolutionFilter):
    """
    Filtro de relieve (emboss) con radio de 1 píxel.

    El kernel asimétrico desenfoca en un lado y enfoca en el otro,
    creando la ilusión de una superficie en relieve iluminada desde
    la esquina superior-izquierda.

    Kernel:
        [[-2, -1,  0],
         [-1,  1,  1],
         [ 0,  1,  2]]
    """

    def __init__(self):
        kernel = numpy.array([[-2, -1, 0],
                               [-1,  1, 1],
                               [ 0,  1, 2]])
        super().__init__(kernel)
