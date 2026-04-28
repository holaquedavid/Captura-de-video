"""
utils.py
--------
Funciones matemáticas auxiliares para el proyecto Cameo.
Basado en el Capítulo 3 de "OpenCV Computer Vision with Python" de Howse et al.
Adaptado para Python 3 y OpenCV 4.x.
"""

import cv2
import numpy
import scipy.interpolate


def createCurveFunc(points):
    """
    Devuelve una función de curva interpolada a partir de puntos de control.

    Parámetros
    ----------
    points : list of (x, y) tuples
        Lista de pares (entrada, salida) ordenados de menor a mayor x.
        Para efectos naturales, el rango típico es de (0,0) a (255,255).

    Retorna
    -------
    callable o None
        Función interpolada lista para usarse en createLookupArray(),
        o None si los puntos son insuficientes.
    """
    if points is None:
        return None
    num_points = len(points)
    if num_points < 2:
        return None

    xs, ys = zip(*points)

    # Con menos de 4 puntos, la interpolación cúbica no es estable;
    # usamos interpolación lineal como fallback.
    kind = 'cubic' if num_points >= 4 else 'linear'

    return scipy.interpolate.interp1d(
        xs, ys, kind=kind, bounds_error=False
    )


def createLookupArray(func, length=256):
    """
    Crea un arreglo de búsqueda (lookup table) para una función dada.

    Pre-calcula los 256 (o 'length') valores posibles de entrada para
    evitar llamar a la función una vez por píxel en cada frame.
    Los valores se limitan al rango [0, length-1].

    Parámetros
    ----------
    func : callable o None
        Función que mapea valores de entrada a salida.
    length : int
        Número de entradas posibles (256 para imágenes de 8 bits por canal).

    Retorna
    -------
    numpy.ndarray o None
    """
    if func is None:
        return None

    lookup = numpy.empty(length)
    for i in range(length):
        lookup[i] = min(max(0, func(i)), length - 1)
    return lookup


def applyLookupArray(lookup_array, src, dst):
    """
    Mapea los valores de 'src' a 'dst' usando la lookup table.

    Usa los valores del arreglo fuente como índices dentro de la tabla,
    lo que permite aplicar la curva con mínimo coste computacional.

    Parámetros
    ----------
    lookup_array : numpy.ndarray o None
    src : numpy.ndarray  (fuente)
    dst : numpy.ndarray  (destino, misma forma que src)
    """
    if lookup_array is None:
        return
    dst[:] = lookup_array[src]


def createCompositeFunc(func0, func1):
    """
    Devuelve la composición de dos funciones: f0(f1(x)).

    Útil para combinar una curva global (valor) con una curva por canal
    antes de crear la lookup table, evitando un segundo recorrido.

    Parámetros
    ----------
    func0, func1 : callable o None

    Retorna
    -------
    callable o None
    """
    if func0 is None:
        return func1
    if func1 is None:
        return func0
    return lambda x: func0(func1(x))


def createFlatView(array):
    """
    Devuelve una vista 1-D del arreglo sin copiar datos.

    Permite aplicar una lookup table de forma uniforme a imágenes
    en escala de grises o color (tratando todos los canales igual).

    Parámetros
    ----------
    array : numpy.ndarray (cualquier dimensionalidad)

    Retorna
    -------
    numpy.ndarray  vista 1-D
    """
    flat = array.view()
    flat.shape = array.size
    return flat
