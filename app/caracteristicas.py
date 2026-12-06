"""
caracteristicas.py
==================
Preprocesamiento y descriptores visuales COMPARTIDOS entre:
  * el notebook de entrenamiento (Fases I-V), y
  * la aplicación Streamlit (inferencia).

Tener una sola fuente de verdad garantiza que la app procese las imágenes
exactamente igual que durante el entrenamiento (requisito de la Fase VI:
"cargar el modelo y el preprocesamiento guardados sin reentrenar").

Representaciones disponibles (Fase II):
  rgb        Histograma de color por canal R, G, B (16 bins c/u)            ->   48 dims
  hog        Histogram of Oriented Gradients (9 orient., celdas 16x16)      -> 1764 dims
  lbp        Local Binary Patterns uniformes multiescala (P,R)=(8,1),(16,2),(24,3) -> 54 dims
  glcm       Matriz de co-ocurrencia de grises: 6 propiedades x 3 dist. x 4 ángulos -> 72 dims
  sift_bovw  SIFT denso + Bolsa de Palabras Visuales (vocabulario K-means)  ->    K dims
  combinada  rgb + hog + lbp + glcm + sift_bovw                             -> 1938 + K dims
  pixeles    Píxeles RGB directos reducidos a 32x32 (experimento adicional) -> 3072 dims

IMPORTANTE (fuga de datos): el vocabulario SIFT-BoVW se aprende en `fit`, por
lo que dentro de un Pipeline de scikit-learn se recalcula automáticamente en
cada fold de la validación cruzada usando solo los datos de entrenamiento de
ese fold. El resto de descriptores no aprende nada de los datos (son
transformaciones fijas imagen a imagen), por lo que pueden precalcularse.
"""
from __future__ import annotations

import hashlib

import cv2
import numpy as np
from PIL import Image, ImageOps
from skimage.feature import graycomatrix, graycoprops, hog, local_binary_pattern
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.cluster import MiniBatchKMeans

# --------------------------------------------------------------------------
# Parámetros globales del preprocesamiento
# --------------------------------------------------------------------------
IMG_SIZE = 128                      # lado (px) al que se redimensiona toda imagen
EXTENSIONES = {".jpg", ".jpeg", ".jfif", ".png", ".webp", ".bmp"}   # .jfif = JPEG guardado desde el navegador

RGB_BINS = 16
HOG_ORIENTACIONES = 9
HOG_PIXELES_CELDA = (16, 16)
HOG_CELDAS_BLOQUE = (2, 2)
LBP_CONFIG = [(8, 1), (16, 2), (24, 3)]          # (P vecinos, R radio)
GLCM_NIVELES = 32
GLCM_DISTANCIAS = [1, 2, 4]
GLCM_ANGULOS = [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4]
GLCM_PROPIEDADES = ["contrast", "dissimilarity", "homogeneity", "energy", "correlation", "ASM"]
SIFT_PASO = 8                        # separación (px) de la malla de SIFT denso
SIFT_TAMANO = 16                     # diámetro (px) de cada región SIFT
PIXELES_LADO = 32


# --------------------------------------------------------------------------
# Carga y preprocesamiento
# --------------------------------------------------------------------------
def cargar_imagen(fuente, size: int = IMG_SIZE) -> np.ndarray:
    """Abre una imagen (ruta o archivo subido) y devuelve un arreglo uint8
    de forma (size, size, 3) en RGB.

    - Corrige la orientación EXIF (fotos de celular giradas).
    - Las transparencias se rellenan con blanco.
    - Redimensiona directamente a size x size (misma operación en
      entrenamiento, prueba y en la app).
    """
    img = Image.open(fuente)
    img.draft("RGB", (size * 4, size * 4))   # acelera la lectura de JPEG grandes
    img = ImageOps.exif_transpose(img)
    if img.mode in ("RGBA", "LA", "P"):
        img = img.convert("RGBA")
        fondo = Image.new("RGBA", img.size, (255, 255, 255, 255))
        img = Image.alpha_composite(fondo, img)
    img = img.convert("RGB").resize((size, size), Image.Resampling.BILINEAR)
    return np.asarray(img, dtype=np.uint8)


def a_gris(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)


# --------------------------------------------------------------------------
# Descriptores individuales (sin estado: no aprenden de los datos)
# --------------------------------------------------------------------------
def desc_rgb(img: np.ndarray) -> np.ndarray:
    """Histograma normalizado de cada canal R, G y B."""
    n = img.shape[0] * img.shape[1]
    h = [np.histogram(img[..., c], bins=RGB_BINS, range=(0, 256))[0] / n for c in range(3)]
    return np.concatenate(h).astype(np.float32)


def desc_hog(img: np.ndarray) -> np.ndarray:
    """HOG sobre la imagen en escala de grises: captura forma y contornos."""
    return hog(
        a_gris(img),
        orientations=HOG_ORIENTACIONES,
        pixels_per_cell=HOG_PIXELES_CELDA,
        cells_per_block=HOG_CELDAS_BLOQUE,
        block_norm="L2-Hys",
        feature_vector=True,
    ).astype(np.float32)


def desc_lbp(img: np.ndarray) -> np.ndarray:
    """Histogramas LBP uniformes a 3 escalas: microtextura de la cáscara."""
    gris = a_gris(img)
    hs = []
    for p, r in LBP_CONFIG:
        lbp = local_binary_pattern(gris, p, r, method="uniform")
        h, _ = np.histogram(lbp, bins=p + 2, range=(0, p + 2))
        hs.append(h / max(h.sum(), 1))
    return np.concatenate(hs).astype(np.float32)


def desc_glcm(img: np.ndarray) -> np.ndarray:
    """Propiedades de Haralick de la GLCM: textura (contraste, homogeneidad...)."""
    q = (a_gris(img) // (256 // GLCM_NIVELES)).astype(np.uint8)
    m = graycomatrix(q, distances=GLCM_DISTANCIAS, angles=GLCM_ANGULOS,
                     levels=GLCM_NIVELES, symmetric=True, normed=True)
    v = np.concatenate([graycoprops(m, p).ravel() for p in GLCM_PROPIEDADES])
    return np.nan_to_num(v).astype(np.float32)


_SIFT = None
_KEYPOINTS = None


def descriptores_sift(img: np.ndarray) -> np.ndarray:
    """SIFT denso: descriptores de 128 dims sobre una malla regular.
    Se usa malla densa (y no detector de puntos) porque frutas de cáscara
    lisa producen muy pocos puntos clave con el detector estándar."""
    global _SIFT, _KEYPOINTS
    if _SIFT is None:
        _SIFT = cv2.SIFT_create()
    gris = a_gris(img)
    if _KEYPOINTS is None or _KEYPOINTS[0] != gris.shape:
        h, w = gris.shape
        kps = [cv2.KeyPoint(float(x), float(y), SIFT_TAMANO)
               for y in range(SIFT_PASO, h - SIFT_PASO + 1, SIFT_PASO)
               for x in range(SIFT_PASO, w - SIFT_PASO + 1, SIFT_PASO)]
        _KEYPOINTS = (gris.shape, kps)
    _, d = _SIFT.compute(gris, _KEYPOINTS[1])
    if d is None:
        return np.zeros((0, 128), np.float32)
    return d.astype(np.float32)


def desc_pixeles(img: np.ndarray) -> np.ndarray:
    peq = cv2.resize(img, (PIXELES_LADO, PIXELES_LADO), interpolation=cv2.INTER_AREA)
    return (peq.astype(np.float32) / 255.0).ravel()


FUNCIONES = {
    "rgb": desc_rgb,
    "hog": desc_hog,
    "lbp": desc_lbp,
    "glcm": desc_glcm,
    "sift": descriptores_sift,
    "pixeles": desc_pixeles,
}

REPRESENTACIONES = {
    "rgb": ["rgb"],
    "hog": ["hog"],
    "lbp": ["lbp"],
    "glcm": ["glcm"],
    "sift_bovw": ["sift"],
    "combinada": ["rgb", "hog", "lbp", "glcm", "sift"],
    "pixeles": ["pixeles"],
}

# --------------------------------------------------------------------------
# Caché en memoria de descriptores sin estado (acelera CV y GridSearch).
# Clave = hash del contenido de la imagen -> no depende del orden ni del fold.
# No se guarda al serializar el modelo.
# --------------------------------------------------------------------------
_CACHE: dict = {}


def limpiar_cache() -> None:
    _CACHE.clear()


def _calcular(nombre: str, img: np.ndarray, usar_cache: bool) -> np.ndarray:
    if not usar_cache:
        return FUNCIONES[nombre](img)
    clave = (nombre, img.shape, hashlib.md5(np.ascontiguousarray(img).tobytes()).hexdigest())
    if clave not in _CACHE:
        _CACHE[clave] = FUNCIONES[nombre](img)
    return _CACHE[clave]


# --------------------------------------------------------------------------
# Transformador compatible con scikit-learn
# --------------------------------------------------------------------------
class DescriptorVisual(BaseEstimator, TransformerMixin):
    """Convierte un arreglo de imágenes (n, H, W, 3) uint8 en una matriz de
    características (n, d) según la `representacion` elegida.

    Si la representación incluye SIFT-BoVW, `fit` aprende el vocabulario
    visual (K-means con `k_bovw` palabras) SOLO con las imágenes recibidas,
    es decir, con el conjunto de entrenamiento del fold correspondiente.
    """

    def __init__(self, representacion: str = "combinada", k_bovw: int = 100,
                 max_desc_kmeans: int = 60000, random_state: int = 42,
                 usar_cache: bool = True):
        self.representacion = representacion
        self.k_bovw = k_bovw
        self.max_desc_kmeans = max_desc_kmeans
        self.random_state = random_state
        self.usar_cache = usar_cache

    def _partes(self):
        if self.representacion not in REPRESENTACIONES:
            raise ValueError(f"Representación desconocida: {self.representacion}")
        return REPRESENTACIONES[self.representacion]

    def fit(self, X, y=None):
        self.kmeans_ = None
        if "sift" in self._partes():
            todos = np.vstack([_calcular("sift", img, self.usar_cache) for img in X])
            rng = np.random.default_rng(self.random_state)
            if len(todos) > self.max_desc_kmeans:
                todos = todos[rng.choice(len(todos), self.max_desc_kmeans, replace=False)]
            self.kmeans_ = MiniBatchKMeans(n_clusters=self.k_bovw, random_state=self.random_state,
                                           batch_size=4096, n_init=3).fit(todos)
        self.n_features_out_ = self.transform(X[:1]).shape[1]
        return self

    def _bovw(self, img):
        d = _calcular("sift", img, self.usar_cache)
        if len(d) == 0:
            return np.zeros(self.k_bovw, np.float32)
        h = np.bincount(self.kmeans_.predict(d), minlength=self.k_bovw).astype(np.float32)
        return h / h.sum()

    def transform(self, X):
        partes = self._partes()
        filas = []
        for img in X:
            v = [self._bovw(img) if p == "sift" else _calcular(p, img, self.usar_cache) for p in partes]
            filas.append(np.concatenate(v))
        return np.nan_to_num(np.vstack(filas)).astype(np.float32)


def dimensiones(k_bovw: int = 100) -> dict:
    """Número de dimensiones de cada representación (con una imagen de prueba)."""
    img = np.random.default_rng(0).integers(0, 256, (IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8)
    dims = {}
    for nombre, partes in REPRESENTACIONES.items():
        dims[nombre] = sum(k_bovw if p == "sift" else len(FUNCIONES[p](img)) for p in partes)
    return dims
