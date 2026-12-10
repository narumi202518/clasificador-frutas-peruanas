"""
Aplicación Streamlit — Clasificador de frutas peruanas (PC3, Fase VI)

Carga el modelo y el preprocesamiento GUARDADOS por el notebook (carpeta
app/modelo/) sin reentrenar, recibe una fotografía y muestra la categoría
predicha junto con las probabilidades de todas las clases.

Ejecución local:   streamlit run app/streamlit_app.py
"""
import json
import sys
import time
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
import caracteristicas as car  # noqa: E402  (mismo preprocesamiento que en el entrenamiento)

RUTA_MODELO = AQUI / "modelo"
UMBRAL_CONFIANZA = 0.50

DESCRIPCIONES = {
    "pitahaya": "Fruto de cactus (*Selenicereus*), de cáscara rosada o amarilla con escamas y pulpa blanca o roja con semillitas negras. Se cultiva en Amazonas y la selva central.",
    "chirimoya": "Fruto (*Annona cherimola*) de cáscara verde con escamas en forma de U y pulpa blanca, dulce y cremosa.",
    "granadilla": "Fruto (*Passiflora ligularis*) de cáscara dura, lisa y anaranjada con pintas; pulpa gelatinosa con semillas.",
    "aguaymanto": "Baya dorada (*Physalis peruviana*), pequeña y ácida, envuelta en un cáliz seco como de papel.",
    "tuna": "Fruto del cactus (*Opuntia ficus-indica*), ovalado, verde, amarillo o morado, con pequeñas espinas.",
    "maracuya": "Fruto (*Passiflora edulis*) redondo, amarillo o morado, muy aromático y ácido; base de jugos y sours.",
    "palta": "Fruto tipo baya (*Persea americana*) de cáscara verde o casi negra y pulpa verde cremosa con una pepa grande. El Perú es uno de los mayores exportadores de palta del mundo.",
    "cacao": "Mazorca del cacao (*Theobroma cacao*), alargada y con surcos, amarilla, roja o morada; sus semillas, envueltas en pulpa blanca, dan el chocolate. Originario de la Amazonía alta.",
}

st.set_page_config(page_title="Clasificador de frutas cultivadas en el Perú", page_icon="🥭", layout="wide")



# ---------------------------------------------------------------- carga ----
@st.cache_resource
def cargar_config():
    ruta = RUTA_MODELO / "config.json"
    if not ruta.exists():
        return None
    return json.loads(ruta.read_text(encoding="utf-8"))


@st.cache_resource
def cargar_modelo(tipo: str, archivo: str):
    ruta = RUTA_MODELO / archivo
    if tipo == "cnn":
        import keras  # importación diferida: solo si se usa la CNN
        return keras.models.load_model(ruta, compile=False)
    import joblib
    modelo = joblib.load(ruta)
    modelo.set_params(descriptor__usar_cache=False)
    return modelo


def predecir(tipo: str, modelo, img: np.ndarray) -> np.ndarray:
    x = img[None]
    if tipo == "cnn":
        return np.asarray(modelo(x.astype("float32"), training=False))[0]
    return modelo.predict_proba(x)[0]


config = cargar_config()

# ------------------------------------------------------------- barra lateral
with st.sidebar:
    st.header("Acerca del proyecto")
    st.markdown(
        "Clasificador de imágenes de **frutas cultivadas en el Perú** desarrollado para la "
        "Práctica Calificada 3. Se compararon descriptores visuales clásicos "
        "(RGB, HOG, LBP, GLCM, SIFT-BoVW) con Regresión Logística, KNN y Random "
        "Forest frente a una **red neuronal convolucional** entrenada desde cero. "
        "El modelo final se eligió por **F1 macro** en un conjunto de prueba independiente."
    )
    if config:
        st.divider()
        opciones = list(config["modelos"])
        etiquetas = {m: config["modelos"][m]["nombre"] + (" ⭐ final" if m == config["modelo_final"] else "")
                     for m in opciones}
        tipo = st.radio("Modelo", opciones, index=opciones.index(config["modelo_final"]),
                        format_func=etiquetas.get)
        info = config["modelos"][tipo]
        c1, c2 = st.columns(2)
        c1.metric("F1 macro test", f"{info['f1_macro_test']:.3f}")
        c2.metric("Accuracy test", f"{info['accuracy_test']:.3f}")
        c1.metric("AUC macro", f"{info['auc_macro_test']:.3f}")
        c2.metric("ms / imagen", f"{info['ms_por_imagen']:.0f}")
        st.caption(f"Entrenado: {config['fecha_entrenamiento']} · "
                   f"{sum(config['n_imagenes'].values())} imágenes")

# ---------------------------------------------------------------- cuerpo ----
st.title("🥭 Clasificador de frutas cultivadas en el Perú")
st.write("Sube una fotografía de una fruta y el modelo indicará a qué categoría pertenece.")

if config is None:
    st.error("No se encontró el modelo entrenado. Ejecuten el notebook completo: la última celda "
             "guarda `config.json` y los modelos en la carpeta `app/modelo/`.")
    st.stop()

CLASES = config["clases"]
NOMBRES = [config["nombres"].get(c, c) for c in CLASES]
st.caption("Categorías: " + " · ".join(NOMBRES))

try:
    modelo = cargar_modelo(tipo, config["modelos"][tipo]["archivo"])
except Exception as e:  # p. ej. versiones de librerías distintas a las del entrenamiento
    st.error(f"No se pudo cargar el modelo ({type(e).__name__}: {e}). Revisen que requirements.txt "
             "tenga las mismas versiones usadas en Colab.")
    st.stop()

pestana_subir, pestana_camara = st.tabs(["📁 Subir imagen", "📷 Tomar foto"])
with pestana_subir:
    archivo = st.file_uploader("Imagen (JPG, PNG o WEBP)", type=["jpg", "jpeg", "jfif", "png", "webp"])
with pestana_camara:
    foto = st.camera_input("Toma una foto de la fruta")
entrada = archivo or foto

if entrada is None:
    st.info("Esperando una imagen…")
    st.stop()

try:
    original = ImageOps.exif_transpose(Image.open(entrada)).convert("RGB")
    entrada.seek(0)
    img = car.cargar_imagen(entrada)
except Exception:
    st.error("El archivo no es una imagen válida.")
    st.stop()

t0 = time.perf_counter()
proba = predecir(tipo, modelo, img)
ms = 1000 * (time.perf_counter() - t0)
k = int(np.argmax(proba))
pred = NOMBRES[k]

col_img, col_res = st.columns([1, 1.2], gap="large")
with col_img:
    st.image(original, caption="Imagen cargada", width="stretch")

with col_res:
    st.subheader("Resultado")
    st.metric("Categoría predicha", pred)
    st.progress(float(proba[k]), text=f"Probabilidad estimada: {proba[k]:.1%}")
    if proba[k] < UMBRAL_CONFIANZA:
        st.warning("Confianza baja: la imagen podría no ser una de las frutas conocidas, "
                   "o la foto es poco clara. Prueba con otro ángulo o mejor iluminación.")
    descripcion = DESCRIPCIONES.get(CLASES[k])
    if descripcion:
        st.markdown(descripcion)

    datos = pd.DataFrame({"Fruta": NOMBRES, "Probabilidad": proba.astype(float)})
    grafico = (
        alt.Chart(datos)
        .mark_bar(cornerRadiusEnd=4)
        .encode(
            x=alt.X("Probabilidad:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%")),
            y=alt.Y("Fruta:N", sort="-x", title=None),
            color=alt.condition(alt.datum.Fruta == pred, alt.value("#2e7d32"), alt.value("#b0bec5")),
            tooltip=["Fruta", alt.Tooltip("Probabilidad:Q", format=".1%")],
        )
        .properties(height=36 * len(NOMBRES), title="Probabilidad por clase")
    )
    texto = grafico.mark_text(align="left", dx=4).encode(text=alt.Text("Probabilidad:Q", format=".1%"),
                                                          color=alt.value("#455a64"))
    st.altair_chart(grafico + texto, width="stretch")
    st.caption(f"Modelo: {config['modelos'][tipo]['nombre']} · inferencia: {ms:.0f} ms")

with st.expander("Ver detalles del modelo"):
    st.json({k2: v for k2, v in config["modelos"][tipo].items()})
    ruta_cm = RUTA_MODELO / "matrices_confusion.png"
    if ruta_cm.exists():
        st.image(str(ruta_cm), caption="Matrices de confusión en el conjunto de prueba", width="stretch")
