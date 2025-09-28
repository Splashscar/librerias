import pandas as pd
import matplotlib.pyplot as plt


comentarios = {
    "Usuario": ["A", "B", "C", "D", "E"],
    "Texto": [
        "Me encanta este producto, es excelente!",
        "Muy malo, no lo recomiendo",
        "Está bien, pero podría mejorar",
        "Servicio horrible, una pérdida de dinero",
        "Fantástico, superó mis expectativas"
    ]
}

df = pd.DataFrame(comentarios)


positivas = ["encanta","excelente","bueno","fantástico","superó","genial"]
negativas = ["malo","horrible","pérdida","no lo recomiendo","terrible"]


def clasificar_sentimiento(texto):
    texto = texto.lower()
    if any(p in texto for p in positivas):
        return "Positivo"
    elif any(n in texto for n in negativas):
        return "Negativo"
    else:
        return "Neutro"

df["Sentimiento"] = df["Texto"].apply(clasificar_sentimiento)

conteo = df["Sentimiento"].value_counts()
print("\nConteo de sentimientos:\n", conteo)

conteo.plot(kind="bar", color=["green","red","gray"], alpha=0.7)
plt.title("Análisis de Sentimiento en Redes Sociales")
plt.xlabel("Sentimiento")
plt.ylabel("Cantidad de comentarios")
plt.show()
