import pandas as pd
import numpy as np
from sklearn.tree import DecisionTreeClassifier
import matplotlib.pyplot as plt


temperatura = np.random.randint(60, 90, 20)
vibracion = np.random.randint(5, 15, 20)

# Regla para generar fallas: temp > 80 y vibración > 10
falla = [(1 if t>80 and v>10 else 0) for t,v in zip(temperatura, vibracion)]

df = pd.DataFrame({
    "Temperatura": temperatura,
    "Vibracion": vibracion,
    "Falla": falla
})

print("Datos de sensores: ", df)


X = df[["Temperatura","Vibracion"]]
y = df["Falla"]

modelo = DecisionTreeClassifier(random_state=0)
modelo.fit(X, y)


nuevos_datos = pd.DataFrame({
    "Temperatura": [75, 85, 82],
    "Vibracion": [9, 12, 7]
})

predicciones = modelo.predict(nuevos_datos)
print("\nNuevas lecturas con predicciones de falla:\n")
print(pd.concat([nuevos_datos, pd.Series(predicciones, name="Falla_Predicha")], axis=1))



plt.figure(figsize=(10,5))
plt.plot(df.index, df["Temperatura"], label="Temperatura", marker="o")
plt.plot(df.index, df["Vibracion"], label="Vibración", marker="s")


fallas_idx = df.index[df["Falla"]==1]
plt.scatter(fallas_idx, df.loc[fallas_idx,"Temperatura"], color="red", label="Falla detectada", zorder=5)

plt.title("Sensores y fallas en el tiempo")
plt.xlabel("Lectura")
plt.ylabel("Valor del sensor")
plt.legend()
plt.show()
