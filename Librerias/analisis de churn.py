import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression


datos = {
    "Cliente": range(1, 11),
    "Edad": [25,34,40,28,50,37,29,45,33,41],
    "Tiempo_Servicio": [12,24,36,6,48,30,18,40,20,25],
    "Pagos": [100,200,300,80,400,250,120,380,220,270],
    "Churn": [0,1,0,1,0,0,1,1,0,0]  # 1 = se fue, 0 = se quedó
}

df = pd.DataFrame(datos)


print(" Total de clientes que se quedaron (0) vs se fueron (1):")
print(df["Churn"].value_counts())

print("Promedios de Edad, Tiempo y Pagos según Churn:")
print(df.groupby("Churn")[["Edad","Tiempo_Servicio","Pagos"]].mean())


sns.countplot(x="Churn", data=df)
plt.title("Clientes Retenidos (0) vs. Perdidos (1)")
plt.show()


sns.boxplot(x="Churn", y="Pagos", data=df)
plt.title("Pagos según Churn")
plt.show()


X = df[["Edad","Tiempo_Servicio","Pagos"]]  
y = df["Churn"]  

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

modelo = LogisticRegression()
modelo.fit(X_train, y_train)


predicciones = modelo.predict(X_test)
probabilidades = modelo.predict_proba(X_test)

print(" Predicciones del modelo (0=se queda, 1=se va):", predicciones)
print("Probabilidades de cada cliente (columna 1 = prob. de irse):", probabilidades[:,1])


plt.bar(range(len(probabilidades)), probabilidades[:,1], color="red", alpha=0.7)
plt.title("Probabilidad de Churn (irse) por cliente en el conjunto de prueba")
plt.xlabel("Cliente (índice en prueba)")
plt.ylabel("Probabilidad de irse")
plt.show()


resultado_tabla = X_test.copy()
resultado_tabla["Churn_Real"] = y_test.values
resultado_tabla["Churn_Predicho"] = predicciones
resultado_tabla["Prob_Irse"] = probabilidades[:,1]

print("Resultados Finales: ")
print(resultado_tabla)
