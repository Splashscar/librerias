import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.statespace.sarimax import SARIMAX


fechas = pd.date_range(start="2020-01-01", periods=36, freq="M")
ventas = [2000,2200,2500,2400,2800,3500,3700,3600,3000,3300,3500,5000] * 3 
df = pd.DataFrame({"Fecha": fechas, "Ventas": ventas})


df["BlackFriday"] = [1 if fecha.month == 11 else 0 for fecha in df["Fecha"]]
df["Pandemia"] = [1 if fecha.year == 2020 and fecha.month in [4,5,6] else 0 for fecha in df["Fecha"]]


exogenas = df[["BlackFriday","Pandemia"]]
modelo = SARIMAX(df["Ventas"], order=(1,1,1), seasonal_order=(1,1,1,12), exog=exogenas)
resultado = modelo.fit(disp=False)


fechas_futuras = pd.date_range(df["Fecha"].iloc[-1] + pd.DateOffset(months=1), periods=12, freq="M")
black_friday_future = [1 if f.month == 11 else 0 for f in fechas_futuras]
pandemia_future = [0]*12  
exogenas_future = pd.DataFrame({"BlackFriday": black_friday_future, "Pandemia": pandemia_future}, index=fechas_futuras)

pronostico = resultado.get_forecast(steps=12, exog=exogenas_future)
predicciones = pronostico.predicted_mean
ic = pronostico.conf_int()


plt.figure(figsize=(12,6))
plt.plot(df["Fecha"], df["Ventas"], label="Histórico")

plt.plot(pd.date_range(df["Fecha"].iloc[-1], periods=12, freq="M"), predicciones, label="Pronóstico", color="red")
plt.fill_between(pd.date_range(df["Fecha"].iloc[-1], periods=12, freq="M"), ic.iloc[:,0], ic.iloc[:,1], color="pink", alpha=0.3)

plt.scatter(df.loc[df["BlackFriday"]==1,"Fecha"], df.loc[df["BlackFriday"]==1,"Ventas"], color="green", label="Black Friday", marker="^", s=100)
plt.scatter(df.loc[df["Pandemia"]==1,"Fecha"], df.loc[df["Pandemia"]==1,"Ventas"], color="orange", label="Pandemia", marker="x", s=100)

plt.legend()
plt.title("Ventas históricas, pronóstico y eventos externos")
plt.show()



resultado_tabla = pd.DataFrame({
    "Fecha": fechas_futuras,
    "Pronostico": predicciones.values,
    "IC_Lower": ic.iloc[:,0].values,
    "IC_Upper": ic.iloc[:,1].values,
    "BlackFriday": exogenas_future["BlackFriday"].values,
    "Pandemia": exogenas_future["Pandemia"].values
})

print("Resultados del Pronóstico: ")
print(resultado_tabla)
