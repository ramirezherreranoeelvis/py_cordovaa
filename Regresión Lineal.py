# -*- coding: utf-8 -*-
"""
Created on Wed Feb  5 20:43:00 2025

@author: Gatomontes
"""

import numpy as np 
import matplotlib.pyplot as plt 
from sklearn.linear_model import LinearRegression

X = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10]).reshape(-1, 1)
Y = np.array([30, 35, 40, 50, 55, 65, 70, 80, 90, 100])

modelo = LinearRegression() 
modelo.fit(X, Y)

# Predicciones 
X_pred = np.linspace(1, 10, 100).reshape(-1, 1)
Y_pred = modelo.predict(X_pred)

plt.scatter(X, Y, color="blue", label="Datos Reales") 
plt.plot(X_pred, Y_pred, color="red", label="Regresión Lineal") 
plt.xlabel("Años de Experiencia") 
plt.ylabel("Salario (miles de dólares)")
plt.title("Regresión Lineal: Experiencia vs. Salario") 
plt.legend() 
plt.show()
print("xd")