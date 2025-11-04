# Sistema de modulacion AM completo

import numpy as np
import matplotlib.pyplot as plt
from scipy.fft import fft, fftfreq, fftshift

# Parametros iniciales
fs = 10000             # frecuencia de muestreo
t = np.arange(0, 0.01, 1/fs)  # vector de tiempo

fm = 100               # frecuencia de la señal mensaje
fc = 1000              # frecuencia de la portadora
Am = 1                 # amplitud del mensaje
Ac = 1                 # amplitud de la portadora
mu = 0.7               # indice de modulacion

# Señal mensaje
m = Am * np.sin(2 * np.pi * fm * t)

# Señal portadora
c = Ac * np.cos(2 * np.pi * fc * t)

# Señal modulada AM
s = Ac * (1 + mu * np.sin(2 * np.pi * fm * t)) * np.cos(2 * np.pi * fc * t)

# Graficas en el dominio del tiempo
plt.figure(figsize=(10,6))
plt.subplot(3,1,1)
plt.plot(t, m)
plt.title('Señal mensaje')
plt.xlabel('Tiempo (s)')
plt.ylabel('Amplitud')

plt.subplot(3,1,2)
plt.plot(t, c)
plt.title('Señal portadora')
plt.xlabel('Tiempo (s)')
plt.ylabel('Amplitud')

plt.subplot(3,1,3)
plt.plot(t, s)
plt.title('Señal modulada AM')
plt.xlabel('Tiempo (s)')
plt.ylabel('Amplitud')
plt.tight_layout()
plt.show()

# Analisis en frecuencia
N = len(s)
S_f = fftshift(fft(s))
f = fftshift(fftfreq(N, 1/fs))

plt.figure(figsize=(8,5))
plt.plot(f, np.abs(S_f)/N)
plt.title('Espectro de la señal AM')
plt.xlabel('Frecuencia (Hz)')
plt.ylabel('Magnitud')
plt.xlim(0, 2000)
plt.grid()
plt.show()

# Simulacion de ruido
ruido = np.random.normal(0, 0.2, len(s))  # ruido gaussiano
s_ruido = s + ruido

plt.figure(figsize=(8,5))
plt.plot(t, s_ruido)
plt.title('Señal AM con ruido')
plt.xlabel('Tiempo (s)')
plt.ylabel('Amplitud')
plt.show()

# Simulacion de atenuacion y distorsion
s_atenuada = 0.4 * s  # la señal se reduce a 40 por ciento
s_distor = np.tanh(s)  # distorsion no lineal tipo saturacion

# Graficas comparativas
plt.figure(figsize=(10,7))

plt.subplot(3,1,1)
plt.plot(t, s)
plt.title('Señal AM original')
plt.xlabel('Tiempo (s)')
plt.ylabel('Amplitud')

plt.subplot(3,1,2)
plt.plot(t, s_atenuada)
plt.title('Señal AM con atenuacion')
plt.xlabel('Tiempo (s)')
plt.ylabel('Amplitud')

plt.subplot(3,1,3)
plt.plot(t, s_distor)
plt.title('Señal AM con distorsion')
plt.xlabel('Tiempo (s)')
plt.ylabel('Amplitud')

plt.tight_layout()
plt.show()


