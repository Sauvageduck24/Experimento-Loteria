"""
Sistema de Reinforcement Learning para estrategias de lotería.
Implementa un agente inteligente que aprende a seleccionar números de lotería
optimizando el retorno de inversión considerando el costo de 3€ por boleto.
"""

import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from torch.cuda.amp import autocast, GradScaler
import gymnasium as gym
from gymnasium import spaces
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import logging
import os
import json
import random
from typing import Dict, List, Tuple, Optional
from collections import deque
import pickle
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

# Crear carpeta data si no existe
if not os.path.exists('data'):
    os.makedirs('data')

# Configuración de logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('data/rl_loteria.log'),
        logging.StreamHandler()
    ]
)

# Configuración de matplotlib
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

# Configurar PyTorch para reproducibilidad y CUDA
torch.manual_seed(42)
np.random.seed(42)
random.seed(42)

# Configurar dispositivo (CUDA si está disponible, CPU si no)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
logging.info(f"Usando dispositivo: {device}")
if torch.cuda.is_available():
    logging.info(f"GPU: {torch.cuda.get_device_name(0)}")
    logging.info(f"Memoria GPU: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
    
    # Optimizaciones para GPU
    torch.backends.cudnn.benchmark = True  # Optimizar para redes fijas
    torch.backends.cudnn.deterministic = False  # Permitir optimizaciones no deterministas para velocidad
    logging.info("Optimizaciones GPU habilitadas")


class LoteriaEnvironment(gym.Env):
    """
    Entorno de gymnasium para simular el juego de lotería.
    
    Propósito: Proporcionar un entorno estandarizado para entrenar
    agentes de RL en la selección de números de lotería.
    """
    
    def __init__(self, datos_entrenamiento: pd.DataFrame, capital_inicial: float = 1000.0, 
                 max_boletos_por_sorteo: int = 3, num_digitos: int = 1, 
                 historial_ventana: int = 10):
        """
        Inicializa el entorno de lotería.
        
        Args:
            datos_entrenamiento (pd.DataFrame): Datos históricos para simulación
            capital_inicial (float): Capital inicial del agente
            max_boletos_por_sorteo (int): Máximo número de boletos por sorteo
            num_digitos (int): Número de últimos dígitos a considerar (1-5)
            historial_ventana (int): Número de sorteos previos a incluir en el estado
        """
        super().__init__()
        
        self.datos = datos_entrenamiento.copy()
        self.capital_inicial = capital_inicial
        self.costo_boleto = 3.0  # Costo por boleto
        self.max_boletos_por_sorteo = max_boletos_por_sorteo
        self.num_digitos = max(1, min(5, num_digitos))  # Limitar entre 1 y 5
        self.historial_ventana = max(0, int(historial_ventana))
        self._hist_features_por_sorteo = 5  # terminación, paridad, suma, primer dígito, últimos 2
        
        # Premios de la lotería (REALISTAS para lotería española)
        self.premios = {
            'primer_premio': 30000.0,      # Solo con número completo
            'segundo_premio': 6000.0,      # Solo con número completo
            'reintegro': 3.0               # Solo con último dígito (costo del boleto)
        }
        
        # Premios por terminación (más realistas)
        self.premios_terminacion = {
            1: 3.0,    # Último dígito: 3€ (costo del boleto)
            2: 15.0,   # Últimos 2 dígitos: 15€
            3: 150.0,  # Últimos 3 dígitos: 150€
            4: 1500.0, # Últimos 4 dígitos: 1500€
            5: 30000.0 # Últimos 5 dígitos: primer premio
        }
        
        # Estado del juego
        self.capital_actual = capital_inicial
        self.numeros_comprados = set()  # Números completos comprados
        self.indice_sorteo_actual = 0
        self.ganancias_totales = 0.0
        self.gastos_totales = 0.0
        self.historial_decisiones = []
        
        # Espacio de observación: [capital, fecha_dia, fecha_mes, terminacion,
        # suma_digitos, es_par, boletos_disponibles] + [10 características de patrones] + historial ventana (N*5)
        max_terminacion = (10 ** self.num_digitos) - 1
        base_low = np.array([0, 0, 0, 0, 0, 0, 0], dtype=np.float32)
        base_high = np.array([
            10, 1, 1, max_terminacion, 1, 1, max_boletos_por_sorteo
        ], dtype=np.float32)
        
        # Características de patrones (10 características)
        patrones_low = np.zeros(10, dtype=np.float32)
        patrones_high = np.ones(10, dtype=np.float32)
        
        hist_low = np.zeros(self.historial_ventana * self._hist_features_por_sorteo, 
                            dtype=np.float32)
        hist_high = np.ones(self.historial_ventana * self._hist_features_por_sorteo, 
                            dtype=np.float32)
        
        self.observation_space = spaces.Box(
            low=np.concatenate([base_low, patrones_low, hist_low]),
            high=np.concatenate([base_high, patrones_high, hist_high]),
            dtype=np.float32
        )
        
        # Calcular número de acciones basado en dígitos
        self.num_acciones = 10 ** self.num_digitos + 1  # +1 para "no comprar"
        
        # Espacio de acción: [no_comprar, comprar_00, comprar_01, ..., comprar_99, ...]
        # 0 = no comprar, 1-N = comprar números que terminen en la combinación específica
        self.action_space = spaces.Discrete(self.num_acciones)
        
        # Información del episodio
        self.episodio_terminado = False
        self.pasos_episodio = 0
        self.max_pasos = len(self.datos)
        
    def reset(self, seed=None):
        """
        Reinicia el entorno para un nuevo episodio.
        
        Returns:
            np.ndarray: Estado inicial del entorno
        """
        super().reset(seed=seed)
        
        # Reiniciar estado del juego
        self.capital_actual = self.capital_inicial
        self.numeros_comprados = set()
        self.indice_sorteo_actual = 0
        self.ganancias_totales = 0.0
        self.gastos_totales = 0.0
        self.historial_decisiones = []
        self.episodio_terminado = False
        self.pasos_episodio = 0
        
        return self._obtener_estado(), {}
    
    def step(self, action):
        """
        Ejecuta una acción del agente.
        
        Args:
            action (int): Acción del agente (0=no comprar, 1-10=comprar números que terminen en 0-9)
            
        Returns:
            tuple: (estado, recompensa, terminado, truncado, info)
        """
        if self.episodio_terminado:
            return self._obtener_estado(), 0, True, False, {}
        
        # Obtener datos del sorteo actual
        sorteo_actual = self.datos.iloc[self.indice_sorteo_actual]
        primer_premio = sorteo_actual['primer_premio_normalizado']
        segundo_premio = sorteo_actual['segundo_premio_normalizado']
        
        # Interpretar acción
        if action == 0:  # No comprar
            comprar = False
            numero_a_comprar = None
        else:
            # action 1-N corresponde a números que terminan en la combinación específica
            terminacion_deseada = action - 1
            comprar = True
            numero_a_comprar = terminacion_deseada
        
        # Ejecutar compra si es posible
        recompensa = 0.0
        ganancia_sorteo = 0.0
        
        if comprar and numero_a_comprar is not None:
            # Verificar si se puede comprar (capital y límite de boletos)
            if self.capital_actual >= self.costo_boleto:
                # Generar número completo que termine en la terminación deseada
                numero_completo = self._generar_numero_completo(numero_a_comprar, primer_premio)
                
                # Comprar boleto
                self.capital_actual -= self.costo_boleto
                self.gastos_totales += self.costo_boleto
                self.numeros_comprados.add(numero_completo)
                
                # Verificar ganancias
                ganancia_sorteo = self._calcular_ganancia(numero_completo, primer_premio, segundo_premio)
                
                # Actualizar capital y ganancias
                self.capital_actual += ganancia_sorteo
                self.ganancias_totales += ganancia_sorteo
                
                # Recompensa inmediata: ganancia - costo
                recompensa = ganancia_sorteo - self.costo_boleto
            else:
                # No hay capital suficiente
                recompensa = -0.5
        else:
            # No comprar - penalización muy pequeña por oportunidad perdida
            recompensa = -0.01
        
        # Registrar decisión
        self.historial_decisiones.append({
            'paso': self.pasos_episodio,
            'accion': action,
            'comprar': comprar,
            'numero_comprado': numero_a_comprar if comprar else None,
            'capital': self.capital_actual,
            'recompensa': recompensa,
            'ganancia_sorteo': ganancia_sorteo,
            'primer_premio': primer_premio,
            'segundo_premio': segundo_premio
        })
        
        # Avanzar al siguiente sorteo
        self.indice_sorteo_actual += 1
        self.pasos_episodio += 1
        
        # Verificar si el episodio ha terminado
        if self.indice_sorteo_actual >= len(self.datos):
            self.episodio_terminado = True
        
        # Calcular recompensa final del episodio (bonificación por ROI final)
        if self.episodio_terminado:
            # Calcular ROI final
            if self.gastos_totales > 0:
                roi_final = (self.ganancias_totales - self.gastos_totales) / self.gastos_totales
                # Limitar el ROI a un rango razonable para evitar recompensas extremas
                roi_final = max(-1.0, min(roi_final, 2.0))  # Limitar entre -100% y +200%
                # Bonificación final basada en ROI (no duplica la recompensa anterior)
                bonificacion_final = roi_final * 5  # Escalar para mejor aprendizaje
                recompensa += bonificacion_final
                
                #logging.info(f"🏁 Episodio terminado - ROI: {roi_final:.2%}, Bonificación: {bonificacion_final:.2f}")
        
        return self._obtener_estado(), recompensa, self.episodio_terminado, False, {}
    
    def _generar_numero_completo(self, terminacion_deseada: int, primer_premio: int) -> int:
        """
        Genera un número completo que termine en la terminación especificada
        usando estrategias inteligentes basadas en patrones históricos.
        
        Args:
            terminacion_deseada (int): Terminación deseada (0-99999 para 1-5 dígitos)
            primer_premio (int): Número del primer premio para referencia
            
        Returns:
            int: Número completo generado inteligentemente
        """
        # Caso especial: si num_digitos=5, la terminación ya es el número completo
        if self.num_digitos >= 5:
            numero_completo = terminacion_deseada
            # Convertir a string y rellenar a 5 dígitos
            numero_str = str(numero_completo).zfill(5)
            numero_completo = int(numero_str)
            
            # Si es exactamente igual al primer premio, cambiar el primer dígito
            if numero_completo == primer_premio:
                # Cambiar el primer dígito a algo diferente
                primer_digito = (numero_completo // 10000) % 10
                nuevo_primer_digito = (primer_digito + 1) % 10
                if nuevo_primer_digito == 0:
                    nuevo_primer_digito = 1
                numero_completo = nuevo_primer_digito * 10000 + (numero_completo % 10000)
            
            return numero_completo
        
        # ESTRATEGIA INTELIGENTE: Analizar patrones históricos
        numero_completo = self._seleccionar_numero_inteligente(terminacion_deseada, primer_premio)
        
        return numero_completo
    
    def _seleccionar_numero_inteligente(self, terminacion_deseada: int, primer_premio: int) -> int:
        """
        Selecciona un número completo usando estrategias basadas en patrones históricos.
        
        Args:
            terminacion_deseada (int): Terminación deseada
            primer_premio (int): Número del primer premio actual
            
        Returns:
            int: Número completo seleccionado inteligentemente
        """
        # Obtener historial reciente para análisis
        historial_reciente = self._obtener_historial_reciente(5)  # Últimos 5 sorteos
        
        # Estrategia 1: Evitar números que coincidan con premios recientes
        numeros_evitar = set()
        if self.indice_sorteo_actual > 0:
            for i in range(1, min(6, self.indice_sorteo_actual + 1)):
                idx = self.indice_sorteo_actual - i
                if idx >= 0:
                    sorteo_previo = self.datos.iloc[idx]
                    numeros_evitar.add(int(sorteo_previo['primer_premio_normalizado']))
                    numeros_evitar.add(int(sorteo_previo['segundo_premio_normalizado']))
        
        # Estrategia 2: Analizar patrones de terminaciones recientes
        terminaciones_recientes = []
        for i in range(1, min(6, self.indice_sorteo_actual + 1)):
            idx = self.indice_sorteo_actual - i
            if idx >= 0:
                sorteo_previo = self.datos.iloc[idx]
                term = int(sorteo_previo['primer_premio_normalizado']) % (10 ** self.num_digitos)
                terminaciones_recientes.append(term)
        
        # Estrategia 3: Seleccionar número basándose en patrones
        if self.num_digitos == 1:
            # Para 1 dígito: usar estrategia de "hot/cold" numbers
            numero_completo = self._estrategia_1_digito(terminacion_deseada, primer_premio, numeros_evitar, terminaciones_recientes)
        elif self.num_digitos == 2:
            # Para 2 dígitos: usar estrategia de combinaciones
            numero_completo = self._estrategia_2_digitos(terminacion_deseada, primer_premio, numeros_evitar, terminaciones_recientes)
        else:
            # Para 3+ dígitos: usar estrategia de secuencias
            numero_completo = self._estrategia_multiple_digitos(terminacion_deseada, primer_premio, numeros_evitar, terminaciones_recientes)
        
        return numero_completo
    
    def _estrategia_1_digito(self, terminacion_deseada: int, primer_premio: int, 
                             numeros_evitar: set, terminaciones_recientes: list) -> int:
        """
        Estrategia para seleccionar números de 1 dígito.
        
        Args:
            terminacion_deseada (int): Dígito deseado (0-9)
            primer_premio (int): Primer premio actual
            numeros_evitar (set): Números a evitar
            terminaciones_recientes (list): Terminaciones recientes
            
        Returns:
            int: Número completo seleccionado
        """
        # Contar frecuencia de cada dígito en terminaciones recientes
        frecuencias = {}
        for term in terminaciones_recientes:
            frecuencias[term] = frecuencias.get(term, 0) + 1
        
        # Estrategia: si la terminación deseada ha aparecido mucho, usar números "fríos"
        # si ha aparecido poco, usar números "calientes"
        if frecuencias.get(terminacion_deseada, 0) >= 2:
            # Número "caliente" - usar dígitos que no han aparecido recientemente
            digitos_frios = [d for d in range(10) if d not in frecuencias or frecuencias[d] == 0]
            if digitos_frios:
                primer_digito = np.random.choice(digitos_frios)
            else:
                primer_digito = np.random.randint(1, 10)
        else:
            # Número "frío" - usar dígitos que han aparecido recientemente
            digitos_calientes = [d for d in range(10) if frecuencias.get(d, 0) > 0]
            if digitos_calientes:
                primer_digito = np.random.choice(digitos_calientes)
            else:
                primer_digito = np.random.randint(1, 10)
        
        # Generar número completo
        numero_completo = primer_digito * 10000 + terminacion_deseada
        
        # Asegurar que no coincida con números a evitar
        intentos = 0
        while numero_completo in numeros_evitar and intentos < 10:
            primer_digito = np.random.randint(1, 10)
            numero_completo = primer_digito * 10000 + terminacion_deseada
            intentos += 1
        
        return numero_completo
    
    def _estrategia_2_digitos(self, terminacion_deseada: int, primer_premio: int,
                              numeros_evitar: set, terminaciones_recientes: list) -> int:
        """
        Estrategia para seleccionar números de 2 dígitos.
        
        Args:
            terminacion_deseada (int): Terminación de 2 dígitos (0-99)
            primer_premio (int): Primer premio actual
            numeros_evitar (set): Números a evitar
            terminaciones_recientes (list): Terminaciones recientes
            
        Returns:
            int: Número completo seleccionado
        """
        # Analizar patrones de 2 dígitos
        patrones_2dig = {}
        for term in terminaciones_recientes:
            if term < 100:  # Solo 2 dígitos
                patrones_2dig[term] = patrones_2dig.get(term, 0) + 1
        
        # Estrategia: usar números que complementen la terminación
        # Si la terminación es "baja" (0-49), usar primer dígito "alto" (5-9)
        # Si la terminación es "alta" (50-99), usar primer dígito "bajo" (1-4)
        if terminacion_deseada < 50:
            primer_digito = np.random.randint(5, 10)
        else:
            primer_digito = np.random.randint(1, 5)
        
        # Generar número completo
        numero_completo = primer_digito * 10000 + terminacion_deseada
        
        # Asegurar que no coincida con números a evitar
        intentos = 0
        while numero_completo in numeros_evitar and intentos < 10:
            if terminacion_deseada < 50:
                primer_digito = np.random.randint(5, 10)
            else:
                primer_digito = np.random.randint(1, 5)
            numero_completo = primer_digito * 10000 + terminacion_deseada
            intentos += 1
        
        return numero_completo
    
    def _estrategia_multiple_digitos(self, terminacion_deseada: int, primer_premio: int,
                                    numeros_evitar: set, terminaciones_recientes: list) -> int:
        """
        Estrategia para seleccionar números de 3+ dígitos.
        
        Args:
            terminacion_deseada (int): Terminación de múltiples dígitos
            primer_premio (int): Primer premio actual
            numeros_evitar (set): Números a evitar
            terminaciones_recientes (list): Terminaciones recientes
            
        Returns:
            int: Número completo seleccionado
        """
        # Para múltiples dígitos, usar estrategia de secuencias
        # Analizar si hay patrones en las terminaciones
        if len(terminaciones_recientes) >= 3:
            # Buscar secuencias aritméticas
            secuencias = []
            for i in range(len(terminaciones_recientes) - 2):
                diff1 = terminaciones_recientes[i+1] - terminaciones_recientes[i]
                diff2 = terminaciones_recientes[i+2] - terminaciones_recientes[i+1]
                if abs(diff1 - diff2) <= 1:  # Secuencia aproximada
                    secuencias.append((terminaciones_recientes[i], diff1))
            
            if secuencias:
                # Usar la secuencia más reciente para predecir
                ultima_secuencia = secuencias[-1]
                siguiente_predicho = ultima_secuencia[0] + ultima_secuencia[1]
                
                # Si la terminación deseada está cerca del predicho, usar estrategia conservadora
                if abs(terminacion_deseada - siguiente_predicho) <= 10:
                    primer_digito = np.random.randint(1, 6)  # Conservador
                else:
                    primer_digito = np.random.randint(6, 10)  # Agresivo
            else:
                primer_digito = np.random.randint(1, 10)
        else:
            primer_digito = np.random.randint(1, 10)
        
        # Generar número completo
        numero_completo = primer_digito * 10000 + terminacion_deseada
        
        # Asegurar que no coincida con números a evitar
        intentos = 0
        while numero_completo in numeros_evitar and intentos < 10:
            primer_digito = np.random.randint(1, 10)
            numero_completo = primer_digito * 10000 + terminacion_deseada
            intentos += 1
        
        return numero_completo
    
    def _calcular_ganancia(self, numero_comprado: int, primer_premio: int, segundo_premio: int) -> float:
        """
        Calcula la ganancia realista para un número comprado.
        
        Args:
            numero_comprado (int): Número completo comprado
            primer_premio (int): Número del primer premio
            segundo_premio (int): Número del segundo premio
            
        Returns:
            float: Ganancia total
        """
        ganancia = 0.0
        
        # Primer premio (número completo debe coincidir)
        if numero_comprado == primer_premio:
            ganancia += self.premios['primer_premio']
        
        # Segundo premio (número completo debe coincidir)
        if numero_comprado == segundo_premio:
            ganancia += self.premios['segundo_premio']
        
        # Premios por terminación (últimos dígitos)
        terminacion_numero = numero_comprado % (10 ** self.num_digitos)
        terminacion_premio = primer_premio % (10 ** self.num_digitos)
        
        if terminacion_numero == terminacion_premio:
            premio_terminacion = self.premios_terminacion.get(self.num_digitos, 0.0)
            ganancia += premio_terminacion
        
        return ganancia
    
    def _obtener_estado(self):
        """
        Obtiene el estado actual del entorno incluyendo historial deslizante
        y análisis de patrones de terminaciones.
        
        Returns:
            np.ndarray: Vector de estado (7 + 10 + N*5) características
        """
        # Calcular dimensión total del estado: 7 (base) + 10 (patrones) + N*5 (historial)
        dim_total = 7 + 10 + self.historial_ventana * self._hist_features_por_sorteo
        if self.indice_sorteo_actual >= len(self.datos):
            return np.zeros(dim_total, dtype=np.float32)
        
        sorteo_actual = self.datos.iloc[self.indice_sorteo_actual]
        fecha = pd.to_datetime(sorteo_actual['fecha'])
        primer_premio = sorteo_actual['primer_premio_normalizado']
        
        # Características del estado actual (normalizadas para estabilidad)
        capital = min(self.capital_actual / 1000.0, 10.0)
        dia = fecha.day / 31.0
        mes = fecha.month / 12.0
        terminacion = primer_premio % (10 ** self.num_digitos)
        suma_digitos = min(sum(int(d) for d in str(primer_premio)) / 45.0, 1.0)
        es_par = 1.0 if primer_premio % 2 == 0 else 0.0
        boletos_disponibles = min(
            self.max_boletos_por_sorteo, int(self.capital_actual / self.costo_boleto)
        )
        
        # NUEVAS CARACTERÍSTICAS: Análisis de patrones de terminaciones
        patrones_terminaciones = self._analizar_patrones_terminaciones()
        
        estado_actual = np.array([
            capital, dia, mes, terminacion, suma_digitos, es_par, boletos_disponibles
        ], dtype=np.float32)
        
        historial = self._obtener_historial_reciente(self.historial_ventana)
        
        # Combinar estado base, patrones y historial
        estado_completo = np.concatenate([estado_actual, patrones_terminaciones, historial])
        
        return estado_completo
    
    def _analizar_patrones_terminaciones(self) -> np.ndarray:
        """
        Analiza patrones de terminaciones recientes para mejorar el estado.
        
        Returns:
            np.ndarray: Vector de características de patrones
        """
        if self.indice_sorteo_actual < 5:
            # Si no hay suficientes datos históricos, retornar ceros
            return np.zeros(10, dtype=np.float32)
        
        # Obtener terminaciones de los últimos 10 sorteos
        terminaciones_recientes = []
        for i in range(1, min(11, self.indice_sorteo_actual + 1)):
            idx = self.indice_sorteo_actual - i
            if idx >= 0:
                sorteo_previo = self.datos.iloc[idx]
                term = int(sorteo_previo['primer_premio_normalizado']) % (10 ** self.num_digitos)
                terminaciones_recientes.append(term)
        
        if not terminaciones_recientes:
            return np.zeros(10, dtype=np.float32)
        
        # Característica 1: Frecuencia de la terminación actual
        terminacion_actual = int(self.datos.iloc[self.indice_sorteo_actual]['primer_premio_normalizado']) % (10 ** self.num_digitos)
        frecuencia_actual = terminaciones_recientes.count(terminacion_actual) / len(terminaciones_recientes)
        
        # Característica 2: Tendencia de terminaciones (creciente/decreciente)
        if len(terminaciones_recientes) >= 3:
            tendencia = np.polyfit(range(len(terminaciones_recientes)), terminaciones_recientes, 1)[0]
            tendencia_norm = np.tanh(tendencia / 100.0)  # Normalizar entre -1 y 1
        else:
            tendencia_norm = 0.0
        
        # Característica 3: Variabilidad de terminaciones
        varianza_terminaciones = np.var(terminaciones_recientes) if len(terminaciones_recientes) > 1 else 0.0
        varianza_norm = min(varianza_terminaciones / 1000.0, 1.0)  # Normalizar
        
        # Característica 4: Secuencias consecutivas
        secuencias_consecutivas = 0
        for i in range(len(terminaciones_recientes) - 1):
            if abs(terminaciones_recientes[i+1] - terminaciones_recientes[i]) <= 1:
                secuencias_consecutivas += 1
        secuencias_norm = min(secuencias_consecutivas / len(terminaciones_recientes), 1.0)
        
        # Característica 5: Números "calientes" (que han aparecido más de una vez)
        frecuencias = {}
        for term in terminaciones_recientes:
            frecuencias[term] = frecuencias.get(term, 0) + 1
        numeros_calientes = sum(1 for freq in frecuencias.values() if freq > 1)
        calientes_norm = numeros_calientes / len(frecuencias) if frecuencias else 0.0
        
        # Característica 6: Última terminación vs promedio
        ultima_terminacion = terminaciones_recientes[0] if terminaciones_recientes else 0
        promedio_terminaciones = np.mean(terminaciones_recientes) if terminaciones_recientes else 0
        diferencia_promedio = abs(ultima_terminacion - promedio_terminaciones) / max(promedio_terminaciones, 1)
        diferencia_norm = min(diferencia_promedio, 1.0)
        
        # Característica 7: Patrón de paridad en terminaciones
        terminaciones_pares = sum(1 for term in terminaciones_recientes if term % 2 == 0)
        paridad_norm = terminaciones_pares / len(terminaciones_recientes) if terminaciones_recientes else 0.5
        
        # Característica 8: Rango de terminaciones
        if terminaciones_recientes:
            rango_terminaciones = max(terminaciones_recientes) - min(terminaciones_recientes)
            rango_norm = min(rango_terminaciones / (10 ** self.num_digitos), 1.0)
        else:
            rango_norm = 0.0
        
        # Característica 9: Moda de terminaciones
        if frecuencias:
            moda = max(frecuencias.values())
            moda_norm = moda / len(terminaciones_recientes)
        else:
            moda_norm = 0.0
        
        # Característica 10: Predicción de siguiente terminación
        if len(terminaciones_recientes) >= 2:
            # Predicción simple basada en la diferencia entre los dos últimos
            ultima = terminaciones_recientes[0]
            penultima = terminaciones_recientes[1]
            diferencia = ultima - penultima
            siguiente_predicho = (ultima + diferencia) % (10 ** self.num_digitos)
            # Normalizar la predicción
            prediccion_norm = siguiente_predicho / (10 ** self.num_digitos)
        else:
            prediccion_norm = 0.5
        
        # Retornar vector de características de patrones
        return np.array([
            frecuencia_actual, tendencia_norm, varianza_norm, secuencias_norm,
            calientes_norm, diferencia_norm, paridad_norm, rango_norm,
            moda_norm, prediccion_norm
        ], dtype=np.float32)
    
    def _obtener_historial_reciente(self, ultimos_n: int = 10) -> np.ndarray:
        """
        Genera características de los últimos N sorteos previos.
        
        Args:
            ultimos_n (int): Número de sorteos previos a considerar
        
        Returns:
            np.ndarray: Vector de longitud N*5 con características normalizadas
        """
        if ultimos_n <= 0 or self.indice_sorteo_actual == 0:
            return np.zeros(self._hist_features_por_sorteo * max(ultimos_n, 0),
                            dtype=np.float32)
        
        max_terminacion = float((10 ** self.num_digitos))
        historial: List[float] = []
        
        for i in range(1, ultimos_n + 1):
            idx = self.indice_sorteo_actual - i
            if idx < 0:
                # Completar con ceros si no hay suficientes sorteos previos
                historial.extend([0.0] * self._hist_features_por_sorteo)
                continue
            
            sorteo = self.datos.iloc[idx]
            pp = int(sorteo['primer_premio_normalizado'])
            
            # Características normalizadas del sorteo histórico
            term_norm = (pp % (10 ** self.num_digitos)) / max_terminacion
            paridad = 1.0 if (pp % 2 == 0) else 0.0
            suma_norm = min(sum(int(d) for d in str(pp)) / 45.0, 1.0)
            # Primer dígito normalizado [0-1]
            pp_str = str(pp)
            primer_dig_norm = int(pp_str[0]) / 9.0 if pp_str else 0.0
            # Últimos 2 dígitos normalizados [0-1]
            ult2_norm = (pp % 100) / 99.0
            
            historial.extend([
                float(term_norm), float(paridad), float(suma_norm),
                float(primer_dig_norm), float(ult2_norm)
            ])
        
        return np.array(historial, dtype=np.float32)
    
    def obtener_estadisticas_episodio(self):
        """
        Obtiene estadísticas del episodio actual.
        
        Returns:
            Dict: Estadísticas del episodio
        """
        roi = (self.ganancias_totales - self.gastos_totales) / self.gastos_totales if self.gastos_totales > 0 else 0
        
        return {
            'capital_final': self.capital_actual,
            'ganancias_totales': self.ganancias_totales,
            'gastos_totales': self.gastos_totales,
            'roi': roi,
            'numeros_comprados': len(self.numeros_comprados),
            'pasos_episodio': self.pasos_episodio
        }


class PrioritizedReplayMemory:
    """
    Memoria de repetición con priorización proporcional (PER).
    
    Propósito: Aumentar la eficiencia del aprendizaje priorizando
    experiencias con mayor error TD.
    
    Args:
        capacidad (int): Número máximo de transiciones almacenadas
        alpha (float): Grado de priorización (0=uniforme, 1=total)
        beta_inicial (float): Sesgo de corrección de importancia inicial
        beta_incremento (float): Incremento por paso de beta hacia 1
        epsilon (float): Pequeño valor para evitar prioridades cero
    """
    
    def __init__(self, capacidad: int, alpha: float = 0.6, beta_inicial: float = 0.4,
                 beta_incremento: float = 1e-3, epsilon: float = 1e-5):
        self.capacidad = int(capacidad)
        self.alpha = float(alpha)
        self.beta = float(beta_inicial)
        self.beta_incremento = float(beta_incremento)
        self.epsilon = float(epsilon)
        
        self.buffer: List[Tuple] = []
        self.prioridades = np.zeros((self.capacidad,), dtype=np.float32)
        self.indice_siguiente = 0
        self.tamano = 0
    
    def __len__(self) -> int:
        """Returns: int: Número de elementos almacenados"""
        return self.tamano
    
    def agregar(self, transicion: Tuple, prioridad: Optional[float] = None):
        """
        Agrega una transición a la memoria.
        
        Args:
            transicion (Tuple): (estado, accion, recompensa, siguiente_estado, terminado)
            prioridad (Optional[float]): Prioridad inicial; por defecto usa máxima
        Returns:
            None
        """
        if len(self.buffer) < self.capacidad:
            self.buffer.append(transicion)
        else:
            self.buffer[self.indice_siguiente] = transicion
        
        if prioridad is None:
            max_prio = self.prioridades.max() if self.tamano > 0 else 1.0
        else:
            max_prio = float(prioridad)
        
        self.prioridades[self.indice_siguiente] = max_prio
        
        self.indice_siguiente = (self.indice_siguiente + 1) % self.capacidad
        self.tamano = min(self.tamano + 1, self.capacidad)
    
    def muestrear(self, batch_size: int):
        """
        Muestrea un batch con probabilidades proporcionales a prioridades^alpha.
        
        Args:
            batch_size (int): Tamaño del batch a muestrear
        Returns:
            Tuple[List[Tuple], np.ndarray, np.ndarray]: (transiciones, indices, pesos_IS)
        """
        if self.tamano == 0:
            raise ValueError("Memoria PER vacía")
        
        prioridades_validas = self.prioridades[:self.tamano]
        if prioridades_validas.sum() == 0.0:
            probs = np.ones_like(prioridades_validas) / prioridades_validas.size
        else:
            probs = prioridades_validas ** self.alpha
            probs = probs / probs.sum()
        
        indices = np.random.choice(self.tamano, batch_size, p=probs, replace=False)
        transiciones = [self.buffer[i] for i in indices]
        
        # Pesos de corrección de importancia
        pesos = (self.tamano * probs[indices]) ** (-self.beta)
        pesos = pesos / pesos.max()
        pesos = pesos.astype(np.float32)
        
        # Annealing de beta
        self.beta = min(1.0, self.beta + self.beta_incremento)
        
        return transiciones, indices.astype(np.int64), pesos
    
    def actualizar_prioridades(self, indices: np.ndarray, prioridades_nuevas: np.ndarray):
        """
        Actualiza prioridades de un conjunto de índices.
        
        Args:
            indices (np.ndarray): Índices en el buffer
            prioridades_nuevas (np.ndarray): Nuevas prioridades (valores positivos)
        Returns:
            None
        """
        for idx, prio in zip(indices, prioridades_nuevas):
            self.prioridades[int(idx)] = float(abs(prio) + self.epsilon)


class DQNAgent:
    """
    Agente de Deep Q-Network para aprender estrategias de lotería.
    
    Propósito: Implementar un agente de RL que aprenda a seleccionar
    números de lotería optimizando el retorno de inversión.
    """
    
    def __init__(self, estado_size: int, accion_size: int, learning_rate: float = 0.001, 
                 max_boletos_por_sorteo: int = 3, num_digitos: int = 1, 
                 historial_ventana: int = 0):
        """
        Inicializa el agente DQN.
        
        Args:
            estado_size (int): Tamaño del vector de estado
            accion_size (int): Número de acciones posibles
            learning_rate (float): Tasa de aprendizaje
            max_boletos_por_sorteo (int): Máximo número de boletos por sorteo
            num_digitos (int): Número de últimos dígitos a considerar
            historial_ventana (int): Longitud de la ventana histórica (N)
        """
        self.estado_size = estado_size
        self.accion_size = accion_size
        self.learning_rate = learning_rate
        self.max_boletos_por_sorteo = max_boletos_por_sorteo
        self.num_digitos = num_digitos
        self.historial_ventana = max(0, int(historial_ventana))
        
        # Redes neuronales (Dueling)
        self.q_network = QNetwork(estado_size, accion_size, 
                                  hist_window=self.historial_ventana,
                                  hist_feature_size=5)
        self.target_network = QNetwork(estado_size, accion_size, 
                                       hist_window=self.historial_ventana,
                                       hist_feature_size=5)
        self.optimizer = optim.Adam(self.q_network.parameters(), lr=learning_rate)
        
        # Hiperparámetros AJUSTADOS para lotería realista
        self.gamma = 0.95
        self.epsilon = 0.8
        self.epsilon_min = 0.05
        self.epsilon_decay = 0.99
        self.batch_size = 64
        self.memory_size = 10000
        
        # Memoria de experiencias (PER)
        self.memory = PrioritizedReplayMemory(
            capacidad=self.memory_size, alpha=0.6, beta_inicial=0.4,
            beta_incremento=1e-3, epsilon=1e-5
        )
        
        # Contadores
        self.pasos_entrenamiento = 0
        self.episodios_entrenamiento = 0
        
        # Sincronizar redes objetivo
        self._sincronizar_redes()
    
    def _sincronizar_redes(self):
        """Sincroniza la red objetivo con la red principal."""
        self.target_network.load_state_dict(self.q_network.state_dict())
    
    def recordar(self, estado, accion, recompensa, siguiente_estado, terminado):
        """
        Almacena una experiencia en la memoria con prioridad máxima.
        
        Args:
            estado (np.ndarray): Estado actual
            accion (int): Acción tomada
            recompensa (float): Recompensa recibida
            siguiente_estado (np.ndarray): Estado siguiente
            terminado (bool): Si el episodio terminó
        Returns:
            None
        """
        self.memory.agregar((estado, accion, recompensa, siguiente_estado, terminado))
    
    def actuar(self, estado, entrenamiento=True):
        """
        Selecciona una acción usando epsilon-greedy.
        
        Args:
            estado (np.ndarray): Estado actual
            entrenamiento (bool): Si está en modo entrenamiento
        
        Returns:
            int: Acción seleccionada
        """
        if entrenamiento and np.random.random() <= self.epsilon:
            return np.random.randint(self.accion_size)
        
        with torch.no_grad():
            estado_tensor = torch.FloatTensor(estado).unsqueeze(0).to(device)
            q_values = self.q_network(estado_tensor)
            return q_values.argmax().item()
    
    def entrenar(self):
        """
        Entrena el agente con PER y objetivo Double DQN.
        
        Returns:
            float: Pérdida de entrenamiento
        """
        if len(self.memory) < self.batch_size:
            return 0.0
        
        # Muestrear batch priorizado
        transiciones, indices, pesos = self.memory.muestrear(self.batch_size)
        estados, acciones, recompensas, siguientes_estados, terminados = zip(*transiciones)
        
        estados = torch.FloatTensor(np.array(estados)).to(device)
        acciones = torch.LongTensor(acciones).to(device)
        recompensas = torch.FloatTensor(recompensas).to(device)
        siguientes_estados = torch.FloatTensor(np.array(siguientes_estados)).to(device)
        terminados = torch.BoolTensor(terminados).to(device)
        pesos_is = torch.FloatTensor(pesos).to(device)
        
        # Q-values actuales
        q_values_actuales = self.q_network(estados).gather(1, acciones.unsqueeze(1)).squeeze(1)
        
        # Double DQN: acciones siguientes del online, valor del target
        with torch.no_grad():
            acciones_siguientes = self.q_network(siguientes_estados).argmax(dim=1)
            q_siguientes = self.target_network(siguientes_estados).gather(
                1, acciones_siguientes.unsqueeze(1)
            ).squeeze(1)
            mascaras = (~terminados).float()
            q_objetivo = recompensas + (self.gamma * q_siguientes * mascaras)
        
        # Pérdida ponderada por IS
        td_errors = q_objetivo - q_values_actuales
        perdida = (pesos_is * td_errors.pow(2)).mean()
        
        # Optimización
        self.optimizer.zero_grad()
        perdida.backward()
        torch.nn.utils.clip_grad_norm_(self.q_network.parameters(), max_norm=1.0)
        self.optimizer.step()
        
        # Actualizar prioridades en PER
        nuevas_prioridades = td_errors.detach().abs().cpu().numpy() + 1e-5
        self.memory.actualizar_prioridades(indices, nuevas_prioridades)
        
        # Actualizar epsilon
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay
        
        self.pasos_entrenamiento += 1
        
        return float(perdida.item())
    
    def sincronizar_redes_objetivo(self):
        """Sincroniza la red objetivo cada cierto número de pasos."""
        if self.pasos_entrenamiento % 200 == 0:  # Sincronización menos frecuente
            self._sincronizar_redes()
            
            # Limpiar memoria GPU si es necesario
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    
    def guardar_modelo(self, ruta: str):
        """
        Guarda el modelo entrenado.
        
        Args:
            ruta (str): Ruta donde guardar el modelo
        """
        torch.save({
            'q_network_state_dict': self.q_network.state_dict(),
            'target_network_state_dict': self.target_network.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'epsilon': self.epsilon,
            'pasos_entrenamiento': self.pasos_entrenamiento,
            'configuracion': {
                'max_boletos_por_sorteo': self.max_boletos_por_sorteo,
                'num_digitos': self.num_digitos,
                'historial_ventana': self.historial_ventana
            }
        }, ruta)
        logging.info(f"Modelo guardado en: {ruta}")
    
    def cargar_modelo(self, ruta: str):
        """
        Carga un modelo pre-entrenado.
        
        Args:
            ruta (str): Ruta del modelo a cargar
        """
        if os.path.exists(ruta):
            checkpoint = torch.load(ruta)
            try:
                self.q_network.load_state_dict(checkpoint['q_network_state_dict'])
                self.target_network.load_state_dict(checkpoint['target_network_state_dict'])
            except Exception as e:
                logging.error(f"Error cargando pesos: {e}")
                raise
            self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            self.epsilon = checkpoint['epsilon']
            self.pasos_entrenamiento = checkpoint['pasos_entrenamiento']
            
            # Cargar configuración si está disponible
            if 'configuracion' in checkpoint:
                self.max_boletos_por_sorteo = checkpoint['configuracion'].get('max_boletos_por_sorteo', self.max_boletos_por_sorteo)
                self.num_digitos = checkpoint['configuracion'].get('num_digitos', self.num_digitos)
                prev_hist = self.historial_ventana
                self.historial_ventana = checkpoint['configuracion'].get('historial_ventana', self.historial_ventana)
                if prev_hist != self.historial_ventana:
                    logging.warning(
                        f"historial_ventana del checkpoint={self.historial_ventana} difiere del actual. "
                        f"Asegúrate de inicializar la red con el mismo tamaño de estado antes de cargar."
                    )
                logging.info(
                    f"Configuración cargada: {self.max_boletos_por_sorteo} boletos/sorteo, "
                    f"{self.num_digitos} dígitos, historial_ventana={self.historial_ventana}"
                )
            
            logging.info(f"Modelo cargado desde: {ruta}")
        else:
            logging.warning(f"No se encontró modelo en: {ruta}")


class NoisyLinear(nn.Module):
    """Capa lineal con ruido para exploración (NoisyNets)."""
    def __init__(self, in_features: int, out_features: int, sigma_init: float = 0.017):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight_mu = nn.Parameter(torch.empty(out_features, in_features))
        self.weight_sigma = nn.Parameter(torch.empty(out_features, in_features))
        self.register_buffer('weight_epsilon', torch.empty(out_features, in_features))
        self.bias_mu = nn.Parameter(torch.empty(out_features))
        self.bias_sigma = nn.Parameter(torch.empty(out_features))
        self.register_buffer('bias_epsilon', torch.empty(out_features))
        self.sigma_init = sigma_init
        self.reset_parameters()
        self.reset_noise()
    
    def reset_parameters(self):
        mu_range = 1 / np.sqrt(self.in_features)
        self.weight_mu.data.uniform_(-mu_range, mu_range)
        self.weight_sigma.data.fill_(self.sigma_init)
        self.bias_mu.data.uniform_(-mu_range, mu_range)
        self.bias_sigma.data.fill_(self.sigma_init)
    
    def reset_noise(self):
        self.weight_epsilon.normal_()
        self.bias_epsilon.normal_()
    
    def forward(self, x):
        if self.training:
            weight = self.weight_mu + self.weight_sigma * self.weight_epsilon
            bias = self.bias_mu + self.bias_sigma * self.bias_epsilon
        else:
            weight = self.weight_mu
            bias = self.bias_mu
        return F.linear(x, weight, bias)


class QNetwork(nn.Module):
    """
    Red neuronal Dueling para aproximar la función Q con soporte GRU y análisis de patrones.
    
    Propósito: Procesar estado base, características de patrones y una secuencia histórica
    para producir Q-values por acción con arquitectura Dueling.
    
    Args:
        estado_size (int): Tamaño del vector de estado plano
        accion_size (int): Número de acciones
        hist_window (int): Longitud de la ventana histórica (N)
        hist_feature_size (int): Dimensión de features por paso histórico
    """
    
    def __init__(self, estado_size: int, accion_size: int, 
                 hist_window: int = 0, hist_feature_size: int = 5):
        super(QNetwork, self).__init__()
        
        self.accion_size = accion_size
        self.hist_window = max(0, int(hist_window))
        self.hist_feature_size = int(hist_feature_size)
        self.use_gru = self.hist_window > 0
        
        # Procesamiento de estado base (primeras 7 features)
        self.base_fc1 = nn.Linear(7, 128)
        self.base_ln1 = nn.LayerNorm(128)
        self.base_fc2 = nn.Linear(128, 128)
        self.base_ln2 = nn.LayerNorm(128)
        self.dropout = nn.Dropout(0.2)
        
        # NUEVO: Procesamiento de características de patrones (10 features)
        self.patrones_fc1 = nn.Linear(10, 64)
        self.patrones_ln1 = nn.LayerNorm(64)
        self.patrones_fc2 = nn.Linear(64, 64)
        self.patrones_ln2 = nn.LayerNorm(64)
        
        # Procesamiento secuencial del historial
        gru_hidden = 64
        if self.use_gru:
            self.gru = nn.GRU(input_size=self.hist_feature_size, hidden_size=gru_hidden,
                              num_layers=1, batch_first=True)
        
        # Fusión y cabezas Dueling (actualizado para incluir patrones)
        fusion_dim = 128 + 64 + (gru_hidden if self.use_gru else 0)  # base + patrones + gru
        self.fuse_fc1 = nn.Linear(fusion_dim, 128)
        self.fuse_ln1 = nn.LayerNorm(128)
        self.fuse_fc2 = nn.Linear(128, 64)
        self.fuse_ln2 = nn.LayerNorm(64)
        
        # Dueling heads con NoisyLinear
        self.value_fc = NoisyLinear(64, 1)
        self.adv_fc = NoisyLinear(64, accion_size)
        
        self.to(device)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass de la red.
        
        Args:
            x (torch.Tensor): Batch de estados planos (B, estado_size)
        
        Returns:
            torch.Tensor: Q-values (B, accion_size)
        """
        # Separar base, patrones e historial del vector plano
        base = x[:, :7]  # Primeras 7 características
        patrones = x[:, 7:17]  # Siguientes 10 características de patrones
        hist_flat = x[:, 17:]  # Resto: historial
        
        # Base MLP
        h_base = F.relu(self.base_ln1(self.base_fc1(base)))
        h_base = self.dropout(h_base)
        h_base = F.relu(self.base_ln2(self.base_fc2(h_base)))
        h_base = self.dropout(h_base)
        
        # NUEVO: Procesamiento de patrones
        h_patrones = F.relu(self.patrones_ln1(self.patrones_fc1(patrones)))
        h_patrones = self.dropout(h_patrones)
        h_patrones = F.relu(self.patrones_ln2(self.patrones_fc2(h_patrones)))
        h_patrones = self.dropout(h_patrones)
        
        # Procesamiento del historial con GRU
        if self.use_gru and self.hist_window > 0:
            if hist_flat.numel() == 0:
                gru_out = torch.zeros((x.size(0), 64), device=x.device)
            else:
                bsz = x.size(0)
                seq_len = self.hist_window
                feat = self.hist_feature_size
                hist_seq = hist_flat.view(bsz, seq_len, feat)
                _, h_n = self.gru(hist_seq)
                gru_out = h_n[-1]
            # Fusionar base + patrones + gru
            fusion = torch.cat([h_base, h_patrones, gru_out], dim=1)
        else:
            # Fusionar solo base + patrones
            fusion = torch.cat([h_base, h_patrones], dim=1)
        
        # Procesamiento final y Dueling
        z = F.relu(self.fuse_ln1(self.fuse_fc1(fusion)))
        z = self.dropout(z)
        z = F.relu(self.fuse_ln2(self.fuse_fc2(z)))
        
        value = self.value_fc(z)
        adv = self.adv_fc(z)
        adv_norm = adv - adv.mean(dim=1, keepdim=True)
        q = value + adv_norm
        return q


class OptimizadorHiperparametros:
    """
    Optimizador automático de hiperparámetros para el sistema de RL.
    
    Propósito: Encontrar la mejor combinación de max_boletos_por_sorteo,
    num_digitos e historial_ventana mediante búsqueda en cuadrícula.
    """
    
    def __init__(self, archivo_datos: str = "data/datos_loteria_limpios.csv"):
        """
        Inicializa el optimizador.
        
        Args:
            archivo_datos (str): Ruta del archivo de datos históricos
        """
        self.archivo_datos = archivo_datos
        self.mejor_config = None
        self.mejor_score = float('-inf')
        self.resultados_busqueda = []
        
    def optimizar(self, episodios_entrenamiento: int = 20, episodios_validacion: int = 5):
        """
        Ejecuta la búsqueda de hiperparámetros óptimos.
        
        Args:
            episodios_entrenamiento (int): Episodios por configuración
            episodios_validacion (int): Episodios de validación por configuración
            
        Returns:
            Dict: Mejor configuración encontrada
        """
        print("🔍 INICIANDO OPTIMIZACIÓN AUTOMÁTICA DE HIPERPARÁMETROS")
        print("="*70)
        
        # Definir espacio de búsqueda
        configuraciones = []
        for max_boletos in [1, 2, 3]:
            for num_digitos in [1, 2, 3]:
                for hist_ventana in [1, 10, 20]:
                    # Filtrar configuraciones poco prácticas
                    if self._es_configuracion_valida(max_boletos, num_digitos, hist_ventana):
                        configuraciones.append({
                            'max_boletos_por_sorteo': max_boletos,
                            'num_digitos': num_digitos,
                            'historial_ventana': hist_ventana
                        })
        
        print(f"📊 Evaluando {len(configuraciones)} configuraciones...")
        print(f"🎯 {episodios_entrenamiento} episodios de entrenamiento por configuración")
        print(f"🔍 {episodios_validacion} episodios de validación por configuración")
        print("="*70)
        
        # Barra de progreso para todas las configuraciones
        from tqdm import tqdm
        pbar_configs = tqdm(configuraciones, desc="⚙️ Optimizando hiperparámetros", 
                           unit="config", ncols=100, colour="cyan")
        
        for i, config in enumerate(pbar_configs):
            try:
                # Actualizar descripción de la barra
                desc = f"Config {i+1}/{len(configuraciones)}: B={config['max_boletos_por_sorteo']}, D={config['num_digitos']}, H={config['historial_ventana']}"
                pbar_configs.set_description(desc)
                
                # Evaluar configuración
                score = self._evaluar_configuracion(config, episodios_entrenamiento, episodios_validacion)
                
                # Guardar resultado
                resultado = {
                    'configuracion': config.copy(),
                    'score': score,
                    'episodios_entrenamiento': episodios_entrenamiento,
                    'episodios_validacion': episodios_validacion
                }
                self.resultados_busqueda.append(resultado)
                
                # Actualizar mejor configuración
                if score > self.mejor_score:
                    self.mejor_score = score
                    self.mejor_config = config.copy()
                    print(f"\n🏆 NUEVA MEJOR CONFIGURACIÓN: {config}")
                    print(f"   Score: {score:.4f}")
                
                # Actualizar barra de progreso
                pbar_configs.set_postfix({
                    'Mejor Score': f"{self.mejor_score:.4f}",
                    'Actual': f"{score:.4f}"
                })
                
            except Exception as e:
                print(f"\n❌ Error en configuración {config}: {e}")
                resultado = {
                    'configuracion': config.copy(),
                    'score': float('-inf'),
                    'error': str(e)
                }
                self.resultados_busqueda.append(resultado)
        
        pbar_configs.close()
        
        # Mostrar resultados finales
        self._mostrar_resultados_finales()
        
        return self.mejor_config
    
    def _es_configuracion_valida(self, max_boletos: int, num_digitos: int, hist_ventana: int) -> bool:
        """
        Verifica si una configuración es válida y práctica.
        
        Args:
            max_boletos (int): Máximo boletos por sorteo
            num_digitos (int): Número de dígitos
            hist_ventana (int): Ventana histórica
            
        Returns:
            bool: True si la configuración es válida
        """
        # Evitar configuraciones extremas
        if max_boletos > 4:  # Demasiados boletos por sorteo
            return False
        
        if num_digitos > 5:  # Demasiados dígitos
            return False
        
        if hist_ventana > 20:  # Ventana histórica muy grande
            return False
        
        # Evitar configuraciones que generen demasiadas acciones
        num_acciones = (10 ** num_digitos) + 1
        if num_acciones > 100000:  # Demasiadas acciones
            return False
        
        return True
    
    def _evaluar_configuracion(self, config: Dict, episodios_train: int, episodios_val: int) -> float:
        """
        Evalúa una configuración específica.
        
        Args:
            config (Dict): Configuración a evaluar
            episodios_train (int): Episodios de entrenamiento
            episodios_val (int): Episodios de validación
            
        Returns:
            float: Score de la configuración
        """
        try:
            # Crear sistema con la configuración
            sistema = SistemaRLLoteria(
                archivo_datos=self.archivo_datos,
                max_boletos_por_sorteo=config['max_boletos_por_sorteo'],
                num_digitos=config['num_digitos'],
                historial_ventana=config['historial_ventana']
            )
            
            # Preparar datos
            if not sistema.cargar_y_preparar_datos():
                return float('-inf')
            
            # Inicializar agente
            sistema.inicializar_agente()
            
            # Entrenar agente
            sistema.entrenar_agente(episodios=episodios_train, episodios_por_epoch=episodios_val)
            
            # Evaluar en conjunto de validación
            resultados_val, stats_val = sistema.evaluar_agente(n_episodios=episodios_val)
            
            # Calcular score compuesto
            roi_promedio = stats_val['roi_promedio']
            prob_ganancia = stats_val['probabilidad_ganancia']
            capital_promedio = stats_val['capital_promedio']
            
            # Score ponderado: ROI + probabilidad de ganancia + capital final
            score = (roi_promedio * 0.5) + (prob_ganancia * 0.3) + (capital_promedio / 1000.0 * 0.2)
            
            # Penalizar configuraciones complejas
            complejidad_penalty = 0.0
            if config['num_digitos'] > 3:
                complejidad_penalty += 0.1
            if config['historial_ventana'] > 10:
                complejidad_penalty += 0.05
            if config['max_boletos_por_sorteo'] > 2:
                complejidad_penalty += 0.05
            
            score -= complejidad_penalty
            
            return score
            
        except Exception as e:
            logging.error(f"Error evaluando configuración {config}: {e}")
            return float('-inf')
    
    def _mostrar_resultados_finales(self):
        """Muestra los resultados finales de la optimización."""
        print("\n" + "="*70)
        print("🏆 RESULTADOS FINALES DE LA OPTIMIZACIÓN")
        print("="*70)
        
        if self.mejor_config:
            print(f"🥇 MEJOR CONFIGURACIÓN:")
            print(f"   - Máximo boletos por sorteo: {self.mejor_config['max_boletos_por_sorteo']}")
            print(f"   - Número de dígitos: {self.mejor_config['num_digitos']}")
            print(f"   - Historial ventana: {self.mejor_config['historial_ventana']}")
            print(f"   - Score: {self.mejor_score:.4f}")
        
        # Mostrar top 5 configuraciones
        print(f"\n📊 TOP 5 CONFIGURACIONES:")
        resultados_ordenados = sorted(self.resultados_busqueda, key=lambda x: x['score'], reverse=True)
        
        for i, resultado in enumerate(resultados_ordenados[:5]):
            config = resultado['configuracion']
            score = resultado['score']
            print(f"   {i+1}. B={config['max_boletos_por_sorteo']}, D={config['num_digitos']}, H={config['historial_ventana']} → Score: {score:.4f}")
        
        # Guardar resultados
        self._guardar_resultados()
    
    def _guardar_resultados(self):
        """Guarda los resultados de la optimización."""
        try:
            resultados_archivo = {
                'fecha_optimizacion': datetime.now().isoformat(),
                'mejor_configuracion': self.mejor_config,
                'mejor_score': self.mejor_score,
                'todas_configuraciones': self.resultados_busqueda
            }
            
            ruta_resultados = os.path.join('data', 'optimizacion_hiperparametros.json')
            with open(ruta_resultados, 'w', encoding='utf-8') as f:
                json.dump(resultados_archivo, f, ensure_ascii=False, indent=2, default=str)
            
            print(f"\n💾 Resultados guardados en: {ruta_resultados}")
            
        except Exception as e:
            print(f"\n❌ Error guardando resultados: {e}")


class SistemaRLLoteria:
    """
    Sistema principal de Reinforcement Learning para lotería.
    
    Propósito: Coordinar el entrenamiento, validación y testing del agente
    de RL para optimizar estrategias de selección de números de lotería.
    """
    
    def __init__(self, archivo_datos: str = "data/datos_loteria_limpios.csv", 
                 max_boletos_por_sorteo: int = 3, num_digitos: int = 1,
                 historial_ventana: int = 10):
        """
        Inicializa el sistema de RL.
        
        Args:
            archivo_datos (str): Ruta del archivo de datos históricos
            max_boletos_por_sorteo (int): Máximo número de boletos por sorteo
            num_digitos (int): Número de últimos dígitos a considerar (1-5)
            historial_ventana (int): N sorteos previos a incluir en el estado
        """
        self.archivo_datos = archivo_datos
        self.max_boletos_por_sorteo = max_boletos_por_sorteo
        self.num_digitos = num_digitos
        self.historial_ventana = max(0, int(historial_ventana))
        self.datos_completos = None
        self.datos_train = None
        self.datos_val = None
        self.datos_test = None
        
        self.entorno_train = None
        self.entorno_val = None
        self.entorno_test = None
        
        self.agente = None
        self.historial_entrenamiento = []
        self.historial_validacion = []
        self.historial_testing = []
        
        self.scaler = StandardScaler()
        
    def cargar_y_preparar_datos(self):
        """
        Carga y prepara los datos para entrenamiento, validación y testing.
        
        Returns:
            bool: True si se prepararon correctamente, False en caso contrario
        """
        try:
            logging.info("Cargando y preparando datos...")
            
            # Cargar datos
            self.datos_completos = pd.read_csv(self.archivo_datos, encoding='utf-8')
            
            # Convertir columna de fecha
            if 'fecha' in self.datos_completos.columns:
                self.datos_completos['fecha'] = pd.to_datetime(self.datos_completos['fecha'])
            
            # Verificar columnas necesarias
            columnas_requeridas = ['fecha', 'primer_premio_normalizado', 'segundo_premio_normalizado']
            columnas_faltantes = [col for col in columnas_requeridas if col not in self.datos_completos.columns]
            
            if columnas_faltantes:
                logging.error(f"Columnas faltantes: {columnas_faltantes}")
                return False
            
            # Limpiar datos
            self.datos_completos = self.datos_completos.dropna(subset=columnas_requeridas)
            
            # Ordenar por fecha
            self.datos_completos = self.datos_completos.sort_values('fecha').reset_index(drop=True)
            
            logging.info(f"Datos cargados: {len(self.datos_completos)} registros")
            logging.info(f"Máximo boletos por sorteo: {self.max_boletos_por_sorteo}")
            
            # Separar datos en train/val/test (70/15/15)
            self._separar_datos()
            
            # Crear entornos
            self._crear_entornos()
            
            return True
            
        except Exception as e:
            logging.error(f"Error preparando datos: {e}")
            return False
    
    def _separar_datos(self):
        """Separa los datos en conjuntos de train, validación y test."""
        # Primera separación: train (70%) y temp (30%)
        train_size = int(0.7 * len(self.datos_completos))
        self.datos_train = self.datos_completos.iloc[:train_size].copy()
        datos_temp = self.datos_completos.iloc[train_size:].copy()
        
        # Segunda separación: val (15%) y test (15%)
        val_size = int(0.5 * len(datos_temp))
        self.datos_val = datos_temp.iloc[:val_size].copy()
        self.datos_test = datos_temp.iloc[val_size:].copy()
        
        logging.info(f"Datos separados - Train: {len(self.datos_train)}, Val: {len(self.datos_val)}, Test: {len(self.datos_test)}")
    
    def _crear_entornos(self):
        """Crea los entornos de gymnasium para cada conjunto de datos."""
        self.entorno_train = LoteriaEnvironment(self.datos_train, 
                                              max_boletos_por_sorteo=self.max_boletos_por_sorteo,
                                              num_digitos=self.num_digitos,
                                              historial_ventana=self.historial_ventana)
        self.entorno_val = LoteriaEnvironment(self.datos_val, 
                                            max_boletos_por_sorteo=self.max_boletos_por_sorteo,
                                            num_digitos=self.num_digitos,
                                            historial_ventana=self.historial_ventana)
        self.entorno_test = LoteriaEnvironment(self.datos_test, 
                                             max_boletos_por_sorteo=self.max_boletos_por_sorteo,
                                             num_digitos=self.num_digitos,
                                             historial_ventana=self.historial_ventana)
        
        logging.info(f"Entornos creados para train, validación y test (max {self.max_boletos_por_sorteo} boletos/sorteo, {self.num_digitos} dígitos)")
    
    def inicializar_agente(self):
        """Inicializa el agente DQN."""
        # Tamaño del estado dinámico: 7 + historial_ventana*5
        estado_size = int(self.entorno_train.observation_space.shape[0])
        accion_size = (10 ** self.num_digitos) + 1  # [0=no_comprar, 1-N=comprar_terminaciones]
        
        self.agente = DQNAgent(estado_size, accion_size, 
                              max_boletos_por_sorteo=self.max_boletos_por_sorteo,
                              num_digitos=self.num_digitos,
                              historial_ventana=self.historial_ventana)
        logging.info(f"Agente DQN inicializado - {accion_size} acciones ({self.num_digitos} dígitos, estado={estado_size})")
    
    def entrenar_agente(self, episodios: int = 100, episodios_por_epoch: int = 10):
        """
        Entrena el agente DQN.
        
        Args:
            episodios (int): Número total de episodios de entrenamiento
            episodios_por_epoch (int): Episodios por epoch de validación
        """
        if self.agente is None:
            logging.error("Agente no inicializado")
            return
        
        logging.info(f"Iniciando entrenamiento: {episodios} episodios")
        logging.info(f"Configuración: {self.max_boletos_por_sorteo} boletos máx/sorteo, 3€/boleto")
        
        # Barra de progreso principal para episodios
        pbar_episodios = tqdm(range(episodios), desc="🎯 Entrenando Agente DQN", 
                              unit="episodio", ncols=100, colour="green")
        
        for episodio in pbar_episodios:
            # Entrenar en entorno de train
            estado = self.entorno_train.reset()[0]
            recompensa_total = 0
            pasos = 0
            perdida_episodio = 0.0
            
            # Barra de progreso para pasos del episodio
            with tqdm(desc=f"📊 Episodio {episodio + 1}", unit="paso", 
                     leave=False, ncols=80, colour="blue") as pbar_pasos:
                
                while not self.entorno_train.episodio_terminado:
                    # Seleccionar acción
                    accion = self.agente.actuar(estado, entrenamiento=True)
                    
                    # Ejecutar acción
                    siguiente_estado, recompensa, terminado, _, _ = self.entorno_train.step(accion)
                    
                    # Recordar experiencia
                    self.agente.recordar(estado, accion, recompensa, siguiente_estado, terminado)
                    
                    # Entrenar agente
                    perdida = self.agente.entrenar()
                    if perdida > 0:
                        perdida_episodio += perdida
                    
                    # Actualizar estado
                    estado = siguiente_estado
                    recompensa_total += recompensa
                    pasos += 1
                    
                    # Sincronizar redes objetivo
                    self.agente.sincronizar_redes_objetivo()
                    
                    # Actualizar barra de progreso de pasos
                    pbar_pasos.set_postfix({
                        'Capital': f"{self.entorno_train.capital_actual:.0f}€",
                        'Recompensa': f"{recompensa_total:.1f}",
                        'Pérdida': f"{perdida:.4f}" if perdida > 0 else "0.0000"
                    })
                    pbar_pasos.update(1)
            
            # Estadísticas del episodio
            stats_episodio = self.entorno_train.obtener_estadisticas_episodio()
            stats_episodio['episodio'] = episodio + 1
            stats_episodio['recompensa_total'] = recompensa_total
            stats_episodio['perdida'] = perdida_episodio / max(pasos, 1)
            
            self.historial_entrenamiento.append(stats_episodio)
            
            # Validación periódica
            if (episodio + 1) % episodios_por_epoch == 0:
                self._validar_agente(episodio + 1)
            
            # Actualizar barra de progreso principal
            pbar_episodios.set_postfix({
                'ROI': f"{stats_episodio['roi']:.2%}",
                'Capital': f"{stats_episodio['capital_final']:.0f}€",
                'Recompensa': f"{recompensa_total:.1f}",
                'Pérdida': f"{stats_episodio['perdida']:.4f}",
                'ε': f"{self.agente.epsilon:.3f}"
            })
            
            # Logging cada 10 episodios
            if (episodio + 1) % 10 == 0:
                # Mostrar estadísticas de memoria GPU si está disponible
                memoria_info = ""
                if torch.cuda.is_available():
                    memoria_allocada = torch.cuda.memory_allocated(0) / 1024**2
                    memoria_reservada = torch.cuda.memory_reserved(0) / 1024**2
                    memoria_info = f" - GPU: {memoria_allocada:.1f}MB/{memoria_reservada:.1f}MB"
                
                logging.info(f"Episodio {episodio + 1}/{episodios} - ROI: {stats_episodio['roi']:.2%} - Recompensa: {recompensa_total:.2f} - Pérdida: {stats_episodio['perdida']:.4f}{memoria_info}")
        
        pbar_episodios.close()
        
        # Limpiar memoria GPU al final del entrenamiento
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            logging.info("Memoria GPU limpiada")
        
        logging.info("Entrenamiento completado")
    
    def _validar_agente(self, episodio_entrenamiento: int):
        """
        Valida el agente en el conjunto de validación.
        
        Args:
            episodio_entrenamiento (int): Número del episodio de entrenamiento
        """
        if self.agente is None:
            return
        
        logging.info(f"Validando agente en episodio {episodio_entrenamiento}")
        
        # Ejecutar episodio de validación
        estado = self.entorno_val.reset()[0]
        recompensa_total = 0
        pasos = 0
        
        # Barra de progreso para validación
        with tqdm(desc="🔍 Validando", unit="paso", leave=False, ncols=80, colour="yellow") as pbar_val:
            while not self.entorno_val.episodio_terminado:
                # Seleccionar acción (sin exploración)
                accion = self.agente.actuar(estado, entrenamiento=False)
                
                # Ejecutar acción
                siguiente_estado, recompensa, terminado, _, _ = self.entorno_val.step(accion)
                
                estado = siguiente_estado
                recompensa_total += recompensa
                pasos += 1
                
                # Actualizar barra de progreso
                pbar_val.set_postfix({
                    'Capital': f"{self.entorno_val.capital_actual:.0f}€",
                    'Recompensa': f"{recompensa_total:.1f}"
                })
                pbar_val.update(1)
        
        # Estadísticas de validación
        stats_val = self.entorno_val.obtener_estadisticas_episodio()
        stats_val['episodio_entrenamiento'] = episodio_entrenamiento
        stats_val['recompensa_total'] = recompensa_total
        
        self.historial_validacion.append(stats_val)
        
        logging.info(f"Validación - ROI: {stats_val['roi']:.2%} - Recompensa: {recompensa_total:.2f}")
    
    def evaluar_agente(self, n_episodios: int = 10):
        """
        Evalúa el agente en el conjunto de test.
        
        Args:
            n_episodios (int): Número de episodios de evaluación
        """
        if self.agente is None:
            logging.error("Agente no inicializado")
            return
        
        logging.info(f"Evaluando agente en conjunto de test: {n_episodios} episodios")
        
        resultados_test = []
        
        # Barra de progreso para evaluación
        pbar_eval = tqdm(range(n_episodios), desc="📊 Evaluando Agente", 
                         unit="episodio", ncols=100, colour="magenta")
        
        for episodio in pbar_eval:
            # Ejecutar episodio de test
            estado = self.entorno_test.reset()[0]
            recompensa_total = 0
            pasos = 0
            
            # Barra de progreso para pasos del episodio de test
            with tqdm(desc=f"🧪 Test {episodio + 1}", unit="paso", 
                     leave=False, ncols=80, colour="cyan") as pbar_test:
                
                while not self.entorno_test.episodio_terminado:
                    # Seleccionar acción (sin exploración)
                    accion = self.agente.actuar(estado, entrenamiento=False)
                    
                    # Ejecutar acción
                    siguiente_estado, recompensa, terminado, _, _ = self.entorno_test.step(accion)
                    
                    estado = siguiente_estado
                    recompensa_total += recompensa
                    pasos += 1
                    
                    # Actualizar barra de progreso de test
                    pbar_test.set_postfix({
                        'Capital': f"{self.entorno_test.capital_actual:.0f}€",
                        'Recompensa': f"{recompensa_total:.1f}"
                    })
                    pbar_test.update(1)
            
            # Estadísticas del episodio de test
            stats_test = self.entorno_test.obtener_estadisticas_episodio()
            stats_test['episodio'] = episodio + 1
            stats_test['recompensa_total'] = recompensa_total
            
            resultados_test.append(stats_test)
            self.historial_testing.append(stats_test)
            
            # Actualizar barra de progreso principal de evaluación
            pbar_eval.set_postfix({
                'ROI': f"{stats_test['roi']:.2%}",
                'Capital': f"{stats_test['capital_final']:.0f}€",
                'Recompensa': f"{recompensa_total:.1f}"
            })
        
        pbar_eval.close()
        
        # Calcular estadísticas agregadas
        rois = [r['roi'] for r in resultados_test]
        capitales_finales = [r['capital_final'] for r in resultados_test]
        recompensas = [r['recompensa_total'] for r in resultados_test]
        
        estadisticas_agregadas = {
            'n_episodios': n_episodios,
            'roi_promedio': np.mean(rois),
            'roi_mediana': np.median(rois),
            'roi_std': np.std(rois),
            'roi_min': np.min(rois),
            'roi_max': np.max(rois),
            'capital_promedio': np.mean(capitales_finales),
            'recompensa_promedio': np.mean(recompensas),
            'probabilidad_ganancia': sum(1 for r in rois if r > 0) / len(rois)
        }
        
        logging.info(f"Evaluación completada - ROI promedio: {estadisticas_agregadas['roi_promedio']:.2%}")
        
        return resultados_test, estadisticas_agregadas
    
    def generar_graficas_entrenamiento(self):
        """Genera gráficas del proceso de entrenamiento."""
        if not self.historial_entrenamiento:
            logging.warning("No hay historial de entrenamiento para graficar")
            return
        
        # Crear figura con subplots
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle('Proceso de Entrenamiento - Agente DQN', fontsize=16)
        
        # 1. ROI por episodio
        episodios = [h['episodio'] for h in self.historial_entrenamiento]
        rois = [h['roi'] for h in self.historial_entrenamiento]
        
        axes[0,0].plot(episodios, rois, 'b-', alpha=0.7)
        axes[0,0].set_title('ROI por Episodio de Entrenamiento')
        axes[0,0].set_xlabel('Episodio')
        axes[0,0].set_ylabel('ROI')
        axes[0,0].grid(True, alpha=0.3)
        
        # 2. Recompensa por episodio
        recompensas = [h['recompensa_total'] for h in self.historial_entrenamiento]
        axes[0,1].plot(episodios, recompensas, 'g-', alpha=0.7)
        axes[0,1].set_title('Recompensa Total por Episodio')
        axes[0,1].set_xlabel('Episodio')
        axes[0,1].set_ylabel('Recompensa')
        axes[0,1].grid(True, alpha=0.3)
        
        # 3. Capital final por episodio
        capitales = [h['capital_final'] for h in self.historial_entrenamiento]
        axes[1,0].plot(episodios, capitales, 'r-', alpha=0.7)
        axes[1,0].set_title('Capital Final por Episodio')
        axes[1,0].set_xlabel('Episodio')
        axes[1,0].set_ylabel('Capital (€)')
        axes[1,0].grid(True, alpha=0.3)
        
        # 4. Comparación Train vs Val
        if self.historial_validacion:
            episodios_val = [h['episodio_entrenamiento'] for h in self.historial_validacion]
            rois_val = [h['roi'] for h in self.historial_validacion]
            
            axes[1,1].plot(episodios_val, rois_val, 'orange', label='Validación', alpha=0.7)
            axes[1,1].plot(episodios, rois, 'b-', label='Entrenamiento', alpha=0.7)
            axes[1,1].set_title('ROI: Entrenamiento vs Validación')
            axes[1,1].set_xlabel('Episodio de Entrenamiento')
            axes[1,1].set_ylabel('ROI')
            axes[1,1].legend()
            axes[1,1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        ruta_completa = os.path.join('data', 'entrenamiento_rl_loteria.png')
        plt.savefig(ruta_completa, dpi=300, bbox_inches='tight')
        plt.close()
        
        logging.info("Gráficas de entrenamiento generadas")
    
    def generar_reporte_final(self):
        """
        Genera un reporte completo del sistema de RL.
        
        Returns:
            Dict: Reporte del análisis
        """
        try:
            logging.info("Generando reporte final del sistema de RL...")
            
            # Crear reporte estructurado
            reporte = {
                'fecha_analisis': datetime.now().isoformat(),
                'archivo_analizado': self.archivo_datos,
                'configuracion_sistema': {
                    'costo_boleto': 3.0,
                    'capital_inicial': 1000.0,
                    'premios': {
                        'primer_premio': 30000.0,
                        'segundo_premio': 6000.0,
                        'reintegro': 1.0
                    }
                },
                'separacion_datos': {
                    'train': len(self.datos_train) if self.datos_train is not None else 0,
                    'validacion': len(self.datos_val) if self.datos_val is not None else 0,
                    'test': len(self.datos_test) if self.datos_test is not None else 0
                },
                'resumen_entrenamiento': {
                    'episodios_entrenamiento': len(self.historial_entrenamiento),
                    'episodios_validacion': len(self.historial_validacion),
                    'episodios_test': len(self.historial_testing)
                },
                'metricas_finales': {}
            }
            
            # Agregar métricas de entrenamiento
            if self.historial_entrenamiento:
                rois_train = [h['roi'] for h in self.historial_entrenamiento]
                reporte['resumen_entrenamiento']['roi_promedio_train'] = np.mean(rois_train)
                reporte['resumen_entrenamiento']['roi_mejor_train'] = np.max(rois_train)
            
            # Agregar métricas de validación
            if self.historial_validacion:
                rois_val = [h['roi'] for h in self.historial_validacion]
                reporte['resumen_entrenamiento']['roi_promedio_val'] = np.mean(rois_val)
                reporte['resumen_entrenamiento']['roi_mejor_val'] = np.max(rois_val)
            
            # Agregar métricas de test
            if self.historial_testing:
                rois_test = [h['roi'] for h in self.historial_testing]
                reporte['metricas_finales']['roi_promedio_test'] = np.mean(rois_test)
                reporte['metricas_finales']['roi_mediana_test'] = np.median(rois_test)
                reporte['metricas_finales']['roi_std_test'] = np.std(rois_test)
                reporte['metricas_finales']['probabilidad_ganancia'] = sum(1 for r in rois_test if r > 0) / len(rois_test)
            
            # Guardar reporte
            ruta_completa = os.path.join('data', 'reporte_rl_loteria.json')
            with open(ruta_completa, 'w', encoding='utf-8') as f:
                json.dump(reporte, f, ensure_ascii=False, indent=2, default=str)
            
            logging.info("Reporte final del sistema de RL generado")
            return reporte
            
        except Exception as e:
            logging.error(f"Error generando reporte: {e}")
            return None
    
    def ejecutar_analisis_completo(self, episodios_entrenamiento: int = 100):
        """
        Ejecuta el análisis completo del sistema de RL.
        
        Args:
            episodios_entrenamiento (int): Número de episodios de entrenamiento
            
        Returns:
            bool: True si se completó exitosamente
        """
        logging.info("Iniciando análisis completo del sistema de RL")
        
        # Barra de progreso general del análisis
        with tqdm(total=7, desc="🚀 Análisis Completo RL", unit="paso", ncols=100, colour="red") as pbar_general:
            
            # 1. Preparar datos
            pbar_general.set_description("📊 Preparando datos...")
            if not self.cargar_y_preparar_datos():
                return False
            pbar_general.update(1)
            
            # 2. Inicializar agente
            pbar_general.set_description("🧠 Inicializando agente DQN...")
            self.inicializar_agente()
            pbar_general.update(1)
            
            # 3. Entrenar agente
            pbar_general.set_description("🎯 Entrenando agente...")
            self.entrenar_agente(episodios=episodios_entrenamiento, episodios_por_epoch=episodios_entrenamiento // 10) # Ajustar para que valide cada 10 episodios
            pbar_general.update(1)
            
            # 4. Evaluar agente
            pbar_general.set_description("📊 Evaluando agente...")
            resultados_test, estadisticas_test = self.evaluar_agente()
            pbar_general.update(1)
            
            # 5. Generar gráficas
            pbar_general.set_description("📈 Generando gráficas...")
            self.generar_graficas_entrenamiento()
            pbar_general.update(1)
            
            # 6. Generar reporte
            pbar_general.set_description("📝 Generando reporte...")
            reporte = self.generar_reporte_final()
            pbar_general.update(1)
            
            # 7. Guardar modelo
            pbar_general.set_description("💾 Guardando modelo...")
            if self.agente:
                ruta_modelo = os.path.join('data', 'modelo_rl_loteria.pth')
                self.agente.guardar_modelo(ruta_modelo)
            pbar_general.update(1)
        
        logging.info("Análisis completo del sistema de RL finalizado")
        return reporte is not None
    
    def mostrar_estrategias_seleccion(self):
        """
        Muestra las estrategias de selección de números que está usando el agente.
        
        Returns:
            Dict: Resumen de las estrategias utilizadas
        """
        if not self.historial_decisiones:
            return {"mensaje": "No hay decisiones registradas"}
        
        # Analizar las decisiones tomadas
        decisiones_por_terminacion = {}
        numeros_seleccionados = []
        
        for decision in self.historial_decisiones:
            if decision['comprar'] and decision['numero_comprado'] is not None:
                terminacion = decision['numero_comprado']
                if terminacion not in decisiones_por_terminacion:
                    decisiones_por_terminacion[terminacion] = {
                        'veces_comprado': 0,
                        'ganancias': 0.0,
                        'roi': 0.0
                    }
                
                decisiones_por_terminacion[terminacion]['veces_comprado'] += 1
                decisiones_por_terminacion[terminacion]['ganancias'] += decision['ganancia_sorteo']
                
                # Calcular ROI para esta terminación
                gastos_terminacion = decisiones_por_terminacion[terminacion]['veces_comprado'] * self.costo_boleto
                if gastos_terminacion > 0:
                    decisiones_por_terminacion[terminacion]['roi'] = (
                        decisiones_por_terminacion[terminacion]['ganancias'] - gastos_terminacion
                    ) / gastos_terminacion
                
                # Guardar el número completo comprado
                numero_completo = self._generar_numero_completo(terminacion, decision['primer_premio'])
                numeros_seleccionados.append({
                    'terminacion': terminacion,
                    'numero_completo': numero_completo,
                    'ganancia': decision['ganancia_sorteo'],
                    'paso': decision['paso']
                })
        
        # Ordenar por ROI
        terminaciones_ordenadas = sorted(
            decisiones_por_terminacion.items(),
            key=lambda x: x[1]['roi'],
            reverse=True
        )
        
        # Crear resumen
        resumen = {
            'total_decisiones': len(self.historial_decisiones),
            'decisiones_comprar': sum(1 for d in self.historial_decisiones if d['comprar']),
            'decisiones_no_comprar': sum(1 for d in self.historial_decisiones if not d['comprar']),
            'terminaciones_compradas': list(decisiones_por_terminacion.keys()),
            'mejores_terminaciones': [],
            'numeros_seleccionados': numeros_seleccionados[:10],  # Solo los primeros 10
            'estrategias_utilizadas': {
                'analisis_patrones': True,
                'evitacion_premios_recientes': True,
                'seleccion_inteligente_digitos': True
            }
        }
        
        # Agregar mejores terminaciones
        for terminacion, stats in terminaciones_ordenadas[:5]:
            resumen['mejores_terminaciones'].append({
                'terminacion': terminacion,
                'veces_comprado': stats['veces_comprado'],
                'ganancias': stats['ganancias'],
                'roi': stats['roi']
            })
        
        return resumen


def main():
    """Función principal para ejecutar el sistema de RL."""
    print("SISTEMA DE REINFORCEMENT LEARNING PARA LOTERÍA")
    print("="*60)
    print("🎯 Agente DQN que aprende estrategias de selección de números")
    print("🧠 ANALIZA PATRONES HISTÓRICOS para elegir números inteligentemente")
    print("💰 Costo por boleto: 3€")
    print("🏆 Premios: 1º=30,000€, 2º=6,000€")
    print("💰 Terminaciones: 1 dígito=3€, 2 dígitos=15€, 3 dígitos=150€, 4 dígitos=1,500€")
    print("📊 Máximo boletos por sorteo: 3")
    print("="*60)
    print("🔍 NO SOLO DECIDE COMPRAR O NO:")
    print("   → ANALIZA terminaciones recientes")
    print("   → EVITA números de premios anteriores")
    print("   → SELECCIONA dígitos complementarios")
    print("   → IDENTIFICA patrones y secuencias")
    print("="*60)
    
    # Mostrar información del dispositivo
    if torch.cuda.is_available():
        print(f"🚀 Usando GPU: {torch.cuda.get_device_name(0)}")
        print(f"💾 Memoria GPU: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
        print(f"🔥 CUDA disponible: {torch.version.cuda}")
    else:
        print("💻 Usando CPU")
    print("="*60)
    
    # Preguntar al usuario qué quiere hacer
    print("¿Qué quieres hacer?")
    print("1. 🚀 Optimización automática de hiperparámetros")
    print("2. 🎯 Entrenamiento con configuración manual")
    
    try:
        opcion = input("Selecciona (1 o 2): ").strip()
    except:
        opcion = "2"  # Por defecto entrenamiento manual
    
    if opcion == "1":
        # OPTIMIZACIÓN AUTOMÁTICA
        print("\n🔍 INICIANDO OPTIMIZACIÓN AUTOMÁTICA")
        print("="*60)
        
        # Configuración de la optimización
        episodios_por_config = 5  # Episodios de entrenamiento por configuración
        episodios_validacion = 5   # Episodios de validación por configuración
        
        print(f"⚙️  Configuración de optimización:")
        print(f"   - Episodios por configuración: {episodios_por_config}")
        print(f"   - Episodios de validación: {episodios_validacion}")
        print(f"   - Espacio de búsqueda: max_boletos [1-4], num_digitos [1-5], historial [1-20]")
        print("="*60)
        
        # Crear optimizador y ejecutar
        optimizador = OptimizadorHiperparametros()
        mejor_config = optimizador.optimizar(
            episodios_entrenamiento=episodios_por_config,
            episodios_validacion=episodios_validacion
        )
        
        if mejor_config:
            print(f"\n✅ Optimización completada!")
            print(f"🏆 Mejor configuración encontrada: {mejor_config}")
            
            # Preguntar si quiere entrenar con la mejor configuración
            try:
                entrenar_con_mejor = input("\n¿Quieres entrenar un modelo completo con la mejor configuración? (s/n): ").strip().lower()
                if entrenar_con_mejor in ['s', 'si', 'sí', 'y', 'yes']:
                    print(f"\n🎯 Entrenando modelo completo con configuración optimizada...")
                    sistema_rl = SistemaRLLoteria(
                        max_boletos_por_sorteo=mejor_config['max_boletos_por_sorteo'],
                        num_digitos=mejor_config['num_digitos'],
                        historial_ventana=mejor_config['historial_ventana']
                    )
                    sistema_rl.ejecutar_analisis_completo(episodios_entrenamiento=100)
            except:
                pass
        
    else:
        # ENTRENAMIENTO MANUAL
        print("\n🎯 ENTRENAMIENTO MANUAL")
        print("="*60)
        
        # Configuración del sistema
        max_boletos_por_sorteo = 1  # Configurable
        num_digitos = 1  # Configurable: 1=último dígito, 2=últimos 2 dígitos, etc.
        episodios_entrenamiento = 50  # Reducido para pruebas
        historial_ventana = 5  # Número de sorteos previos en el estado
        
        print(f"⚙️  Configuración:")
        print(f"   - Máximo boletos por sorteo: {max_boletos_por_sorteo}")
        print(f"   - Número de dígitos: {num_digitos} ({10**num_digitos} terminaciones posibles)")
        print(f"   - Episodios de entrenamiento: {episodios_entrenamiento}")
        print(f"   - Capital inicial: 1000€")
        print(f"   - Historial ventana: {historial_ventana} sorteos")
        print("="*60)
        
        # Inicializar sistema
        sistema_rl = SistemaRLLoteria(max_boletos_por_sorteo=max_boletos_por_sorteo, 
                                      num_digitos=num_digitos,
                                      historial_ventana=historial_ventana)
        
        # Ejecutar análisis completo
        if sistema_rl.ejecutar_analisis_completo(episodios_entrenamiento=episodios_entrenamiento):
            print("\n✅ Sistema de RL completado exitosamente!")
            print("\n📊 Archivos generados en carpeta 'data':")
            print("- entrenamiento_rl_loteria.png (Gráficas de entrenamiento)")
            print("- modelo_rl_loteria.pth (Modelo entrenado)")
            print("- reporte_rl_loteria.json (Reporte completo)")
            print("- rl_loteria.log (Log de ejecución)")
            
            # Mostrar resumen de resultados
            if sistema_rl.historial_testing:
                rois_test = [h['roi'] for h in sistema_rl.historial_testing]
                capitales_finales = [h['capital_final'] for h in sistema_rl.historial_testing]
                gastos_totales = [h['gastos_totales'] for h in sistema_rl.historial_testing]
                
                print(f"\n🎯 RESULTADOS FINALES (Test):")
                print(f"ROI promedio: {np.mean(rois_test):.2%}")
                print(f"ROI mediana: {np.median(rois_test):.2%}")
                print(f"Capital final promedio: {np.mean(capitales_finales):.0f}€")
                print(f"Gastos totales promedio: {np.mean(gastos_totales):.0f}€")
                print(f"Probabilidad de ganancia: {sum(1 for r in rois_test if r > 0) / len(rois_test):.2%}")
                
                # Mostrar ejemplo de números comprados del último episodio de test
                if sistema_rl.historial_testing:
                    ultimo_episodio = sistema_rl.historial_testing[-1]
                    print(f"\n📝 Resumen del último episodio de test:")
                    print(f"   Capital final: {ultimo_episodio['capital_final']:.0f}€")
                    print(f"   Ganancias totales: {ultimo_episodio['ganancias_totales']:.0f}€")
                    print(f"   Gastos totales: {ultimo_episodio['gastos_totales']:.0f}€")
                    print(f"   Números comprados: {ultimo_episodio['numeros_comprados']}")
                    print(f"   Pasos del episodio: {ultimo_episodio['pasos_episodio']}")
            
            # NUEVO: Mostrar estrategias de selección de números
            print(f"\n🧠 ESTRATEGIAS DE SELECCIÓN DE NÚMEROS:")
            print("="*60)
            
            # Obtener estrategias del entorno de test (último episodio)
            if sistema_rl.entorno_test:
                estrategias = sistema_rl.entorno_test.mostrar_estrategias_seleccion()
                
                if 'mensaje' not in estrategias:
                    print(f"📊 Total decisiones: {estrategias['total_decisiones']}")
                    print(f"✅ Decisiones de compra: {estrategias['decisiones_comprar']}")
                    print(f"❌ Decisiones de no compra: {estrategias['decisiones_no_comprar']}")
                    
                    if estrategias['mejores_terminaciones']:
                        print(f"\n🏆 MEJORES TERMINACIONES (por ROI):")
                        for i, term in enumerate(estrategias['mejores_terminaciones'][:3]):
                            print(f"   {i+1}. Terminación {term['terminacion']}: "
                                  f"ROI {term['roi']:.2%} ({term['veces_comprado']} veces)")
                    
                    if estrategias['numeros_seleccionados']:
                        print(f"\n🎲 EJEMPLOS DE NÚMEROS SELECCIONADOS:")
                        for num in estrategias['numeros_seleccionados'][:5]:
                            print(f"   Terminación {num['terminacion']} → Número {num['numero_completo']:05d} "
                                  f"(Ganancia: {num['ganancia']:.0f}€)")
                    
                    print(f"\n🔍 ESTRATEGIAS UTILIZADAS:")
                    for estrategia, activa in estrategias['estrategias_utilizadas'].items():
                        estado = "✅" if activa else "❌"
                        print(f"   {estado} {estrategia.replace('_', ' ').title()}")
                else:
                    print("No hay estrategias disponibles para mostrar")
            
            print("="*60)
        else:
            print("\n❌ Error en la ejecución del sistema de RL")

if __name__ == "__main__":
    main() 