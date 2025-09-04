"""
Script para optimizar la búsqueda del número de boleto de 5 dígitos
que históricamente haya dado más beneficio neto usando Optuna.
"""

import pandas as pd
import numpy as np
import optuna
from collections import defaultdict
import logging
from datetime import datetime
from tqdm import tqdm
import warnings
import threading

# Silenciar warnings experimentales de Optuna
warnings.filterwarnings("ignore", category=UserWarning, module="optuna")
warnings.filterwarnings("ignore", message=".*experimental.*", category=UserWarning)

# Configurar logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('optimizacion_numero_ganador.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# Reducir verbosidad en consola (mantener INFO en archivo)
for _h in logging.getLogger().handlers:
    if isinstance(_h, logging.StreamHandler):
        _h.setLevel(logging.WARNING)

# Silenciar completamente los logs de Optuna
optuna.logging.set_verbosity(optuna.logging.ERROR)


class OptimizadorNumeroGanador:
    """
    Clase para optimizar la búsqueda del número de boleto más ganador
    usando algoritmos de optimización de Optuna.
    """
    
    def __init__(self, archivo_datos: str):
        """
        Inicializa el optimizador con los datos históricos.
        
        Args:
            archivo_datos (str): Ruta al archivo CSV con datos históricos
        """
        self.archivo_datos = archivo_datos
        self.datos = None
        self.estadisticas_digitos = None
        self.mejor_numero = None
        self.mejor_score = 0
        # Lista de los 5 números que más dinero ganan (por beneficio neto)
        self.top_5_mas_dinero = []
        # Lista de los 5 números que más veces han tocado (por frecuencia)
        self.top_5_mas_frecuentes = []
        # Configuración de premios y costo por boleto (similar a rl_loteria.py)
        self.costo_boleto = 3.0
        self.premios = {
            'primer_premio': 30000.0,
            'segundo_premio': 6000.0,
            'reintegro': 3.0
        }
        # Premios por terminación respecto al primer premio (1-4 dígitos)
        # k=1 equivale al reintegro
        self.premios_terminacion = {
            1: 3.0,
            2: 15.0,
            3: 150.0,
            4: 1500.0
        }
        # Candado reentrante para proteger actualizaciones concurrentes
        self._lock = threading.RLock()
    
    def cargar_datos(self):
        """Carga y preprocesa los datos históricos."""
        try:
            logger.info("Cargando datos históricos...")
            self.datos = pd.read_csv(self.archivo_datos)
            
            # Filtrar solo filas con datos válidos
            self.datos = self.datos.dropna(subset=['digito_1', 'digito_2', 'digito_3', 'digito_4', 'digito_5'])
            
            # Convertir dígitos a enteros
            columnas_digitos = ['digito_1', 'digito_2', 'digito_3', 'digito_4', 'digito_5']
            for col in columnas_digitos:
                self.datos[col] = pd.to_numeric(self.datos[col], errors='coerce')
            
            # Eliminar filas con dígitos inválidos
            self.datos = self.datos.dropna(subset=columnas_digitos)
            
            logger.info(f"Datos cargados: {len(self.datos)} registros válidos")
            
        except Exception as e:
            logger.error(f"Error al cargar datos: {e}")
            raise
    
    def analizar_estadisticas_digitos(self):
        """Analiza las estadísticas de frecuencia de cada dígito en cada posición."""
        logger.info("Analizando estadísticas de dígitos...")
        
        self.estadisticas_digitos = {}
        columnas_digitos = ['digito_1', 'digito_2', 'digito_3', 'digito_4', 'digito_5']
        
        for i, col in enumerate(columnas_digitos):
            self.estadisticas_digitos[i] = self.datos[col].value_counts().to_dict()
            
        logger.info("Estadísticas de dígitos calculadas")
    
    def calcular_score_numero(self, numero: str) -> float:
        """
        Calcula el score de un número basado en su frecuencia histórica.
        
        Args:
            numero (str): Número de 5 dígitos a evaluar
            
        Returns:
            float: Score del número (mayor = mejor)
        """
        if len(numero) != 5:
            return 0.0
        
        score = 0.0
        
        # Score basado en frecuencia de dígitos en cada posición
        for i, digito in enumerate(numero):
            digito_int = int(digito)
            if digito_int in self.estadisticas_digitos[i]:
                score += self.estadisticas_digitos[i][digito_int]
        
        # Bonus por patrones especiales
        if self._tiene_patron_especial(numero):
            score *= 1.2
        
        return score
    
    def _tiene_patron_especial(self, numero: str) -> bool:
        """
        Verifica si un número tiene patrones especiales que podrían ser favorables.
        
        Args:
            numero (str): Número a verificar
            
        Returns:
            bool: True si tiene patrones especiales
        """
        # Números consecutivos
        if any(int(numero[i]) + 1 == int(numero[i+1]) for i in range(4)):
            return True
        
        # Números repetidos
        if len(set(numero)) < 5:
            return True
        
        # Números pares consecutivos
        pares = [int(d) % 2 == 0 for d in numero]
        if sum(pares) >= 4:
            return True
        
        return False
    
    def objetivo_optuna(self, trial):
        """
        Función objetivo para Optuna que genera y evalúa números.
        
        Args:
            trial: Objeto trial de Optuna
            
        Returns:
            float: Beneficio neto del número generado (mayor = mejor)
        """
        # Generar número usando diferentes estrategias
        estrategia = trial.suggest_categorical('estrategia', ['aleatoria', 'frecuente', 'patron'])
        
        if estrategia == 'aleatoria':
            numero = ''.join([str(trial.suggest_int(f'digito_{i}', 0, 9)) for i in range(5)])
        elif estrategia == 'frecuente':
            numero = self._generar_numero_frecuente(trial)
        else:  # patron
            numero = self._generar_numero_con_patron(trial)
        
        # Calcular beneficio neto real en lugar de score de frecuencia
        beneficio_neto, ganancia_bruta, costo_total = self.calcular_beneficio_neto_numero(numero)
        
        # Guardar el mejor número encontrado (por beneficio neto)
        with self._lock:
            if beneficio_neto > self.mejor_score:
                self.mejor_score = beneficio_neto
                self.mejor_numero = numero
                logger.info(
                    f"Nuevo mejor número encontrado: {numero} con beneficio neto: {beneficio_neto:.2f}€"
                )
        
        # Actualizar ambas listas: más dinero y más frecuentes
        self._actualizar_top_5_mas_dinero(numero, beneficio_neto)
        self._actualizar_top_5_mas_frecuentes(numero, beneficio_neto)
        
        return beneficio_neto
    
    def _clasificar_y_actualizar_numero(self, numero: str, beneficio_neto: float):
        """
        Clasifica automáticamente un número como caliente o frío y lo añade a la lista apropiada.
        
        Args:
            numero (str): Número candidato
            beneficio_neto (float): Beneficio neto del número
        """
        # Solo procesar números con beneficio neto positivo
        if beneficio_neto <= 0:
            return
        
        # Calcular score de frecuencia para este número
        score_frecuencia = self._calcular_score_frecuencia(numero)
        
        # Lógica simple: si ya está en alguna lista, no añadir
        # Si no está en ninguna, decidir dónde ponerlo
        
        # Verificar si ya está en calientes
        en_mas_dinero = any(n['numero'] == numero for n in self.top_5_mas_dinero)
        # Verificar si ya está en fríos
        en_mas_frecuentes = any(n['numero'] == numero for n in self.top_5_mas_frecuentes)
        
        # Si ya está en alguna lista, no hacer nada
        if en_mas_dinero or en_mas_frecuentes:
            return
        
        # Si no está en ninguna lista, decidir dónde ponerlo
        # Alternar entre calientes y fríos para mantener balance
        if len(self.top_5_mas_dinero) <= len(self.top_5_mas_frecuentes):
            # Añadir a calientes
            self._actualizar_top_5_mas_dinero(numero, beneficio_neto)
        else:
            # Añadir a fríos
            self._actualizar_top_5_mas_frecuentes(numero, beneficio_neto)
    
    def _actualizar_top_5_mas_dinero(self, numero: str, beneficio_neto: float):
        """
        Actualiza la lista de los 5 números que más dinero ganan (por beneficio neto).
        
        Args:
            numero (str): Número candidato
            beneficio_neto (float): Beneficio neto del número
        """
        with self._lock:
            # Verificar que el número no esté ya en la lista
            for num_existente in self.top_5_mas_dinero:
                if num_existente['numero'] == numero:
                    return  # Ya existe, no añadir
            
            # Calcular score de frecuencia para este número
            score_frecuencia = self._calcular_score_frecuencia(numero)
            
            # Combinar beneficio neto con frecuencia (70% beneficio, 30% frecuencia)
            score_combinado = 0.7 * beneficio_neto + 0.3 * score_frecuencia
            
            # Si ya tenemos 5 números calientes, verificar si este es mejor
            if len(self.top_5_mas_dinero) >= 5:
                # Encontrar el peor de los 5 actuales
                peor_idx = min(
                    range(len(self.top_5_mas_dinero)),
                    key=lambda i: self.top_5_mas_dinero[i]['score_combinado']
                )
                
                # Solo reemplazar si este número es mejor
                if score_combinado > self.top_5_mas_dinero[peor_idx]['score_combinado']:
                    self.top_5_mas_dinero[peor_idx] = {
                        'numero': numero,
                        'beneficio_neto': beneficio_neto,
                        'score_frecuencia': score_frecuencia,
                        'score_combinado': score_combinado
                    }
            else:
                # Si no tenemos 5 números aún, añadir este
                self.top_5_mas_dinero.append({
                    'numero': numero,
                    'beneficio_neto': beneficio_neto,
                    'score_frecuencia': score_frecuencia,
                    'score_combinado': score_combinado
                })
            
            # Ordenar por score combinado (mejor primero)
            self.top_5_mas_dinero.sort(key=lambda x: x['score_combinado'], reverse=True)
    
    def _actualizar_top_5_mas_frecuentes(self, numero: str, beneficio_neto: float):
        """
        Actualiza la lista de los 5 números que más veces han tocado (por frecuencia).
        
        Args:
            numero (str): Número candidato
            beneficio_neto (float): Beneficio neto del número
        """
        with self._lock:
            # Verificar que el número no esté ya en la lista
            for num_existente in self.top_5_mas_frecuentes:
                if num_existente['numero'] == numero:
                    return  # Ya existe, no añadir
            
            # Calcular score de frecuencia para este número
            score_frecuencia = self._calcular_score_frecuencia(numero)
            
            # Para números más frecuentes: priorizar alta frecuencia
            score_frecuencia_real = score_frecuencia
            
            # Si ya tenemos 5 números más frecuentes, verificar si este es mejor
            if len(self.top_5_mas_frecuentes) >= 5:
                # Encontrar el de menor frecuencia de los 5 actuales
                menor_frecuencia_idx = min(
                    range(len(self.top_5_mas_frecuentes)),
                    key=lambda i: self.top_5_mas_frecuentes[i]['score_frecuencia']
                )
                
                # Solo reemplazar si este número tiene mayor frecuencia
                if score_frecuencia_real > self.top_5_mas_frecuentes[menor_frecuencia_idx]['score_frecuencia']:
                    self.top_5_mas_frecuentes[menor_frecuencia_idx] = {
                        'numero': numero,
                        'beneficio_neto': beneficio_neto,
                        'score_frecuencia': score_frecuencia_real
                    }
            else:
                # Si no tenemos 5 números aún, añadir este
                self.top_5_mas_frecuentes.append({
                    'numero': numero,
                    'beneficio_neto': beneficio_neto,
                    'score_frecuencia': score_frecuencia_real
                })
            
            # Ordenar por frecuencia real (mayor primero)
            self.top_5_mas_frecuentes.sort(key=lambda x: x['score_frecuencia'], reverse=True)
    
    def _calcular_score_frecuencia(self, numero: str) -> float:
        """
        Calcula cuántas veces ha tocado el número completo en los sorteos históricos.
        
        Args:
            numero (str): Número de 5 dígitos a evaluar
            
        Returns:
            float: Número de veces que ha tocado el número completo
        """
        if len(numero) != 5 or self.datos is None:
            return 0.0
        
        numero_int = int(numero)
        frecuencia_real = 0.0
        
        # Contar cuántas veces ha tocado este número completo
        for _, fila in self.datos.iterrows():
            # Verificar si coincide con el primer premio
            if 'primer_premio_normalizado' in fila.index:
                try:
                    pp = int(fila['primer_premio_normalizado'])
                    if pp == numero_int:
                        frecuencia_real += 1.0
                except (ValueError, TypeError):
                    continue
            
            # Verificar si coincide con el segundo premio
            if 'segundo_premio_normalizado' in fila.index:
                try:
                    sp = int(fila['segundo_premio_normalizado'])
                    if sp == numero_int:
                        frecuencia_real += 1.0
                except (ValueError, TypeError):
                    continue
        
        return frecuencia_real
    
    def _tienen_digitos_distintos(self, numero1: str, numero2: str) -> bool:
        """
        Verifica si dos números tienen todos los dígitos distintos.
        
        Args:
            numero1 (str): Primer número de 5 dígitos
            numero2 (str): Segundo número de 5 dígitos
            
        Returns:
            bool: True si todos los dígitos son distintos
        """
        # Convertir a strings de 5 dígitos
        num1_str = str(numero1).zfill(5)
        num2_str = str(numero2).zfill(5)
        
        # Verificar que no haya dígitos repetidos entre los dos números
        for digito in num1_str:
            if digito in num2_str:
                return False
        return True
    
    def _actualizar_top_10(self, numero: str, beneficio_neto: float):
        """
        Actualiza la lista de los 10 mejores números por beneficio neto.
        
        Args:
            numero (str): Número candidato
            beneficio_neto (float): Beneficio neto del número
        """
        # Si ya tenemos 10 números, verificar si este es mejor
        if len(self.top_10_numeros) >= 10:
            # Encontrar el peor de los 10 actuales
            peor_idx = min(range(len(self.top_10_numeros)), 
                          key=lambda i: self.top_10_numeros[i]['beneficio'])
            
            # Solo reemplazar si este número es mejor
            if beneficio_neto > self.top_10_numeros[peor_idx]['beneficio']:
                self.top_10_numeros[peor_idx] = {
                    'numero': numero,
                    'beneficio': beneficio_neto
                }
        else:
            # Si no tenemos 10 números aún, añadir este
            self.top_10_numeros.append({
                'numero': numero,
                'beneficio': beneficio_neto
            })
        
        # Ordenar por beneficio (mejor primero)
        self.top_10_numeros.sort(key=lambda x: x['beneficio'], reverse=True)
    
    def _generar_numero_frecuente(self, trial):
        """Genera un número basado en dígitos frecuentes."""
        numero = ""
        for i in range(5):
            # Usar distribución de probabilidad basada en frecuencia
            digitos_posibles = list(self.estadisticas_digitos[i].keys())
            pesos = list(self.estadisticas_digitos[i].values())
            
            # Normalizar pesos
            pesos_norm = np.array(pesos) / sum(pesos)
            
            # Seleccionar dígito usando distribución ponderada
            digito = trial.suggest_categorical(f'digito_frec_{i}', digitos_posibles)
            numero += str(digito)
        
        return numero
    
    def _generar_numero_con_patron(self, trial):
        """Genera un número con patrones específicos."""
        tipo_patron = trial.suggest_categorical('tipo_patron', ['consecutivo', 'repetido', 'par_impar'])
        
        if tipo_patron == 'consecutivo':
            inicio = trial.suggest_int('inicio_consecutivo', 0, 5)
            numero = ''.join([str((inicio + i) % 10) for i in range(5)])
        elif tipo_patron == 'repetido':
            digito_base = trial.suggest_int('digito_base', 0, 9)
            repeticiones = trial.suggest_int('repeticiones', 2, 4)
            numero = str(digito_base) * repeticiones
            # Completar con dígitos aleatorios
            while len(numero) < 5:
                numero += str(trial.suggest_int(f'completar_{len(numero)}', 0, 9))
        else:  # par_impar
            par_impar = trial.suggest_categorical('secuencia_par_impar', ['par', 'impar'])
            numero = ""
            for i in range(5):
                if par_impar == 'par':
                    digito = trial.suggest_int(f'digito_par_{i}', 0, 4) * 2
                else:
                    digito = trial.suggest_int(f'digito_impar_{i}', 0, 4) * 2 + 1
                numero += str(digito)
        
        return numero
    
    def optimizar(self, n_trials: int = 1000, n_jobs: int = -1):
        """
        Ejecuta la optimización usando Optuna con multiprocesamiento.
        
        Args:
            n_trials (int): Número de intentos de optimización
            n_jobs (int): Número de procesos paralelos (-1 = usar todos los CPU disponibles)
        """
        # Determinar número de procesos
        if n_jobs == -1:
            import multiprocessing
            n_jobs = multiprocessing.cpu_count()
        
        logger.info(f"Iniciando optimización con {n_trials} trials usando {n_jobs} procesos...")
        
        # Crear estudio de Optuna con multiprocesamiento
        study = optuna.create_study(
            direction='maximize',
            sampler=optuna.samplers.TPESampler(seed=42)
        )
        
        # Ejecutar optimización con multiprocesamiento
        study.optimize(self.objetivo_optuna, n_trials=n_trials, n_jobs=n_jobs, show_progress_bar=True)
        
        logger.info("Optimización completada")
        logger.info(f"Mejor número encontrado: {self.mejor_numero}")
        logger.info(f"Mejor beneficio neto: {self.mejor_score:.2f}€")
        
        return study
    
    def analizar_resultados(self, study):
        """
        Analiza los resultados de la optimización.
        
        Args:
            study: Estudio de Optuna completado
        """
        logger.info("Analizando resultados de la optimización...")
        
        # Crear directorio para resultados
        import os
        os.makedirs('resultados_optimizacion', exist_ok=True)
        
        # Guardar resultados en CSV
        resultados = []
        for trial in study.trials:
            if trial.value is not None:
                resultados.append({
                    'trial': trial.number,
                    'beneficio_neto': trial.value,
                    'estrategia': trial.params.get('estrategia', 'N/A'),
                    'numero': self._extraer_numero_trial(trial)
                })
        
        df_resultados = pd.DataFrame(resultados)
        df_resultados = df_resultados.sort_values('beneficio_neto', ascending=False)
        df_resultados.to_csv('resultados_optimizacion/resultados_detallados.csv', index=False)
        
        # Top 10 mejores números
        logger.info("\nTop 10 mejores números encontrados:")
        for i, (_, row) in enumerate(df_resultados.head(10).iterrows()):
            logger.info(f"{i+1}. Número: {row['numero']}, Beneficio Neto: {row['beneficio_neto']:.2f}€, "
                       f"Estrategia: {row['estrategia']}")
    
    def _extraer_numero_trial(self, trial):
        """Extrae el número generado de un trial de Optuna."""
        # Intentar extraer el número del trial
        for key, value in trial.params.items():
            if key.startswith('digito_') and len(str(value)) == 1:
                # Reconstruir número
                numero = ""
                for i in range(5):
                    key_digito = f'digito_{i}'
                    if key_digito in trial.params:
                        numero += str(trial.params[key_digito])
                    else:
                        numero += "?"
                if len(numero) == 5 and "?" not in numero:
                    return numero
        
        return "N/A"
    
    def generar_reporte_final(self):
        """Genera un reporte final con el análisis completo."""
        logger.info("Generando reporte final...")
        
        reporte = {
            'fecha_analisis': datetime.now().isoformat(),
            'total_registros': len(self.datos),
            'mejor_numero_encontrado': self.mejor_numero,
            'mejor_beneficio_neto': self.mejor_score,
            'top_5_mas_dinero': self.top_5_mas_dinero,
            'top_5_mas_frecuentes': self.top_5_mas_frecuentes,
            'estadisticas_digitos': self.estadisticas_digitos,
            'resumen_optimizacion': {
                'total_trials': 1000,
                'estrategias_utilizadas': ['aleatoria', 'frecuente', 'patron'],
                'metodo_optimizacion': 'TPE Sampler de Optuna - Optimización por Beneficio Neto',
                'estrategia_compra': 'Estrategia híbrida: 5 números calientes (70%) + 5 números fríos (30%)'
            }
        }
        
        # Guardar reporte
        import json
        with open('resultados_optimizacion/reporte_optimizacion.json', 'w', encoding='utf-8') as f:
            json.dump(reporte, f, indent=2, ensure_ascii=False)
        
        logger.info("Reporte final guardado en 'resultados_optimizacion/reporte_optimizacion.json'")

    def calcular_beneficio_neto_numero(self, numero: str, usar_terminaciones: bool = True) -> tuple:
        """
        Calcula el beneficio neto de un número específico a lo largo de todos los sorteos.
        
        Args:
            numero (str): Número de 5 dígitos a evaluar (se rellenará con ceros
                si procede)
            usar_terminaciones (bool): Si se consideran premios por terminación
                (1-4 dígitos, incluyendo reintegro en 1 dígito)
        
        Returns:
            tuple: (beneficio_neto, ganancia_bruta, costo_total)
        """
        if self.datos is None or len(self.datos) == 0:
            return 0.0, 0.0, 0.0
        
        numero_str = str(numero).zfill(5)
        try:
            numero_int = int(numero_str)
        except ValueError:
            return 0.0, 0.0, 0.0
        
        ganancia_total = 0.0
        costo_total = float(len(self.datos)) * self.costo_boleto
        
        # Detectar columnas de premios
        tiene_pp_norm = 'primer_premio_normalizado' in self.datos.columns
        tiene_sp_norm = 'segundo_premio_normalizado' in self.datos.columns
        columnas_digitos = ['digito_1', 'digito_2', 'digito_3', 'digito_4', 'digito_5']
        
        # Barra de progreso sobre los sorteos
        for _, fila in self.datos.iterrows():
            # Obtener primer y segundo premio de la fila
            if tiene_pp_norm:
                try:
                    pp = int(fila['primer_premio_normalizado'])
                except Exception:
                    # Reconstruir desde dígitos si es posible
                    if all(c in fila for c in columnas_digitos):
                        pp = int(
                            ''.join(str(int(fila[c])) for c in columnas_digitos)
                        )
                    else:
                        continue
            else:
                if all(c in fila for c in columnas_digitos):
                    pp = int(''.join(str(int(fila[c])) for c in columnas_digitos))
                else:
                    continue
            
            if tiene_sp_norm:
                try:
                    sp = int(fila['segundo_premio_normalizado'])
                except Exception:
                    sp = -1
            else:
                sp = -1
            
            # Ganancias por coincidencia exacta
            if numero_int == pp:
                ganancia_total += self.premios['primer_premio']
                # No añadir terminaciones si coincide todo
                continue
            if sp != -1 and numero_int == sp:
                ganancia_total += self.premios['segundo_premio']
                # No añadir terminaciones si coincide todo con segundo premio
                continue
            
            # Premios por terminación (respecto al primer premio, 1=reintegration)
            if usar_terminaciones:
                k_match = 0
                for k in [4, 3, 2, 1]:
                    mod = 10 ** k
                    if numero_int % mod == pp % mod:
                        k_match = k
                        break
                if k_match > 0:
                    ganancia_total += self.premios_terminacion.get(k_match, 0.0)
        
        beneficio_neto = ganancia_total - costo_total
        return float(beneficio_neto), float(ganancia_total), float(costo_total)


def main():
    """Función principal del script."""
    try:
        # Mostrar información del sistema
        import multiprocessing
        n_cpus = multiprocessing.cpu_count()
        logger.info(f"Sistema detectado: {n_cpus} CPUs disponibles")
        
        # Inicializar optimizador
        optimizador = OptimizadorNumeroGanador('data/datos_loteria_limpios.csv')
        
        # Cargar y analizar datos
        optimizador.cargar_datos()
        optimizador.analizar_estadisticas_digitos()
        
        # Ejecutar optimización
        study = optimizador.optimizar(n_trials=1000, n_jobs=n_cpus)
        
        # Analizar y visualizar resultados
        optimizador.analizar_resultados(study)
        
        # Generar reporte final
        optimizador.generar_reporte_final()
        
        # Calcular y mostrar beneficio neto del mejor número encontrado
        if optimizador.mejor_numero is not None:
            beneficio_neto, ganancia_bruta, costo_total = (
                optimizador.calcular_beneficio_neto_numero(optimizador.mejor_numero)
            )
            num_sorteos = len(optimizador.datos)
            
            # Calcular número de días (asumiendo un sorteo por día)
            num_dias = num_sorteos
            
            logger.info(
                f"El número {optimizador.mejor_numero} ha ganado "
                f"{beneficio_neto:.0f}€ netos en {num_sorteos} sorteos "
                f"(ganancia: {ganancia_bruta:.0f}€, costo: {costo_total:.0f}€)"
            )
        else:
            logger.warning("No se encontró un mejor número durante la optimización")
            # Usar valores por defecto
            beneficio_neto = 0.0
            num_sorteos = len(optimizador.datos) if optimizador.datos is not None else 0
            num_dias = num_sorteos
        
        # Mensaje específico solicitado por el usuario (siempre se muestra)
        print(f"\n🏆 MEJOR VALOR ENCONTRADO: {optimizador.mejor_numero or 'N/A'}")
        print(f"💰 BENEFICIO NETO (beneficio-coste compra boleto): {beneficio_neto:.0f}€")
        print(f"📅 EN {num_dias} DÍAS")
        
        # Mostrar los 5 números más calientes y 5 más fríos
        print(f"\n🎯 TOP 5 NÚMEROS RECOMENDADOS:")
        print("="*70)
        
        # Números con más dinero
        if optimizador.top_5_mas_dinero:
            print(f"\n💰 TOP 5 NÚMEROS 'MÁS DINERO' (Beneficio Neto):")
            print("-" * 50)
            for i, num_info in enumerate(optimizador.top_5_mas_dinero, 1):
                print(f"{i}️⃣ Número: {num_info['numero']} - Beneficio: {num_info['beneficio_neto']:.0f}€ - Frecuencia: {num_info['score_frecuencia']:.0f}")
        else:
            print(f"\n⚠️  No se encontraron números 'MÁS DINERO'")
        
        # Números más frecuentes
        if optimizador.top_5_mas_frecuentes:
            print(f"\n🔄 TOP 5 NÚMEROS 'MÁS FRECUENTES' (Frecuencia):")
            print("-" * 50)
            for i, num_info in enumerate(optimizador.top_5_mas_frecuentes, 1):
                print(f"{i}️⃣ Número: {num_info['numero']} - Beneficio: {num_info['beneficio_neto']:.0f}€ - Frecuencia: {num_info['score_frecuencia']:.0f}")
        else:
            print(f"\n⚠️  No se encontraron números 'MÁS FRECUENTES'")
        
        print(f"\n💡 ESTRATEGIA DE SELECCIÓN:")
        print(f"   💰 MÁS DINERO: Números con mayor beneficio neto histórico")
        print(f"   🔄 MÁS FRECUENTES: Números que más veces han tocado")
        print(f"   💰 Costo por boleto: 3€")
        print(f"   🎯 Recomendación: Compra números de ambas categorías")
        
        logger.info("¡Optimización completada exitosamente!")
        logger.info(f"El número más rentable encontrado es: {optimizador.mejor_numero}")
        logger.info(f"Beneficio neto: {optimizador.mejor_score:.2f}€")
        
    except Exception as e:
        logger.error(f"Error en la ejecución: {e}")
        raise


if __name__ == "__main__":
    main() 