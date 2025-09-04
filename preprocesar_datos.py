"""
Script para preprocesar y limpiar los datos de lotería extraídos.
Convierte números a formato estándar de 5 dígitos y limpia inconsistencias.
"""

import pandas as pd
import numpy as np
import json
import re
from datetime import datetime
import logging
import os

# Crear carpeta data si no existe
if not os.path.exists('data'):
    os.makedirs('data')

# Configuración de logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('data/preprocesamiento.log'),
        logging.StreamHandler()
    ]
)

class PreprocesadorLoteria:
    """
    Clase para preprocesar y limpiar datos de lotería.
    
    Propósito: Limpiar, validar y estandarizar los datos extraídos
    para facilitar el análisis posterior.
    """
    
    def __init__(self, archivo_entrada="data/datos_loteria_raw.csv"):
        """
        Inicializa el preprocesador.
        
        Args:
            archivo_entrada (str): Ruta del archivo de datos a procesar
        """
        self.archivo_entrada = archivo_entrada
        self.df = None
        self.df_limpio = None
        
    def cargar_datos(self):
        """
        Carga los datos desde el archivo de entrada.
        
        Returns:
            bool: True si se cargaron correctamente, False en caso contrario
        """
        try:
            if self.archivo_entrada.endswith('.csv'):
                self.df = pd.read_csv(self.archivo_entrada, encoding='utf-8')
            elif self.archivo_entrada.endswith('.json'):
                with open(self.archivo_entrada, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                self.df = pd.DataFrame(data)
            else:
                logging.error("Formato de archivo no soportado")
                return False
                
            logging.info(f"Datos cargados: {len(self.df)} registros, {len(self.df.columns)} columnas")
            return True
            
        except Exception as e:
            logging.error(f"Error cargando datos: {e}")
            return False
    
    def limpiar_fechas(self):
        """
        Limpia y convierte las fechas a formato datetime.
        """
        if 'fecha' not in self.df.columns:
            logging.warning("Columna 'fecha' no encontrada")
            return
            
        try:
            # Convertir fechas del formato DD/MM/YYYY a datetime
            self.df['fecha'] = pd.to_datetime(self.df['fecha'], format='%d/%m/%Y', errors='coerce')
            
            # Extraer componentes de fecha
            self.df['ano'] = self.df['fecha'].dt.year
            self.df['mes'] = self.df['fecha'].dt.month
            self.df['dia_semana'] = self.df['fecha'].dt.day_name()
            
            # Filtrar fechas válidas
            registros_validos = self.df['fecha'].notna().sum()
            logging.info(f"Fechas procesadas: {registros_validos}/{len(self.df)} válidas")
            
        except Exception as e:
            logging.error(f"Error procesando fechas: {e}")
    
    def normalizar_numeros(self, columna, nombre_nuevo=None):
        """
        Normaliza números a formato de 5 dígitos con ceros a la izquierda.
        
        Args:
            columna (str): Nombre de la columna a normalizar
            nombre_nuevo (str): Nombre para la nueva columna normalizada
        """
        if columna not in self.df.columns:
            logging.warning(f"Columna '{columna}' no encontrada")
            return
            
        if nombre_nuevo is None:
            nombre_nuevo = f"{columna}_normalizado"
            
        try:
            # Limpiar texto y extraer solo números
            numeros_limpios = self.df[columna].astype(str).str.replace(r'[^\d]', '', regex=True)
            
            # Filtrar números vacíos o muy largos
            numeros_limpios = numeros_limpios.replace('', np.nan)
            numeros_limpios = numeros_limpios[numeros_limpios.str.len() <= 5]
            
            # Convertir a formato de 5 dígitos
            numeros_normalizados = numeros_limpios.apply(
                lambda x: x.zfill(5) if pd.notna(x) and len(x) <= 5 else x
            )
            
            # Validar que sean exactamente 5 dígitos
            numeros_validos = numeros_normalizados.str.len() == 5
            self.df[nombre_nuevo] = numeros_normalizados
            
            # Crear columna de validación
            self.df[f"{nombre_nuevo}_valido"] = numeros_validos.fillna(False)
            
            # Contar registros válidos
            total_validos = numeros_validos.sum()
            total_registros = len(self.df)
            
            logging.info(f"Columna '{columna}' normalizada: {total_validos}/{total_registros} válidos")
            
        except Exception as e:
            logging.error(f"Error normalizando columna '{columna}': {e}")
            # Crear columnas vacías en caso de error
            self.df[nombre_nuevo] = np.nan
            self.df[f"{nombre_nuevo}_valido"] = False
    
    def procesar_serie(self):
        """
        Procesa la columna de serie para extraer números individuales.
        """
        if 'serie' not in self.df.columns:
            logging.warning("Columna 'serie' no encontrada")
            return
            
        try:
            # Extraer números de la serie (formato: "5 - 7 - 9")
            serie_numeros = self.df['serie'].astype(str).str.extractall(r'(\d+)')
            
            if not serie_numeros.empty:
                # Pivotar para obtener columnas individuales
                serie_pivot = serie_numeros.groupby(level=0).agg(list)
                
                # Crear columnas para cada posición
                for i in range(3):  # Máximo 3 números en serie
                    col_name = f"serie_{i+1}"
                    self.df[col_name] = serie_pivot[0].apply(
                        lambda x: int(x[i]) if len(x) > i else np.nan
                    )
                
                logging.info("Columna 'serie' procesada correctamente")
                
        except Exception as e:
            logging.error(f"Error procesando serie: {e}")
    
    def procesar_reintegros(self):
        """
        Procesa la columna de reintegros para extraer números individuales.
        """
        if 'reintegros' not in self.df.columns:
            logging.warning("Columna 'reintegros' no encontrada")
            return
            
        try:
            # Extraer números de reintegros (formato: "4 - 6 - 9")
            reintegros_numeros = self.df['reintegros'].astype(str).str.extractall(r'(\d+)')
            
            if not reintegros_numeros.empty:
                # Pivotar para obtener columnas individuales
                reintegros_pivot = reintegros_numeros.groupby(level=0).agg(list)
                
                # Crear columnas para cada posición
                for i in range(3):  # Máximo 3 números en reintegros
                    col_name = f"reintegro_{i+1}"
                    self.df[col_name] = reintegros_pivot[0].apply(
                        lambda x: int(x[i]) if len(x) > i else np.nan
                    )
                
                logging.info("Columna 'reintegros' procesada correctamente")
                
        except Exception as e:
            logging.error(f"Error procesando reintegros: {e}")
    
    def crear_estadisticas_basicas(self):
        """
        Crea estadísticas básicas de los números de lotería.
        """
        try:
            # Estadísticas del primer premio
            if 'primer_premio_normalizado' in self.df.columns:
                numeros = self.df['primer_premio_normalizado'].dropna()
                
                # Frecuencia de cada dígito por posición
                for pos in range(5):
                    col_name = f"digito_{pos+1}"
                    self.df[col_name] = numeros.str[pos].astype(int)
                
                # Número total (sin ceros a la izquierda)
                self.df['primer_premio_numero'] = numeros.astype(int)
                
                logging.info("Estadísticas básicas del primer premio creadas")
                
        except Exception as e:
            logging.error(f"Error creando estadísticas básicas: {e}")
    
    def validar_datos(self):
        """
        Valida la integridad de los datos procesados.
        """
        try:
            # Contar registros válidos por columna
            columnas_numericas = [col for col in self.df.columns if 'normalizado' in col and not col.endswith('_valido')]
            
            for col in columnas_numericas:
                columna_valido = f"{col}_valido"
                if columna_valido in self.df.columns:
                    validos = self.df[columna_valido].sum()
                    total = len(self.df)
                    logging.info(f"{col}: {validos}/{total} válidos ({validos/total*100:.1f}%)")
                else:
                    logging.warning(f"Columna de validación '{columna_valido}' no encontrada para '{col}'")
            
            # Verificar fechas válidas
            if 'fecha' in self.df.columns:
                fechas_validas = self.df['fecha'].notna().sum()
                logging.info(f"Fechas válidas: {fechas_validas}/{len(self.df)}")
                
            # Verificar columnas principales
            columnas_principales = ['primer_premio', 'segundo_premio', 'fecha', 'dia']
            for col in columnas_principales:
                if col in self.df.columns:
                    no_nulos = self.df[col].notna().sum()
                    total = len(self.df)
                    logging.info(f"{col}: {no_nulos}/{total} no nulos ({no_nulos/total*100:.1f}%)")
                
        except Exception as e:
            logging.error(f"Error en validación: {e}")
            # Mostrar más información de debug
            logging.error(f"Columnas disponibles: {list(self.df.columns)}")
            logging.error(f"Columnas con 'normalizado': {[col for col in self.df.columns if 'normalizado' in col]}")
    
    def limpiar_datos(self):
        """
        Ejecuta todo el proceso de limpieza y preprocesamiento.
        """
        logging.info("Iniciando proceso de limpieza de datos")
        
        if not self.cargar_datos():
            return False
            
        # Aplicar todas las transformaciones
        self.limpiar_fechas()
        self.normalizar_numeros('primer_premio', 'primer_premio_normalizado')
        self.normalizar_numeros('fraccion', 'fraccion_normalizada')
        self.normalizar_numeros('segundo_premio', 'segundo_premio_normalizado')
        
        self.procesar_serie()
        self.procesar_reintegros()
        self.crear_estadisticas_basicas()
        
        # Validar resultados
        self.validar_datos()
        
        # Crear DataFrame limpio
        self.df_limpio = self.df.copy()
        
        logging.info("Proceso de limpieza completado")
        return True
    
    def guardar_datos_limpios(self, nombre_archivo="datos_loteria_limpios.csv"):
        """
        Guarda los datos procesados en formato CSV.
        
        Args:
            nombre_archivo (str): Nombre del archivo de salida
        """
        if self.df_limpio is None:
            logging.error("No hay datos limpios para guardar")
            return
            
        try:
            ruta_completa = os.path.join('data', nombre_archivo)
            self.df_limpio.to_csv(ruta_completa, index=False, encoding='utf-8')
            logging.info(f"Datos limpios guardados en {ruta_completa}")
        except Exception as e:
            logging.error(f"Error guardando datos limpios: {e}")
    
    def generar_resumen(self):
        """
        Genera un resumen de los datos procesados.
        """
        if self.df_limpio is None:
            logging.error("No hay datos para generar resumen")
            return
            
        try:
            resumen = {
                'total_registros': len(self.df_limpio),
                'fecha_inicio': self.df_limpio['fecha'].min(),
                'fecha_fin': self.df_limpio['fecha'].max(),
                'columnas': list(self.df_limpio.columns),
                'registros_por_ano': self.df_limpio['ano'].value_counts().to_dict()
            }
            
            # Guardar resumen
            ruta_completa = os.path.join('data', 'resumen_datos.json')
            with open(ruta_completa, 'w', encoding='utf-8') as f:
                json.dump(resumen, f, ensure_ascii=False, indent=2, default=str)
            
            logging.info(f"Resumen de datos generado en {ruta_completa}")
            return resumen
            
        except Exception as e:
            logging.error(f"Error generando resumen: {e}")
            return None


def main():
    """Función principal para ejecutar el preprocesamiento."""
    preprocesador = PreprocesadorLoteria()
    
    if preprocesador.limpiar_datos():
        # Guardar datos limpios
        preprocesador.guardar_datos_limpios()
        
        # Generar resumen
        resumen = preprocesador.generar_resumen()
        
        if resumen:
            print(f"\nPreprocesamiento completado exitosamente!")
            print(f"Total de registros procesados: {resumen['total_registros']}")
            print(f"Período: {resumen['fecha_inicio']} a {resumen['fecha_fin']}")
            print("Archivos generados en carpeta 'data':")
            print("- data/datos_loteria_limpios.csv")
            print("- data/resumen_datos.json")
            print("- data/preprocesamiento.log")
    else:
        print("Error en el preprocesamiento. Revisa el archivo data/preprocesamiento.log")


if __name__ == "__main__":
    main() 