# -*- coding: utf-8 -*-
import os
import sys
import time
from collections import Counter

from mpi4py import MPI

# --- CONFIGURACIÓN ---
FILE_TO_ANALYZE = "file_01.txt"
TOP_N = 5  # El requisito del taller es 5
CASE_SENSITIVE = False
# El script debe asumir que los archivos están en el directorio actual (montado en /app)
DIR_PATH = os.path.abspath(os.path.dirname(__file__))

comm = MPI.COMM_WORLD
rank = comm.Get_rank()
size = comm.Get_size()
status = MPI.Status()

# Bloque de depuración para verificar la visibilidad de los archivos
if rank == 0:
    print(f"DEBUG (R0): Directorio de trabajo: {DIR_PATH}")
    files_in_dir = os.listdir(DIR_PATH)
    print(f"DEBUG (R0): Archivos encontrados: {files_in_dir}")
    if len([f for f in files_in_dir if f.endswith(".txt")]) < 2:
        print(
            "ADVERTENCIA CRÍTICA: No se encontraron suficientes archivos .txt. Verifique la ejecución del generador.",
            file=sys.stderr,
        )
# Fin del bloque de depuración

# Definición de TAGs para claridad
TAG_TASK_FILENAME = 11
TAG_RESULT_COUNTS = 22


def normalize(word, case_sensitive):
    # ... (rest of the code is unchanged)
    """Normaliza la palabra (a minúsculas si no es sensible a mayúsculas)."""
    return word if case_sensitive else word.lower()


def get_words_to_filter(dir_path, file1_name, case_sensitive):
    """Lee file_01.txt y devuelve un conjunto de palabras únicas para filtrar."""
    path1 = os.path.join(dir_path, file1_name)
    if not os.path.isfile(path1):
        # En un entorno Docker, esto debe ser manejado, pero para la ejecución local es crucial.
        if rank == 0:
            print(
                f"DEBUG (R0): No se encontró el archivo de filtro: {path1}",
                file=sys.stderr,
            )
        return set()  # Devolver conjunto vacío para no causar error.

    with open(path1, "r", encoding="utf-8") as f:
        palabras1 = f.read().split()

    words_set = {normalize(w, case_sensitive) for w in palabras1}
    if rank == 0:
        print(
            f"DEBUG (R0): Palabras únicas en '{file1_name}' para filtrar: {len(words_set)}"
        )
    return words_set


def map_worker(files_list, words_to_filter, case_sensitive):
    # ... (rest of the code is unchanged)
    """
    Función de Mapa: Cada proceso lee sus archivos asignados
    y cuenta SOLO las palabras que están en el conjunto de filtro.
    """
    local_counts = Counter()

    for filename in files_list:
        ruta = os.path.join(DIR_PATH, filename)
        try:
            with open(ruta, "r", encoding="utf-8") as f:
                for line in f:
                    palabras = line.split()
                    for w in palabras:
                        norm_w = normalize(w, case_sensitive)
                        if norm_w in words_to_filter:
                            local_counts[norm_w] += 1
        except FileNotFoundError:
            # Esto puede ocurrir si el generador no fue ejecutado correctamente
            print(
                f"Advertencia: El Rank {rank} no pudo encontrar el archivo: {filename}",
                file=sys.stderr,
            )
            pass

    return local_counts


# ----------------------------------------------------------------------
# FASE PRINCIPAL DE EJECUCIÓN
# ----------------------------------------------------------------------

start_time = time.perf_counter()

# --- FASE 1: LECTURA DE ARCHIVOS Y DISTRIBUCIÓN DE TAREAS ---

if rank == 0:
    # 1. Identificar archivos y filtrar file_01.txt
    all_files = [
        f
        for f in os.listdir(DIR_PATH)
        if f.lower().endswith(".txt") and f != FILE_TO_ANALYZE
    ]

    # Obtener el conjunto de palabras a filtrar (solo del file_01.txt)
    words_to_filter = get_words_to_filter(DIR_PATH, FILE_TO_ANALYZE, CASE_SENSITIVE)

    if not all_files or not words_to_filter:
        if rank == 0:
            print(
                f"Error: No se encontraron archivos o el {FILE_TO_ANALYZE} está vacío.",
                file=sys.stderr,
            )

        # Enviar el conjunto de filtro a todos los procesos (Broadcast)
        # y una señal de salida si no hay archivos.
        words_to_filter_b = words_to_filter

    else:
        # Enviar el conjunto de filtro a todos los procesos (Broadcast)
        words_to_filter_b = words_to_filter

        # Distribuir archivos (Round-Robin)
        files_for_rank = [[] for _ in range(size)]
        for i, filename in enumerate(all_files):
            dest_rank = i % size
            files_for_rank[dest_rank].append(filename)

        # Enviar la lista de archivos a cada trabajador
        for i in range(1, size):
            comm.send(files_for_rank[i], dest=i, tag=TAG_TASK_FILENAME)

        # Las tareas del Root se procesan en la fase Map
        my_files = files_for_rank[0]

else:  # Trabajadores (rank > 0)
    # Recibir el conjunto de palabras a filtrar
    words_to_filter_b = None

    # Recibir la lista de archivos a procesar del Root
    my_files = comm.recv(source=0, tag=TAG_TASK_FILENAME)


# El Root difunde el conjunto de palabras a filtrar (Se usa Bcast para manejar el caso de error de forma uniforme)
words_to_filter = comm.bcast(words_to_filter_b, root=0)


if not words_to_filter:
    # Si el conjunto de filtro está vacío (por error o falta de file_01.txt), salir.
    comm.Barrier()
    sys.exit()

# --- FASE 2: MAP (Cálculo Local) ---

# Todos (incluyendo Root) hacen su parte del trabajo
if rank == 0:
    # El Root usa la lista que calculó directamente
    local_counts = map_worker(my_files, words_to_filter, CASE_SENSITIVE)
else:
    # El trabajador usa la lista que recibió
    local_counts = map_worker(my_files, words_to_filter, CASE_SENSITIVE)


# --- FASE 3: REDUCE (Recolección y Consolidación) ---

if rank == 0:
    global_counts = local_counts.copy()  # Inicializar con el conteo del Root

    # Recibir los resultados de los N-1 trabajadores
    for _ in range(1, size):
        # Recibe el objeto Counter de cualquier fuente
        worker_counts = comm.recv(
            source=MPI.ANY_SOURCE, tag=TAG_RESULT_COUNTS, status=status
        )

        # Consolidación: Sumar los contadores
        global_counts.update(worker_counts)

    # 4. Reporte Final
    top_words = global_counts.most_common(TOP_N)
    end_time = time.perf_counter()
    elapsed = end_time - start_time

    print("\n--- Taller MPI Frecuencia de Palabras ---")
    print(f"Procesos utilizados: {size}")
    print(f"Tiempo de ejecución: {elapsed:.3f} segundos\n")
    print(f"Top {TOP_N} palabras de '{FILE_TO_ANALYZE}' según frecuencia total:")

    for palabra, cuenta in top_words:
        print(f"  -> {palabra}: {cuenta}")

else:  # Trabajadores (rank > 0)
    # Enviar el objeto Counter local al Root
    comm.send(local_counts, dest=0, tag=TAG_RESULT_COUNTS)

# Finalizar la ejecución MPI
comm.Barrier()
