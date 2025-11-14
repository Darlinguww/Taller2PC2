# --- CONFIGURACIÓN (PowerShell) ---
$CONTAINER_IMAGE = "augustosalazar/slim-mpi"
$TARGET_DIR = "target"
$MPI_SCRIPT = "wordFreqMPI.py"
$NUM_PROCESSES = 3
$GENERATOR_SCRIPT = "generator.py"

# Obtiene la ruta completa al directorio donde está el script 
$ROOT_PATH = Split-Path -Parent $MyInvocation.MyCommand.Definition

# Define la ruta local completa al volumen
$LOCAL_VOLUME_PATH = "$ROOT_PATH\$TARGET_DIR"

# --- 1. EJECUCIÓN DEL GENERADOR (Crea los archivos .txt) ---
Write-Host "--- Ejecutando el generador para crear archivos de datos ---"
# Ejecutamos el script de Python
python "$LOCAL_VOLUME_PATH\$GENERATOR_SCRIPT"

# --- 2. EJECUCIÓN MPI CON DOCKER ---
Write-Host ""
Write-Host "--- Ejecutando el programa MPI con $NUM_PROCESSES procesos en Docker ---"

# Ejecuta el contenedor, usando la ruta de PowerShell ($LOCAL_VOLUME_PATH)
# Nota: Reemplazamos las barras invertidas de Windows por diagonales para compatibilidad con Docker.
# Utilizamos la variable de PowerShell ${Local:LOCAL_VOLUME_PATH}
docker run --rm `
    -v "$($LOCAL_VOLUME_PATH -replace '\\', '/'):/app" `
    $CONTAINER_IMAGE `
    mpiexec --allow-run-as-root -n $NUM_PROCESSES python /app/$MPI_SCRIPT

Write-Host "--- Ejecución Finalizada ---"