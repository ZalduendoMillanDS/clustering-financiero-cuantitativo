#!/bin/sh
# Comprueba que el repositorio se puede publicar: sin datos de mercado, sin archivos pesados,
# sin rutas personales, sin claves y sin los textos privados de .patrones_privados.
#
# Uso (desde cualquier carpeta):  sh scripts/comprobar_seguridad.sh
#
# Con Git, revisa los archivos que se subirían (los versionados y los nuevos no ignorados).
# Sin Git, revisa todos los archivos de la carpeta: si los precios se han descargado, avisa de
# data/precios.csv.gz, que no debe publicarse.
#
# .patrones_privados (opcional, excluido del repositorio): un texto por línea que no debe aparecer
# en ningún archivo publicado, como nombres, usuarios del sistema o direcciones de correo.

set -u
cd "$(dirname "$0")/.." || exit 1

MAX_BYTES=5242880   # 5 MB
MAX_LINEA=2000      # las líneas más largas (imágenes incrustadas en los cuadernos) no se revisan

fallos=0
fallo() {
  printf 'ERROR: %s\n' "$1"
  fallos=$((fallos + 1))
}

LISTA=$(mktemp)
PATRONES=$(mktemp)
trap 'rm -f "$LISTA" "$PATRONES"' EXIT

if git rev-parse --is-inside-work-tree >/dev/null 2>&1; then
  git ls-files --cached --others --exclude-standard > "$LISTA"
else
  find . -type f \
    ! -path './.git/*' ! -path './.venv/*' ! -path './venv/*' \
    ! -path '*/__pycache__/*' ! -path './.pytest_cache/*' ! -path '*.egg-info/*' \
    ! -path '*/.ipynb_checkpoints/*' ! -name '.patrones_privados' | sed 's|^\./||' > "$LISTA"
fi

# Rutas personales y claves con formato conocido (escritas para no detectarse a sí mismas)
RUTAS='[A-Za-z]:\\Users\\|/Users/[A-Za-z]|/home/[a-z]|/roo[t]/|/content/[d]rive|My[D]rive'
CLAVES='ghp_[A-Za-z0-9]{30,}|gh[ousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{30,}|AKIA[0-9A-Z]{16}|AIza[0-9A-Za-z_-]{35}|xox[abprs]-[A-Za-z0-9-]{10,}|sk-[A-Za-z0-9_-]{30,}|-----BEGIN [A-Z ]*PRIVATE KEY-----'

if [ -f .patrones_privados ]; then
  tr -d '\r' < .patrones_privados | sed '/^[[:space:]]*#/d; /^[[:space:]]*$/d' > "$PATRONES"
fi

while IFS= read -r f; do
  [ -f "$f" ] || continue

  # 1. Solo tipos de archivo permitidos (nada de datos, hojas de cálculo, documentos ni comprimidos)
  case "$f" in
    config/universo.csv) ;;
    *.py | *.ipynb | *.md | *.toml | *.yaml | *.yml | *.txt | *.sh | *.png) ;;
    .gitignore | .gitattributes | LICENSE | .githooks/pre-commit) ;;
    *) fallo "tipo de archivo no permitido: $f" ;;
  esac
  case "$f" in
    data/*) [ "$f" = "data/README.md" ] || fallo "la carpeta data/ solo puede contener README.md: $f" ;;
  esac

  # 2. Tamaño
  bytes=$(wc -c < "$f" | tr -d ' ')
  [ "$bytes" -gt "$MAX_BYTES" ] && fallo "archivo de más de 5 MB: $f"

  # 3. Contenido (solo archivos de texto; no se muestra lo encontrado para no repetirlo)
  case "$f" in
    *.png) continue ;;
  esac
  if awk -v m="$MAX_LINEA" 'length($0) <= m' "$f" | grep -Eq "$RUTAS"; then
    fallo "ruta personal en $f"
  fi
  if awk -v m="$MAX_LINEA" 'length($0) <= m' "$f" | grep -Eq "$CLAVES"; then
    fallo "posible clave o token en $f"
  fi
  if [ -s "$PATRONES" ] && awk -v m="$MAX_LINEA" 'length($0) <= m' "$f" | grep -Fiq -f "$PATRONES"; then
    fallo "texto de .patrones_privados en $f"
  fi
done < "$LISTA"

n=$(wc -l < "$LISTA" | tr -d ' ')
if [ "$fallos" -gt 0 ]; then
  printf '\n%s problema(s) en %s archivos revisados. Deben corregirse antes de publicar.\n' "$fallos" "$n"
  exit 1
fi
printf 'Comprobación de seguridad correcta (%s archivos revisados).\n' "$n"
