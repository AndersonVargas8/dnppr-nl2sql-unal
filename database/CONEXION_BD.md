# Guía de Conexión y Acceso a la Base de Datos (`evaluacion_institucional_unal`)

Este documento detalla las credenciales, parámetros de red y comandos para conectarse a la base de datos MariaDB contenerizada (`dnppr-mariadb`) desde terminal, clientes gráficos (DBeaver, DataGrip, MySQL Workbench) y código Python.

---

## 1. Parámetros de Conexión

> **Nota sobre el puerto:** Como el puerto `3306` del host local ya estaba ocupado por otro servicio, el contenedor expone MariaDB en el puerto **`3307`** del host (`127.0.0.1:3307` $\rightarrow$ `3306` interno del contenedor).

| Parámetro | Valor desde tu Host (PC) | Valor desde otro Contenedor Docker (`dnppr_network`) |
| :--- | :--- | :--- |
| **Host / Servidor** | `127.0.0.1` (o `localhost`) | `dnppr-mariadb` (o `mariadb`) |
| **Puerto** | `3307` | `3306` |
| **Base de Datos** | `evaluacion_institucional_unal` | `evaluacion_institucional_unal` |
| **Codificación** | `utf8mb4` (`utf8mb4_spanish_ci`) | `utf8mb4` (`utf8mb4_spanish_ci`) |

### Usuarios Disponibles (definidos en `.env`)

1. **Usuario de Solo Lectura (Recomendado para el motor Text-to-SQL / Agente LLM):**
   - **Usuario:** `dnppr_readonly`
   - **Contraseña:** `dnppr_readonly_2026`
   - **Permisos:** Exclusivamente `SELECT` sobre `evaluacion_institucional_unal.*` (*Defense-in-Depth*: bloquea cualquier `INSERT`, `UPDATE`, `DELETE`, `DROP` o `ALTER`).

2. **Usuario Administrador de Aplicación:**
   - **Usuario:** `dnppr_admin`
   - **Contraseña:** `dnppr_admin_secret_2026`
   - **Permisos:** Todos los privilegios sobre `evaluacion_institucional_unal.*`.

3. **Superusuario Root (Mantenimiento y Carga de Seeds):**
   - **Usuario:** `root`
   - **Contraseña:** `dnppr_root_secret_2026`

---

## 2. Cómo Ingresar desde la Terminal (CLI)

### Opción A: Entrando directamente al contenedor Docker (No requiere cliente local instalado)

- **Como usuario de solo lectura (`dnppr_readonly`):**
  ```bash
  docker exec -it dnppr-mariadb mariadb -u dnppr_readonly -pdnppr_readonly_2026 evaluacion_institucional_unal
  ```

- **Como administrador (`root`):**
  ```bash
  docker exec -it dnppr-mariadb mariadb -u root -pdnppr_root_secret_2026 evaluacion_institucional_unal
  ```

### Opción B: Desde tu terminal de Linux usando el cliente `mariadb` o `mysql` local

```bash
mariadb -h 127.0.0.1 -P 3307 -u dnppr_readonly -pdnppr_readonly_2026 evaluacion_institucional_unal
```

---

## 3. Cómo Conectar desde DBeaver / DataGrip / MySQL Workbench

1. Crea una nueva conexión de tipo **MariaDB** (o MySQL).
2. Configura los siguientes campos:
   - **Server Host:** `127.0.0.1`
   - **Port:** `3307`
   - **Database:** `evaluacion_institucional_unal`
   - **Username:** `dnppr_readonly` (para consultas seguras) o `dnppr_admin` (para edición)
   - **Password:** `dnppr_readonly_2026` (o `dnppr_admin_secret_2026`)
3. Haz clic en **Test Connection** y acepta.

---

## 4. Cómo Conectar desde Python (Módulo de Ejecución SQL del Prototipo)

### Con `pymysql` y `.env`:
```python
import os
import pymysql
from dotenv import load_dotenv

load_dotenv()

conn = pymysql.connect(
    host=os.getenv("DB_HOST", "127.0.0.1"),
    port=int(os.getenv("DB_PORT", "3307")),
    user=os.getenv("DB_READONLY_USER", "dnppr_readonly"),
    password=os.getenv("DB_READONLY_PASSWORD", "dnppr_readonly_2026"),
    database=os.getenv("MYSQL_DATABASE", "evaluacion_institucional_unal"),
    charset="utf8mb4",
    cursorclass=pymysql.cursors.DictCursor,
)

with conn.cursor() as cur:
    cur.execute("SELECT sede, cod_sede FROM sede ORDER BY cod_sede;")
    print(cur.fetchall())

conn.close()
```

### Cadena de conexión SQLAlchemy (`URI`):
```text
mysql+pymysql://dnppr_readonly:dnppr_readonly_2026@127.0.0.1:3307/evaluacion_institucional_unal?charset=utf8mb4
```

---

## 5. Estado Verificado del Catálogo y Datos Cargados (100% Completo)

Las **26 tablas** del esquema están pobladas con un total de **4,552,939 registros** verificados:

| Tabla | Filas Cargadas | Tipo |
| :--- | ---: | :--- |
| `linea_acta` | 2,630,914 | Transaccional |
| `matricula` | 654,621 | Transaccional |
| `persona` | 380,899 | Entidad Estudiantil (Anonimizada) |
| `trayectoria_academica` | 243,234 | Analítica Consolidada |
| `historia_academica` | 243,224 | Entidad Curricular |
| `bloqueo` | 172,774 | Transaccional |
| `admision` | 152,590 | Transaccional |
| `egreso` | 49,836 | Transaccional |
| `asignatura` | 21,828 | Catálogo Curricular |
| `plan` | 1,965 | Catálogo Curricular |
| `programa` | 583 | Catálogo Curricular |
| `uab` | 187 | Catálogo Organizacional |
| `tipo_bloqueo` | 56 | Catálogo Maestro |
| `tipologia_linea_acta` | 44 | Catálogo Maestro |
| `subacceso` | 39 | Catálogo Maestro |
| `tipo_desbloqueo` | 37 | Catálogo Maestro |
| `facultad` | 35 | Catálogo Organizacional |
| `tipo_documento` | 11 | Catálogo Maestro |
| `acceso` | 10 | Catálogo Maestro |
| `nivel` | 10 | Catálogo Maestro |
| `estado_academico` | 9 | Catálogo Maestro |
| `sede` | 9 | Catálogo Maestro |
| `tipo_subacceso` | 8 | Catálogo Maestro |
| `tipo_acceso` | 7 | Catálogo Maestro |
| `genero` | 5 | Catálogo Maestro |
| `tipo_estado_academico` | 4 | Catálogo Maestro |
| **TOTAL** | **4,552,939** | **100% Poblado** |
