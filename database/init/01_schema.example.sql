-- =============================================================================
-- ESQUEMA DDL DE REFERENCIA (ARCHIVO ESQUELETO)
-- =============================================================================
-- El esquema DDL completo de producción de la DNPPr (UNAL) se encuentra en el
-- repositorio privado de esquema/datos.
--
-- Para desplegar localmente:
--   1. Solicita acceso al repositorio privado de esquema SQL.
--   2. Copia el archivo real `01_schema.sql` en `database/init/01_schema.sql`.
-- =============================================================================

CREATE DATABASE IF NOT EXISTS evaluacion_institucional_unal
  CHARACTER SET utf8mb4
  COLLATE utf8mb4_spanish_ci;

USE evaluacion_institucional_unal;

-- Ejemplo de tabla dimensional de referencia
CREATE TABLE IF NOT EXISTS sede (
  id INT(11) NOT NULL AUTO_INCREMENT,
  sede VARCHAR(100) NOT NULL,
  PRIMARY KEY (id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_spanish_ci;

-- Ejemplo de usuario de solo lectura (Defense-in-Depth)
-- CREATE USER IF NOT EXISTS 'dnppr_readonly'@'%' IDENTIFIED BY 'dnppr_readonly_2026';
-- GRANT SELECT ON evaluacion_institucional_unal.* TO 'dnppr_readonly'@'%';
-- FLUSH PRIVILEGES;
