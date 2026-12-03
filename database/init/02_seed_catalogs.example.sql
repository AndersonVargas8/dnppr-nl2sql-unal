-- =============================================================================
-- SEMILLAS DE CATÁLOGOS OFICIALES (ARCHIVO ESQUELETO)
-- =============================================================================
-- Los catálogos oficiales completos (sedes, facultades, programas, modalidades
-- de acceso, causales de bloqueo, etc.) se encuentran en el repositorio privado.
--
-- Para desplegar localmente:
--   1. Solicita acceso al repositorio privado de esquema SQL.
--   2. Copia el archivo real `02_seed_catalogs.sql` en `database/init/02_seed_catalogs.sql`.
-- =============================================================================

USE evaluacion_institucional_unal;

-- Ejemplo de inserción de catálogo dimensional
INSERT IGNORE INTO sede (id, sede) VALUES
  (1, 'Bogotá'),
  (2, 'Medellín');
