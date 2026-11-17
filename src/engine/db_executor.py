"""
Ejecutor Relacional de Solo Lectura en MariaDB (`src/engine/db_executor.py`).
Implementa el requisito RF-08 y la política Defense-in-Depth (RNF-05):
- Conecta exclusivamente mediante el usuario `dnppr_readonly` (solo permiso SELECT).
- Impone `read_timeout=15` segundos para prevenir consultas de denegación de servicio.
- Serializa de forma determinista tipos nativos de MariaDB (`Decimal`, `date`, `datetime`,
  `bytes` de columnas `BIT(1)`) a tipos primitivos compatibles con JSON.
"""

from datetime import date, datetime, time
from decimal import Decimal
from typing import Any, Dict, List, Optional, Tuple

import pymysql
import pymysql.cursors

from src.core.config import settings


class MariaDBReadOnlyExecutor:
    """
    Cliente de ejecución SQL de solo lectura sobre la instancia MariaDB (`evaluacion_institucional_unal`).
    """

    def __init__(
        self,
        host: str = settings.MARIADB_HOST,
        port: int = settings.MARIADB_PORT,
        database: str = settings.MARIADB_DATABASE,
        user: str = settings.MARIADB_READONLY_USER,
        password: str = settings.MARIADB_READONLY_PASSWORD,
        read_timeout: int = 15,
        connect_timeout: int = 10,
    ) -> None:
        self.host = host
        self.port = port
        self.database = database
        self.user = user
        self.password = password
        self.read_timeout = read_timeout
        self.connect_timeout = connect_timeout

    @staticmethod
    def serialize_value(val: Any) -> Any:
        """
        Convierte valores devueltos por `pymysql` (`Decimal`, `date`, `datetime`, `bytes` de `BIT(1)`)
        en tipos primitivos serializables en JSON (`float`, `int`, `str`, `bool`, `None`).
        """
        if val is None:
            return None
        if isinstance(val, Decimal):
            # Si es entero exacto devolver int, de lo contrario float redondeado a 4 decimales
            if val == val.to_integral_value():
                return int(val)
            return round(float(val), 4)
        if isinstance(val, (datetime, date, time)):
            return val.isoformat()
        if isinstance(val, (bytes, bytearray)):
            # Columnas BIT(1) en MariaDB/PyMySQL retornan b'\x00' o b'\x01'
            if len(val) == 1:
                return int(val[0])
            try:
                return val.decode("utf-8")
            except UnicodeDecodeError:
                return int.from_bytes(val, byteorder="big")
        if isinstance(val, float):
            return round(val, 4)
        return val

    def _get_connection(self) -> pymysql.connections.Connection:
        """Abre una conexión en modo de solo lectura con `read_timeout=15`s."""
        return pymysql.connect(
            host=self.host,
            port=self.port,
            user=self.user,
            password=self.password,
            database=self.database,
            charset="utf8mb4",
            read_timeout=self.read_timeout,
            write_timeout=self.read_timeout,
            connect_timeout=self.connect_timeout,
            autocommit=True,
        )

    def execute_query(
        self, sql: str, params: Optional[Any] = None
    ) -> Tuple[List[str], List[Dict[str, Any]]]:
        """
        Ejecuta una sentencia `SELECT` auditada y devuelve `(columns, rows)`
        con todos los valores serializados para JSON.
        """
        conn = self._get_connection()
        try:
            with conn.cursor() as cur:
                if params is not None:
                    cur.execute(sql, params)
                else:
                    cur.execute(sql)
                columns: List[str] = (
                    [desc[0] for desc in cur.description] if cur.description else []
                )
                raw_rows = cur.fetchall() if cur.description else ()
                rows: List[Dict[str, Any]] = []
                for raw_row in raw_rows:
                    row_dict = {
                        col: self.serialize_value(val)
                        for col, val in zip(columns, raw_row)
                    }
                    rows.append(row_dict)
                return columns, rows
        finally:
            conn.close()
