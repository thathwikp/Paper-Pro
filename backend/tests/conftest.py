import os

# store.py connects at import time, so point it at a separate test table before anything imports it.
# Tests wipe this table; they never touch the real `chunks` table.
os.environ["PAPERPRO_TABLE"] = "chunks_test"
