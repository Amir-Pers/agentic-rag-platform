import os

import psycopg
from pgvector.psycopg import register_vector
from dotenv import load_dotenv


load_dotenv()


def get_connection():
    connection = psycopg.connect(
        dbname=os.environ["POSTGRES_DB"],
        user=os.environ["POSTGRES_USER"],
        password=os.environ["POSTGRES_PASSWORD"],
        host=os.environ["POSTGRES_HOST"],
        port=os.environ.get("POSTGRES_PORT", "5432"),
    )

    register_vector(connection)

    return connection
