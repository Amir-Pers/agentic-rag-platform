from text2sql.generator import generate_sql
from text2sql.schema import get_database_schema


if __name__ == "__main__":
    question = "لیست هتل‌های ۵ ستاره در تهران را بده"

    schema = get_database_schema()

    sql = generate_sql(
        question=question,
        schema=schema,
    )

    print("\nGenerated SQL:\n")
    print(sql)