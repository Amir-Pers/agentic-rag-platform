from text2sql.pipeline import run_text2sql


if __name__ == "__main__":
    question = "هتل‌های ۵ ستاره تهران را نشان بده"

    print("\nQuestion:")
    print(question)

    print("\nResult:")
    result = run_text2sql(question)

    print(result)