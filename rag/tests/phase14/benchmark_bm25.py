"""
BM25 Retrieval Benchmark.

This benchmark measures the current BM25 retrieval latency against
the real Persian RAG questions used by the manual inspection script.

Run with:

    python -m rag.tests.phase14.benchmark_bm25

Output:

    rag/tests/phase14/output/benchmark_bm25.txt
"""

from datetime import datetime
from pathlib import Path
from statistics import mean
from time import perf_counter

from rag.retrieval.bm25 import retrieve_bm25


QUESTIONS: dict[int, str] = {
    1: "هتل اسپیناس پالاس در چه منطقه‌ای از تهران واقع شده است؟",
    2: "تعداد طبقات و کل اتاق‌های هتل اسپیناس پالاس تهران چقدر است؟",
    3: "کدام هتل‌ها در شهرهای ساحلی واقع شده‌اند و خدمات مجموعه ورزشی آبی ارائه می‌دهند؟",
    4: "آیا در هتل قصر طلایی مشهد، سرویس صبحانه برای تمامی مهمانان ثبت‌شده در رزرو رایگان است؟ ساعت سرو صبحانه در این هتل چگونه است؟",
    5: "بر اساس بخش «موقعیت مکانی»، هتل عباسی اصفهان چه فاصله‌ای تا میدان نقش جهان دارد؟",
    6: "نام دقیق سرآشپز اجرایی رستوران فرانسوی هتل اسپیناس پالاس چیست؟",
    7: "در هتل درویشی مشهد، استعمال دخانیات در چه بخش‌هایی مجاز است و در صورت تخلف چه جریمه‌ای اعمال می‌شود؟",
    8: "ساعت استاندارد ورود و خروج در هتل برج العرب دبی چه ساعتی است و فرایند پذیرش مهمانان چگونه انجام می‌شود؟",
    9: "کدام هتل‌ها (غیر از هتل اسپیناس پالاس) دارای سالن‌های همایش و جلسات برای برگزاری رویدادهای تجاری هستند؟",
    10: "شرایط لغو رزرو در هتل هیلتون استانبول در مناسبت‌های خاص (مانند سال نو میلادی) چه تغییری می‌کند؟",
    11: "در هتل داریوش کیش، چه نوع واحدهای اقامتی (اتاق‌ها و سوئیت‌ها) ارائه می‌شود و طراحی معماری آن از چه الگویی پیروی کرده است؟",
}

TOP_K = 10
WARMUP_RUNS = 1
MEASURED_RUNS = 3

OUTPUT_DIR = Path(__file__).parent / "output"
OUTPUT_FILE = OUTPUT_DIR / "benchmark_bm25.txt"


def _run_query(query: str) -> tuple[float, int, list[int]]:
    start = perf_counter()

    results = retrieve_bm25(
        query=query,
        top_k=TOP_K,
    )

    elapsed_ms = (perf_counter() - start) * 1000

    result_ids = [
        result["id"]
        for result in results
    ]

    return elapsed_ms, len(results), result_ids


def run_benchmark() -> None:
    output_lines: list[str] = []

    output_lines.append("=" * 80)
    output_lines.append(" BM25 RETRIEVAL BENCHMARK ")
    output_lines.append(
        f" Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"
    )
    output_lines.append("=" * 80)

    output_lines.append("\n[Configuration]")
    output_lines.append(f"Questions      : {len(QUESTIONS)}")
    output_lines.append(f"Top K          : {TOP_K}")
    output_lines.append(f"Warmup Runs    : {WARMUP_RUNS}")
    output_lines.append(f"Measured Runs  : {MEASURED_RUNS}")

    all_timings: list[float] = []

    for question_id, query in QUESTIONS.items():
        for _ in range(WARMUP_RUNS):
            retrieve_bm25(
                query=query,
                top_k=TOP_K,
            )

        timings: list[float] = []
        result_count = 0
        result_ids: list[int] = []

        for _ in range(MEASURED_RUNS):
            elapsed_ms, count, ids = _run_query(query)

            timings.append(elapsed_ms)
            result_count = count
            result_ids = ids

        all_timings.extend(timings)

        output_lines.append("\n" + "-" * 80)
        output_lines.append(f"Question #{question_id}")
        output_lines.append(f"Query          : {query}")
        output_lines.append(f"Result Count   : {result_count}")
        output_lines.append(
            f"Result IDs     : {result_ids}"
        )
        output_lines.append(
            "Timings (ms)   : "
            + ", ".join(f"{value:.3f}" for value in timings)
        )
        output_lines.append(
            f"Average (ms)   : {mean(timings):.3f}"
        )

    output_lines.append("\n" + "=" * 80)
    output_lines.append(" [Summary] ")
    output_lines.append("=" * 80)

    output_lines.append(
        f"Total measured runs : {len(all_timings)}"
    )
    output_lines.append(
        f"Average latency     : {mean(all_timings):.3f} ms"
    )
    output_lines.append(
        f"Minimum latency     : {min(all_timings):.3f} ms"
    )
    output_lines.append(
        f"Maximum latency     : {max(all_timings):.3f} ms"
    )

    full_output = "\n".join(output_lines)

    print(full_output)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    with open(OUTPUT_FILE, "w", encoding="utf-8") as file:
        file.write(full_output)

    print(
        f"\n[+] Benchmark output successfully saved to: "
        f"{OUTPUT_FILE}"
    )


if __name__ == "__main__":
    run_benchmark()