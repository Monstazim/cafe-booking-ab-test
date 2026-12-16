"""Reproduce the synthetic cafe booking experiment and its A/B analysis."""
import argparse
import csv
from collections import Counter
import json
from math import erfc, sqrt
from pathlib import Path
import random

Z_95 = 1.959963984540054
ALPHA = 0.05

def generate(path):
    rng = random.Random(2026)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["user_id", "variant", "booked"])
        for i in range(1, 12001):
            group = "A" if rng.random() < 0.5 else "B"
            p = 0.10 if group == "A" else 0.125
            writer.writerow([f"U{i:05d}", group, int(rng.random() < p)])

def read_counts(path):
    counts, booked, seen = Counter(), Counter(), set()
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        expected = {"user_id", "variant", "booked"}
        if not reader.fieldnames or set(reader.fieldnames) != expected or len(reader.fieldnames) != 3:
            raise ValueError(f"Expected CSV columns: {', '.join(sorted(expected))}")
        for line, row in enumerate(reader, 2):
            user = (row["user_id"] or "").strip()
            if not user or user in seen or None in row:
                raise ValueError(f"Empty or duplicate ID or extra field at line {line}")
            group, conversion = row["variant"], row["booked"]
            if group not in ("A", "B") or conversion not in ("0", "1"):
                raise ValueError(f"Invalid variant or outcome at line {line}")
            seen.add(user)
            counts[group] += 1
            booked[group] += int(conversion)
    return tuple((booked[group], counts[group]) for group in ("A", "B"))

def wilson(success, n):
    p = success / n
    z2 = Z_95 ** 2
    center = (p + z2 / (2 * n)) / (1 + z2 / n)
    half = Z_95 * sqrt(p * (1 - p) / n + z2 / (4 * n ** 2)) / (1 + z2 / n)
    return max(0., center - half), min(1., center + half)

def analyze(counts):
    (sa, na), (sb, nb) = counts
    if not (0 <= sa <= na and 0 <= sb <= nb and na and nb):
        raise ValueError("Both groups must have valid nonzero denominators")
    pa, pb = sa / na, sb / nb
    n = na + nb
    pooled = (sa + sb) / n
    if min(na * pooled, na * (1-pooled), nb * pooled, nb * (1-pooled)) < 5:
        raise ValueError("Too few expected events or non-events for the z-test")
    z = (pb - pa) / sqrt(pooled * (1 - pooled) * (1 / na + 1 / nb))
    low_a, high_a = wilson(sa, na)
    low_b, high_b = wilson(sb, nb)
    delta = pb - pa
    lo = delta - sqrt((pb - low_b) ** 2 + (high_a - pa) ** 2)
    hi = delta + sqrt((high_b - pb) ** 2 + (pa - low_a) ** 2)
    chi2 = (na - nb) ** 2 / n
    return {
        "A": {"bookings": sa, "users": na, "conversion": pa},
        "B": {"bookings": sb, "users": nb, "conversion": pb},
        "difference_pp": delta * 100,
        "difference_ci95_pp": [lo * 100, hi * 100],
        "relative_uplift_pct": (pb / pa - 1) * 100 if pa else None,
        "z_statistic": z,
        "conversion_p_value": erfc(abs(z) / sqrt(2)),
        "srm_p_value": erfc(sqrt(chi2 / 2)),
    }

def write_report(result, path, source_note):
    a, b = result["A"], result["B"]
    lo, hi = result["difference_ci95_pp"]
    d, p, s = (result[k] for k in ("difference_pp", "conversion_p_value", "srm_p_value"))
    if s < ALPHA:
        verdict = "Есть сигнал о перекосе разбиения. Сначала проверить назначение групп и логи; результат теста пока не использовать для выката."
    elif p >= ALPHA:
        verdict = "Не получили достаточных данных против гипотезы о равенстве конверсий. Это не доказательство отсутствия эффекта."
    elif d < 0:
        verdict = "В этой выборке конверсия версии B ниже. Результат не поддерживает замену A на B."
    else:
        verdict = "В этой выборке конверсия версии B выше. Для реального запуска нужно проверить эффект на живом трафике и проконтролировать отмены и нагрузку."
    uplift = result["relative_uplift_pct"]
    uplift_text = "не определено при нулевой конверсии A" if uplift is None else f"{uplift:+.1f}% относительно A"
    path.write_text(f"""# A/B-тест формы бронирования кафе

{source_note}

**Вопрос:** повышает ли сокращённая форма B долю посетителей, завершивших бронирование, по сравнению с обычной формой A?

| Версия | Пользователи | Завершили бронь | Конверсия |
| --- | ---: | ---: | ---: |
| A | {a['users']} | {a['bookings']} | {a['conversion']:.2%} |
| B | {b['users']} | {b['bookings']} | {b['conversion']:.2%} |

- Разница B − A: **{d:+.2f} п.п.**, 95% ДИ: **[{lo:+.2f}; {hi:+.2f}] п.п.**
- Относительное изменение: **{uplift_text}**.
- Двусторонний z-тест равенства долей: p = **{p:.4g}**, α = 0,05.
- Проверка разбиения 50:50 (SRM, χ²): p = **{s:.4g}**. Отсутствие сигнала не доказывает качества рандомизации.

**Вывод.** {verdict}

95% ДИ Ньюкомба построен из двух интервалов Вильсона. Данные не позволяют оценить неявки, время обработки или выручку. Для реального эксперимента до старта зафиксировать минимально полезный эффект, объём выборки, длительность и защитные метрики; назначать вариант по стабильному ID пользователя, учитывать всех назначенных и не принимать решение при промежуточном просмотре p-value.
""", encoding="utf-8")

def plot(result, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 2.8), layout="constrained")
    lo, hi = result["difference_ci95_pp"]
    d = result["difference_pp"]
    ax.axvline(0, color="#64748b", linestyle="--", linewidth=1.2)
    ax.errorbar(d, 0, xerr=[[d-lo], [hi-d]], fmt="o", color="#176b5b",
                markersize=8, capsize=6, linewidth=2)
    ax.set_xlim(min(0,lo)-0.25, max(0,hi)+0.25)
    ax.set_ylim(-0.45, 0.55)
    ax.set_yticks([])
    ax.set_xlabel("Разница конверсий B − A, п.п.")
    ax.set_title(f"A/B-тест бронирования: {d:+.2f} п.п. (95% ДИ: {lo:+.2f}; {hi:+.2f})",
                 loc="left", fontsize=12, fontweight="bold")
    ax.grid(axis="x", alpha=0.16)
    ax.spines[["top", "right", "left"]].set_visible(False)
    fig.savefig(path, dpi=160, facecolor="white")
    plt.close(fig)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("output"))
    parser.add_argument("--input", type=Path, help="Analyze a user-level CSV rather than generating example data")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    source = args.input
    if source is None:
        source = args.out / "experiment.csv"
        generate(source)
        note = "**Учебный эксперимент.** Данные синтетические: генератор моделирует назначение 50:50 и вероятности брони 10% и 12,5%. Реального теста не было."
    else:
        note = "**Источник:** входной CSV. Происхождение данных и условия эксперимента нужно подтвердить отдельно."
    result = analyze(read_counts(source))
    (args.out / "metrics.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    write_report(result, args.out / "report.md", note)
    plot(result, args.out / "effect.png")
    print(f"Report: {args.out / 'report.md'}")

if __name__ == "__main__":
    main()
