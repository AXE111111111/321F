"""Build the supplementary TeX rows from the full-precision CSVs."""

import csv


def run(out):
    def read(name):
        with (out / name).open(encoding="utf-8") as f:
            return list(csv.DictReader(f))

    rows = read("bench_convergence.csv")
    with (out / "orders.tex").open("w", encoding="ascii") as f:
        for axis in ("space", "time"):
            if axis == "time":
                print(r"\addlinespace[5pt]", file=f)
            for i in range(5):
                z = [r for r in rows if r["axis"] == axis]
                x = [axis.title() if not i else ""]
                x += [z[i]["N"], z[i]["M"]]
                for m in ("LF", "MP", "FV"):
                    row = [r for r in z if r["method"] == m][i]
                    v = float(row["max_error"])
                    a, b = f"{v:.3e}".split("e")
                    val = a + r"\times 10^{" + str(int(b)) + "}"
                    p = f"{float(row['pair_order']):.3f}" if i else "--"
                    x.extend(["$" + val + "$", p])
                print(" & ".join(x) + r"\\", file=f)
