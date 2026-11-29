"""Render manuscript tables at body size without geometric text scaling."""
import re


def header_cell(value):
    if value == "Schedule / decoder":
        return r"\begin{tabular}[t]{@{}l@{}}Schedule /\\decoder\end{tabular}"
    if value == "Best fixed (post hoc)":
        return r"\begin{tabular}[t]{@{}r@{}}Best fixed\\(post hoc)\end{tabular}"
    if "$" in value or "\\" in value:
        return value
    words = value.split()
    return (r"\begin{tabular}[t]{@{}r@{}}" + r"\\".join(words) + r"\end{tabular}"
            if len(words) > 1 else value)


def deduplicate_noiseless_rows(rows):
    """Collapse only identical zero-rate controls; reject inconsistent baselines."""
    zero = [row for row in rows if float(row[1]) == 0]
    assert zero and all(row[1:] == zero[0][1:] for row in zero), "Noiseless baselines differ"
    return [["No perturbation", *zero[0][1:]], *[row for row in rows if float(row[1]) != 0]]


def stacked_uncertainty(value):
    match = re.fullmatch(r"\$([^$]+) \\pm ([^$]+)\$", value.strip())
    if not match:
        return value
    return (r"\begin{tabular}[t]{@{}r@{}}$" + match[1] + "$" + r"\\$\pm "
            + match[2] + r"$\end{tabular}")


def render(caption, label, columns, rows):
    count = len(columns)
    assert all(len(row) == count for row in rows), label
    if count >= 5:
        caption += r" Stacked entries show the mean above $\pm$ SD."
    wide = False
    numeric_key = columns[0].startswith(("Baseline", "Sequences", "$r$", "Noise"))
    first_width = 0.09 if numeric_key else 0.27 if count >= 5 else 0.35
    first = r">{\raggedright\arraybackslash}p{" + f"{first_width:.2f}" + r"\linewidth}"
    spec = first + "r" * (count - 1)
    if len(columns) == 4 and columns[1] == "Cue condition":
        spec = (r">{\raggedright\arraybackslash}p{0.18\linewidth}"
                r">{\raggedright\arraybackslash}p{0.31\linewidth}rr")
    if len(columns) == 4 and columns[1] == "Setting":
        spec = (r">{\raggedright\arraybackslash}p{0.09\linewidth}"
                r">{\raggedright\arraybackslash}p{0.25\linewidth}rr")
    if numeric_key and columns[1] in {"Condition", "Architecture"}:
        spec = first + r">{\raggedright\arraybackslash}p{0.20\linewidth}" + "r" * (count - 2)
    display_columns = list(columns)
    if columns[0].startswith(("Baseline", "Sequences")):
        display_columns[0] = "$M$"
    heads = " & ".join(header_cell(c) for c in display_columns) + r" \\"
    lines = [r"\begin{landscape}"] if wide else []
    lines += [r"\begingroup", r"\setlength{\tabcolsep}{3pt}",
              r"\begin{longtable}{@{}" + spec + r"@{}}",
              r"\caption{" + caption + "}", r"\label{" + label + r"}\\",
              r"\toprule", heads, r"\midrule", r"\endfirsthead",
              r"\multicolumn{" + str(count) + r"}{l}{Table~\thetable\ continued}\\",
              r"\toprule", heads, r"\midrule", r"\endhead",
              r"\midrule", r"\multicolumn{" + str(count) + r"}{r}{Continued on next page}\\",
              r"\endfoot", r"\bottomrule", r"\endlastfoot"]
    for row in rows:
        cells = [stacked_uncertainty(value) if count >= 5 else value for value in row]
        lines.append(" & ".join(cells) + r" \\")
    lines += [r"\end{longtable}", r"\endgroup"]
    if wide:
        lines += [r"\end{landscape}"]
    return "\n".join(lines) + "\n"
