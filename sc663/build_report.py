"""Fill sc663/report_template.md with the generated tables; writes reports/sc663_pilot.md."""
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
TABLES = os.path.join(HERE, "results", "tables")


def table(m):
    with open(os.path.join(TABLES, m.group(1) + ".md")) as fh:
        return fh.read().rstrip("\n")


with open(os.path.join(HERE, "report_template.md")) as fh:
    text = re.sub(r"\{\{(\w+)\}\}", table, fh.read())
out = os.path.join(os.path.dirname(HERE), "reports", "sc663_pilot.md")
with open(out, "w") as fh:
    fh.write(text)
print("wrote", out)
