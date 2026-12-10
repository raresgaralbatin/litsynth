"""Generate a small synthetic Scopus-format corpus for the bibliometrics regression test.

All names, titles and journals are invented. Three "schools" of cited works give the
coupling network three clusters; later papers cite earlier corpus papers, so the main
path analysis has an internal citation DAG; several references have more than one
author, separated by ';' as in Scopus exports.
"""

import random
import sys
from pathlib import Path

import pandas as pd

rng = random.Random(7)

SCHOOLS = {
    "A": ["attention", "immersion", "absorption", "concentration", "awareness"],
    "B": ["motivation", "autonomy", "reward", "goal", "interest"],
    "C": ["learning", "game", "education", "skill", "practice"],
}
SURNAMES = ["Arden", "Bexley", "Corran", "Dunmore", "Elstow", "Farrow", "Garside", "Halloran",
            "Ingram", "Jessop", "Kellow", "Lanyon", "Marlow", "Nesbit", "Orwin", "Penrose",
            "Quayle", "Rennard", "Sallis", "Tarrant", "Upfield", "Varley", "Wexford", "Yardley"]
JOURNALS = ["Journal of Synthetic Psychology", "Synthetic Learning Review",
            "Annals of Invented Studies"]


def initials() -> str:
    return "".join(f"{rng.choice('ABCDEFGHJKLMNPRST')}." for _ in range(rng.randint(1, 2)))


def author() -> str:
    return f"{rng.choice(SURNAMES)} {initials()}"


def title(school: str, n: int) -> str:
    words = rng.sample(SCHOOLS[school], 3)
    return f"The role of {words[0]} and {words[1]} in {words[2]} study {n}"


# Cited works outside the corpus: 10 per school, some with two or three authors.
classics = {}
for school in SCHOOLS:
    works = []
    for i in range(10):
        authors = "; ".join(author() for _ in range(rng.choice([1, 1, 2, 3])))
        year = rng.randint(1960, 1995)
        ref = (f"{authors}, {title(school, 100 + i).replace('study', 'classic')}, "
               f"{rng.choice(JOURNALS)}, {rng.randint(1, 40)}, {rng.randint(1, 4)}, "
               f"pp. {rng.randint(1, 200)}-{rng.randint(201, 400)}, ({year})")
        works.append(ref)
    classics[school] = works

rows = []
corpus_refs = {s: [] for s in SCHOOLS}   # citable corpus papers per school
for i in range(45):
    school = "ABC"[i % 3]
    year = 2000 + i // 4
    first = author()
    authors = "; ".join([first] + [author() for _ in range(rng.randint(0, 2))])
    t = title(school, i)
    journal = rng.choice(JOURNALS)

    own = rng.sample(classics[school], rng.randint(5, 7))
    other = rng.sample(classics["ABC"[(i + 1) % 3]], rng.randint(0, 2))
    internal = rng.sample(corpus_refs[school], min(len(corpus_refs[school]), rng.randint(1, 2)))
    refs = own + other + internal
    rng.shuffle(refs)

    words = SCHOOLS[school]
    abstract = (f"We examine {words[0]}, {words[1]} and {words[2]} in a sample of "
                f"{rng.randint(50, 400)} participants. {words[3].capitalize()} predicted "
                f"{words[4]}.")
    rows.append({
        "Authors": authors, "Title": t, "Year": year, "Source title": journal,
        "Cited by": rng.randint(0, 300), "DOI": f"10.99999/synthetic.{i:03d}",
        "EID": f"2-s2.0-9{i:010d}", "Abstract": abstract, "References": "; ".join(refs),
    })
    corpus_refs[school].append(f"{first}, {t}, {journal}, {rng.randint(1, 40)}, (year_placeholder)"
                               .replace("year_placeholder", str(year)))

# Edge cases: no references, no abstract, no citation count, an exact EID duplicate.
rows[5]["References"] = None
rows[8]["Abstract"] = None
rows[11]["Cited by"] = None
rows.append(dict(rows[20]))

frame = pd.DataFrame(rows).sort_values("Cited by", ascending=False, na_position="last",
                                       kind="mergesort")
out = Path(sys.argv[1])
frame.to_csv(out, index=False)
print(f"{len(frame)} rows -> {out}")
