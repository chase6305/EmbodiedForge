"""Select pressure-fit regressions independently of hand contact duration."""


def select(history, hand):
    """Track one other initial swish. Prefer a lost swish that later returns."""
    rows = [row["shots"] for row in history]
    if len(rows) < 3 or any(len(row) != len(rows[0]) for row in rows):
        raise ValueError("Incomplete pressure trajectory")
    available = [
        i
        for i, shot in enumerate(rows[0])
        if i != hand and shot["swish"] and shot["valid"]
    ]
    if not available:
        raise ValueError("No independent swish for the rim panel")

    def key(i):
        lost = sum(not row[i]["swish"] for row in rows[1:])
        recovered = rows[-1][i]["swish"] and rows[-1][i]["valid"]
        travel = max(
            abs(row[i]["free_radial_cm"] - rows[0][i]["free_radial_cm"])
            for row in rows[1:]
        )
        return (bool(lost), recovered, lost, travel, -i)

    return max(available, key=key)


def milestones(history, case):
    """Keep the step preceding each change, and every transition in or out."""
    scores = [row["shots"][case] for row in history]
    last = len(scores) - 1
    chosen = {0, 1, 2, last}
    for k in range(1, last + 1):
        if scores[k]["swish"] != scores[k - 1]["swish"]:
            chosen.update([k - 1, k, min(k + 1, last)])
    return [*sorted(chosen), None]


FIRST = -26
LAST = 20


def schedule(step):
    """The two clocks are local to different cases. Centre the events at zero."""
    for delta in range(FIRST, LAST + 1):
        if delta:
            yield delta, 1
        else:
            yield delta, 88 if step in (0, None) else 66
