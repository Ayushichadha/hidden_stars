"""Exact checks for the 10 by 10 sign discrepancy ceiling. Python 3.10+."""
from itertools import product

N = 10
CUBE = range(1 << N)


def antipodal_ball(center):
    """Bit x of the result marks coverage of sign pattern x at radius two."""
    return sum(1 << x for x in CUBE if (x ^ center).bit_count() in (0, 1, 2, 8, 9, 10))


def check_cover():
    # Negate columns so the first row is all positive. Flip the sign of
    # the second row to minimize weight, then permute its ones to low bits.
    # These operations preserve equal parity and all union cardinalities.
    balls = [antipodal_ball(x) for x in CUBE]
    first = balls[0]
    assert first.bit_count() == 112
    pair_max = triple_max = 0
    for distance in (0, 2, 4):
        second = balls[(1 << distance) - 1]
        pair = first | second
        pair_max = max(pair_max, pair.bit_count())
        # Include all even-weight third rows, including duplicates.
        triple = max((pair | balls[r]).bit_count() for r in CUBE if r.bit_count() % 2 == 0)
        triple_max = max(triple_max, triple)
        print(f"Distance {distance}: pair union {pair.bit_count()}, largest triple union {triple}")
    assert pair_max == 212 and triple_max == 302

    def upper(size):
        if size == 0:
            return 0
        if size == 1:
            return first.bit_count()
        if size == 2:
            return pair_max
        return triple_max + (size - 3) * (pair_max - first.bit_count())

    bound = max(upper(i) + upper(N-i) for i in range(N+1))
    assert bound < len(CUBE)
    print(f"Coverage upper bound for ten row pairs: {bound} of {len(CUBE)}")


def check_witness():
    # Every initial triple, followed by two additional distinct rows.
    rows = [p + (1,) * 7 for p in product((-1, 1), repeat=3)]
    rows.extend([(1,) * 9 + (-1,), (1,) * 8 + (-1, 1)])
    assert len(set(rows)) == N and all(len(row) == N for row in rows)
    # Check via direct inner products, independently of the ball calculation.
    values = [max(abs(sum(a*b for a, b in zip(row, x))) for row in rows)
              for x in product((-1, 1), repeat=N)]
    assert len(values) == len(CUBE) and min(values) == 4
    print(f"Witness discrepancy: {min(values)} over {len(values)} signings")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Enable assertions to run the checks.")
    check_cover()
    check_witness()
