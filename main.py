import os
import sys
from sys import setrecursionlimit

setrecursionlimit(10000)

BIT = [1 << i for i in range(40)]


def solve_one(universe_size, masks):
    full = (1 << universe_size) - 1
    unique = set(masks)
    unique.discard(0)
    if full in unique:
        return 1
    union = 0
    for mask in unique:
        union |= mask
    if union != full:
        return -1

    # Largest subsets first.
    ordered = sorted(unique, key=int.bit_count, reverse=True)
    sizes = [mask.bit_count() for mask in ordered]
    max_size = sizes[0]
    subset_count = len(ordered)

    # For each element: the subsets containing it, the union of those
    # subsets, and a packed counter that decrements the gain of every
    # subset containing the element.  Gains for all subsets live in one
    # integer, one byte per subset, so bound calculations read them with
    # a single to_bytes call instead of recounting every subset.
    element_sets = [[] for _ in range(universe_size)]
    counters = [0] * universe_size
    blocked = [0] * universe_size
    initial_packed = 0
    for index, mask in enumerate(ordered):
        field = 1 << (8 * index)
        initial_packed += sizes[index] * field
        rest = mask
        while rest:
            low = rest & -rest
            element = low.bit_length() - 1
            element_sets[element].append(index)
            counters[element] |= field
            blocked[element] |= mask
            rest ^= low

    degrees = [len(candidates) for candidates in element_sets]
    rarest = sorted(range(universe_size), key=degrees.__getitem__)
    rarest_candidates = [(BIT[element], element_sets[element])
                         for element in rarest]

    # Greedy upper bound, reading gains from the packed counter.
    uncovered = full
    packed = initial_packed
    upper = 0
    while uncovered:
        gains = packed.to_bytes(subset_count, "little")
        index = gains.index(max(gains))
        gain = ordered[index] & uncovered
        uncovered &= ~ordered[index]
        while gain:
            low = gain & -gain
            packed -= counters[low.bit_length() - 1]
            gain ^= low
        upper += 1

    # Counting lower bound: the largest subsets' sizes must reach the
    # universe size.  Packing lower bound: elements no two of which can
    # share a subset each need their own subset.
    total = 0
    lower = 0
    for size in sizes:
        total += size
        lower += 1
        if total >= universe_size:
            break
    packing = 0
    remaining = full
    for element in rarest:
        if remaining & BIT[element]:
            packing += 1
            remaining &= ~blocked[element]
            if not remaining:
                break
    if packing > lower:
        lower = packing
    if lower >= upper:
        return upper

    # Beam search for a better incumbent: keep the widest few uncovered
    # masks with the fewest elements left after each subset, branching on
    # a rare uncovered element.  A tighter upper bound means the proof
    # below only has to rule out one fewer subset than a cover that
    # usually already is optimal.
    width = 24 if upper - lower >= 2 else 12
    states = {full}
    depth = 0
    while states and depth < upper - 1:
        next_states = set()
        for uncovered in states:
            for bit, candidates in rarest_candidates:
                if uncovered & bit:
                    break
            for index in candidates:
                next_states.add(uncovered & ~ordered[index])
        depth += 1
        if 0 in next_states:
            upper = depth
            break
        states = set(sorted(next_states, key=int.bit_count)[:width])
    if lower >= upper:
        return upper

    failed = {}

    def search(uncovered, budget, packed):
        if not uncovered:
            return True
        if failed.get(uncovered, -1) >= budget:
            return False
        pop = uncovered.bit_count()
        if pop > budget * max_size:
            failed[uncovered] = budget
            return False
        # Top-gains bound: the budget largest gains must reach the number
        # of uncovered elements.  Gains are bytes, so counting how many
        # subsets have each gain value finds the largest ones without a
        # full sort.
        gains = packed.to_bytes(subset_count, "little")
        need = budget
        prefix = 0
        last = 0
        value = max(gains)
        while need and value:
            count = gains.count(value)
            if count:
                take = count if count < need else need
                prefix += take * value
                need -= take
                last = value
            value -= 1
        if prefix < pop:
            failed[uncovered] = budget
            return False
        if budget == 1:
            return True
        # Packing bound, abandoning as soon as it exceeds the budget.
        packing = 0
        remaining = uncovered
        while remaining:
            element = (remaining & -remaining).bit_length() - 1
            packing += 1
            if packing > budget:
                failed[uncovered] = budget
                return False
            remaining &= ~blocked[element]
        # Every subset in a cover of this budget needs at least this gain:
        # the other budget-1 subsets gain at most the largest budget-1
        # gains between them.
        threshold = pop - (prefix - last)
        if threshold < 1:
            threshold = 1
        # Branch on the uncovered element with the fewest viable subsets,
        # checking the rarest few uncovered elements.  With a threshold
        # of one every subset containing the element is viable, so the
        # rarest uncovered element already branches least.
        candidates = None
        checked = 0
        for bit, element_candidates in rarest_candidates:
            if not uncovered & bit:
                continue
            if threshold <= 1:
                candidates = list(element_candidates)
                break
            viable = [index for index in element_candidates
                      if gains[index] >= threshold]
            if not viable:
                failed[uncovered] = budget
                return False
            if candidates is None or len(viable) < len(candidates):
                candidates = viable
                if len(viable) <= 1:
                    break
            checked += 1
            if checked >= 4:
                break
        candidates.sort(key=gains.__getitem__, reverse=True)
        seen_gains = []
        for index in candidates:
            gain = ordered[index] & uncovered
            dominated = False
            for seen in seen_gains:
                if gain | seen == seen:
                    dominated = True
                    break
            if dominated:
                continue
            seen_gains.append(gain)
            child_packed = packed
            rest = gain
            while rest:
                low = rest & -rest
                child_packed -= counters[low.bit_length() - 1]
                rest ^= low
            if search(uncovered ^ gain, budget - 1, child_packed):
                return True
        failed[uncovered] = budget
        return False

    # Find a cover, then ask for one fewer and prove it impossible.
    answer = upper
    while answer > lower:
        if search(full, answer - 1, initial_packed):
            answer -= 1
        else:
            break
    return answer


def solve(data):
    numbers = list(map(int, data.split()))
    if not numbers:
        return ""
    position = 1
    answers = []
    for _ in range(numbers[0]):
        universe_size = numbers[position]
        subset_count = numbers[position + 1]
        position += 2
        masks = []
        for _ in range(subset_count):
            size = numbers[position]
            position += 1
            mask = 0
            for element in numbers[position:position + size]:
                mask |= BIT[element]
            position += size
            masks.append(mask)
        answers.append(str(solve_one(universe_size, masks)))
    return "\n".join(answers) + "\n"


def main():
    if os.path.isdir("/input"):
        name = os.listdir("/input")[0]
        with open("/input/" + name, "rb") as handle:
            data = handle.read()
        result = solve(data)
        stem = name[:-3] if name.endswith(".in") else name
        with open("/output/" + stem + ".out", "w") as handle:
            handle.write(result)
    else:
        sys.stdout.write(solve(sys.stdin.buffer.read()))


if __name__ == "__main__":
    main()
