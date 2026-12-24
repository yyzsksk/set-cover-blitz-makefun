import os
import sys
from sys import setrecursionlimit

setrecursionlimit(10000)

BIT = [1 << i for i in range(40)]


def solve_one(universe_size, masks, degrees):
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
    for index, mask in enumerate(ordered):
        field = 1 << (8 * index)
        rest = mask
        while rest:
            low = rest & -rest
            element = low.bit_length() - 1
            element_sets[element].append(index)
            counters[element] |= field
            rest ^= low
    blocked = []
    for candidates in element_sets:
        union_of_candidates = 0
        for index in candidates:
            union_of_candidates |= ordered[index]
        blocked.append(union_of_candidates)
    initial_packed = 0
    for index, size in enumerate(sizes):
        initial_packed += size << (8 * index)

    rarest = sorted(range(universe_size), key=degrees.__getitem__)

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
        # Every subset in a cover of this budget needs at least this gain:
        # the other budget-1 subsets gain at most the largest budget-1
        # gains between them.
        threshold = pop - (prefix - last)
        if threshold < 1:
            threshold = 1
        # Branch on the uncovered element with the fewest viable subsets,
        # checking the rarest few uncovered elements.
        candidates = None
        checked = 0
        for element in rarest:
            if not uncovered & BIT[element]:
                continue
            viable = [index for index in element_sets[element]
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
            if search(uncovered & ~ordered[index], budget - 1, child_packed):
                return True
        if failed.get(uncovered, -1) < budget:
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
        degrees = [0] * universe_size
        for _ in range(subset_count):
            size = numbers[position]
            position += 1
            mask = 0
            for element in numbers[position:position + size]:
                mask |= BIT[element]
                degrees[element] += 1
            position += size
            masks.append(mask)
        answers.append(str(solve_one(universe_size, masks, degrees)))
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
