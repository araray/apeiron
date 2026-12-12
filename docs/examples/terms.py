"""Eight visible dimensions for the field notes exercise. Reads one chunk."""
import math
import re
import sys

TERMS = ("ice", "ocean", "salt", "river", "soil", "rain", "forest", "cloud")


def embed(text):
    words = re.findall("[a-z]+", text.lower())
    counts = [words.count(term) for term in TERMS]
    norm = math.sqrt(sum(n * n for n in counts))
    if not norm:
        raise ValueError("Include at least one of " + ", ".join(TERMS))
    return [n / norm for n in counts]


if __name__ == "__main__":
    print(*embed(sys.stdin.read()))
