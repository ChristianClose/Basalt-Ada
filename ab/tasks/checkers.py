"""Automatic pass/fail checkers for the A/B test set (section 2 of the tuning spec).

Scored by CODE only — never by the model under test (spec rule).

- code tasks: the model's function is extracted, placed in solution.py next to a test file,
  and run in a throwaway subprocess (spec: "Run generated code only in a throwaway folder").
- tool tasks: the response's tool_calls (or a JSON fallback from the content) must match the
  expected function name and argument constraints.
- longctx tasks: a deterministic ~100k-token filler corpus carries one unique fact; the answer
  must match one of the accepted forms exactly (after normalization).
"""

import random
import re

# ---------------------------------------------------------------------------
# Code-task tests. Each entry is a standalone python file; it imports `solution`
# (the model's extracted code) and exits non-zero on the first failure.
# ---------------------------------------------------------------------------

CODE_TESTS = {
    "code_top_k_words": r'''
import sys
from solution import top_k_words

def toks(ws):
    out = []
    for t in ws:
        w = t.strip("_.-!?,.;:'\"()[]{}")
        if w:
            out.append(w)
    return out

assert top_k_words("the cat and the dog and the fish", 2) == [("the", 3), ("and", 2)], top_k_words("the cat and the dog and the fish", 2)
assert top_k_words("b b a a", 2) == [("b", 2), ("a", 2)], "tie-break by first appearance"
assert top_k_words("Hello, world!! Hello.", 1) == [("hello", 2)], top_k_words("Hello, world!! Hello.", 1)
assert top_k_words("abc", 0) == []
r = top_k_words("a b c", 10)
assert r == [("a", 1), ("b", 1), ("c", 1)], r
assert top_k_words("", 3) == []
assert top_k_words("it's a well-known fact well", 1) and top_k_words("it's a well-known fact well", 1)[0][0] in ("it's", "well-known"), "internal apostrophes/hyphens kept"
print("ok")
''',
    "code_merge_intervals": r'''
from solution import merge_intervals

assert merge_intervals([[1, 3], [2, 4]]) == [[1, 4]], merge_intervals([[1, 3], [2, 4]])
assert merge_intervals([[1, 2], [2, 3]]) == [[1, 3]], "touching intervals merge"
assert merge_intervals([[3, 4], [1, 2]]) == [[1, 2], [3, 4]], "unsorted input"
assert merge_intervals([]) == []
assert merge_intervals([[1, 5], [2, 3], [4, 6]]) == [[1, 6]]
assert merge_intervals([[1, 2], [3, 4], [4, 5]]) == [[1, 2], [3, 5]], "chain"
assert merge_intervals([[5, 6], [1, 2], [3, 4]]) == [[1, 2], [3, 4], [5, 6]]
print("ok")
''',
    "code_roman": r'''
from solution import to_roman, from_roman

assert to_roman(1994) == "MCMXCIV", to_roman(1994)
assert to_roman(3999) == "MMMCMXCIX"
assert to_roman(1) == "I"
assert to_roman(4) == "IV"
assert to_roman(9) == "IX"
assert to_roman(40) == "XL"
assert to_roman(90) == "XC"
assert to_roman(400) == "CD"
assert to_roman(900) == "CM"
assert from_roman("MCMXCIV") == 1994
assert from_roman("mcmxciv") == 1994, "lowercase accepted"
assert from_roman("MMMCMXCIX") == 3999
for n in [1, 4, 9, 14, 40, 90, 144, 400, 900, 1994, 2026, 3008, 3999]:
    assert from_roman(to_roman(n)) == n, n
print("ok")
''',
    "code_fib": r'''
import time
from solution import fib

assert fib(0) == 0
assert fib(1) == 1
assert fib(10) == 55
assert fib(50) == 12586269025
t0 = time.time()
v = fib(90)
dt = time.time() - t0
assert v == 2880067194370816120, v
assert dt < 1.0, f"fib(90) took {dt:.2f}s"
print("ok")
''',
    "code_is_balanced": r'''
from solution import is_balanced

assert is_balanced("([])") is True
assert is_balanced("([)]") is False
assert is_balanced("") is True
assert is_balanced("{[()]}") is True
assert is_balanced("(") is False
assert is_balanced("((()))") is True
assert is_balanced("a(b[c]d)e") is True
assert is_balanced(")((") is False
print("ok")
''',
    "code_flatten": r'''
from solution import flatten

assert flatten([1, [2, 3]]) == [1, 2, 3]
assert flatten([[[]], [1]]) == [1]
assert flatten([]) == []
assert flatten([1, [2, [3, [4, [5]]]]]) == [1, 2, 3, 4, 5]
assert flatten([[], []]) == []
assert flatten(["a", ["b", ["c"]]]) == ["a", "b", "c"]
assert flatten([[1], 2, [3]]) == [1, 2, 3]
print("ok")
''',
    "code_insert_index": r'''
from solution import insert_index

assert insert_index([1, 3, 5, 7], 4) == 2
assert insert_index([1, 3, 5], 5) == 2
assert insert_index([], 3) == 0
assert insert_index([2, 2, 2], 2) == 0, "duplicates: leftmost"
assert insert_index([1, 2, 3], 0) == 0
assert insert_index([1, 2, 3], 9) == 3
assert insert_index([1, 1, 2, 3], 1) == 0
print("ok")
''',
    "code_rle": r'''
from solution import rle_encode, rle_decode

assert rle_encode("aaabb") == "a3b2", rle_encode("aaabb")
assert rle_encode("abc") == "abc"
assert rle_encode("aab") == "a2b"
assert rle_encode("") == ""
assert rle_decode("a3b2") == "aaabb"
assert rle_decode("abc") == "abc"
assert rle_decode("") == ""
for s in ["a", "aa", "abc", "hellooo w".replace(" ", ""), "zz" + "z" * 8, "abcdefghijklmnop"]:
    assert rle_decode(rle_encode(s)) == s, s
print("ok")
''',
    "code_group_anagrams": r'''
from solution import group_anagrams

def norm(g):
    # The task prompt is ambiguous about GROUP order: its example shows first-occurrence
    # order while its stated rule ("ordered by their first element's lowercase value")
    # implies alphabetical. Accept either convention; membership, within-group casing
    # and within-group sorting stay strictly checked.
    return sorted((sorted(grp, key=lambda w: (w.lower(), w)) for grp in g),
                  key=lambda grp: grp[0].lower())

assert norm(group_anagrams(["eat", "tea", "tan", "nat", "car"])) == norm([["eat", "tea"], ["nat", "tan"], ["car"]]), group_anagrams(["eat", "tea", "tan", "nat", "car"])
assert norm(group_anagrams(["Eat", "eat"])) == norm([["Eat", "eat"]]), "original casing preserved"
assert group_anagrams([]) == []
assert group_anagrams(["a"]) == [["a"]]
assert norm(group_anagrams(["abc", "bca", "xyz"])) == norm([["abc", "bca"], ["xyz"]])
g = group_anagrams(["Ban", "man", "Nam"])
assert norm(g) == norm([["Ban"], ["man", "Nam"]]), g   # "ban" is NOT an anagram of "man"
print("ok")
''',
    "code_spiral": r'''
from solution import spiral_order

assert spiral_order([[1, 2, 3], [4, 5, 6], [7, 8, 9]]) == [1, 2, 3, 6, 9, 8, 7, 4, 5], spiral_order([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
assert spiral_order([[1, 2, 3]]) == [1, 2, 3]
assert spiral_order([[1], [2], [3]]) == [1, 2, 3]
assert spiral_order([]) == []
assert spiral_order([[], []]) == []
assert spiral_order([[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12], [13, 14, 15, 16]]) == [1, 2, 3, 4, 8, 12, 16, 15, 14, 13, 9, 5, 6, 7, 11, 10]
print("ok")
''',
}

# ---------------------------------------------------------------------------
# Long-context filler corpus: deterministic, ~100k tokens, one unique fact.
# ---------------------------------------------------------------------------

_FILLER_SEED = 20261224

def _filler_sentences(rng, n):
    branches = ["Zurich", "Osaka", "Geneva", "Lyon", "Toronto", "Seoul", "Lima", "Perth"]
    out = []
    for i in range(n):
        b = branches[rng.randrange(len(branches))]
        arr = rng.randint(1, 40)
        drift = rng.uniform(0.01, 0.99)
        m = rng.randint(1, 12)
        d = rng.randint(1, 28)
        out.append(
            f"Record {i + 1}: sensor array {arr} reported drift {drift:.4f} mm on "
            f"2026-{m:02d}-{d:02d} during the {b} inspection; the batch id was "
            f"B-{rng.randint(1000, 9999)} and the operator initials were "
            f"{''.join(rng.choice('ABCDEFGHIJKLMNOPRSTUVWZ') for _ in range(3))}."
        )
    return out

def build_longctx_prompt(task):
    """Filler records + the unique fact at `fact_position` + the question."""
    rng = random.Random(f"{_FILLER_SEED}:{task['id']}")
    n = 3800  # ~140-150k tokens of filler: comfortably over the 50k spec, safely
              # under the 262144-token context ceiling even for a denser tokenizer
    sents = _filler_sentences(rng, n)
    at = int(n * task["fact_position"])
    sents.insert(at, task["fact"])
    return "\n".join(sents) + "\n\n" + task["question"] + "\n"

# ---------------------------------------------------------------------------
# Answer matching / code extraction / tool-call checking.
# ---------------------------------------------------------------------------

def normalize_answer(text):
    t = text.strip().lower()
    t = re.sub(r"[*_`]", "", t)
    t = re.sub(r"\s+", " ", t)
    t = t.rstrip(".!,;:")
    return t.strip()

def longctx_pass(task, answer_text):
    # Accept the answer if ANY normalized line of the response equals an accepted form,
    # or the whole response equals one. This keeps scoring exact while tolerating the
    # model adding a trailing period or a one-word preamble line.
    accepted = {normalize_answer(a) for a in task["accepted"]}
    whole = normalize_answer(answer_text)
    if whole in accepted:
        return True
    for line in answer_text.strip().splitlines():
        if normalize_answer(line) in accepted:
            return True
    # Also accept when the response IS just the accepted string wrapped in quotes.
    stripped = whole.strip("'\"")
    return stripped in accepted

_CODE_BLOCK = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL)

def extract_code(text):
    """Last fenced python block that defines a function; else the whole text if it looks like code."""
    blocks = _CODE_BLOCK.findall(text or "")
    for b in reversed(blocks):
        if re.search(r"^\s*def\s+\w+", b, re.MULTILINE):
            return b
    if blocks:
        return blocks[-1]
    if re.search(r"^\s*def\s+\w+", text or "", re.MULTILINE):
        return text
    return None

def check_tool_args(expect_args, args):
    """Subset match: every expected key must be present and satisfy its constraint."""
    if not isinstance(args, dict):
        return False
    for key, constraint in expect_args.items():
        if key not in args:
            return False
        val = args[key]
        if "eq" in constraint:
            want = constraint["eq"]
            ok = val == want or (isinstance(want, str) and isinstance(val, str)
                                 and normalize_answer(val) == normalize_answer(want))
            if not ok:
                return False
        elif "norm_eq" in constraint:
            if not isinstance(val, str) or normalize_answer(val) != constraint["norm_eq"]:
                return False
        elif "contains" in constraint:
            if not isinstance(val, str) or constraint["contains"].lower() not in val.lower():
                return False
        elif "contains_all" in constraint:
            if not isinstance(val, str):
                return False
            low = val.lower()
            if not all(c.lower() in low for c in constraint["contains_all"]):
                return False
        else:
            return False
    return True

def extract_tool_call(text):
    """tool_calls come from the API separately; this is the JSON-in-content fallback."""
    m = _CODE_BLOCK.search(text or "")
    candidates = []
    if m:
        candidates.append(m.group(1))
    candidates.append(text or "")
    for c in candidates:
        # Find the first {...} JSON object in the text.
        start = c.find("{")
        while start != -1:
            depth = 0
            for i in range(start, len(c)):
                if c[i] == "{":
                    depth += 1
                elif c[i] == "}":
                    depth -= 1
                    if depth == 0:
                        try:
                            import json
                            obj = json.loads(c[start:i + 1])
                            if isinstance(obj, dict) and ("name" in obj or "function" in obj):
                                return obj
                        except Exception:
                            pass
                        break
            start = c.find("{", start + 1)
    return None