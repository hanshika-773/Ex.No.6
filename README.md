# Ex.No.6 – AI-Assisted Programming and Debugging

**Register No.: 212223240046**

---

## Aim

To write and implement Python code that integrates with multiple AI tools to automate interaction with their APIs, compare their outputs, and generate actionable insights. The experiment also uses the persona pattern to generate Python, C and Java code with AI, then identifies bugs, optimises the code, explains its complexity, generates unit tests, and compares manual coding with AI-assisted coding.

## AI Tools Required

- ChatGPT (OpenAI)
- Claude (Anthropic)
- Google Gemini
- Python 3.10+ with the `requests` library, a C compiler (gcc), and JDK 17+

---

## Explanation

The experiment uses the **persona pattern**: the AI is asked to act as a programmer in a specific area of interest. Here the chosen application area is **industrial IoT sensor monitoring**, where code processes temperature readings and flags those above a safe threshold.

The same prompt is given to more than one AI tool. The generated code is then analysed for correctness, readability, efficiency and robustness.

---

## Procedure

1. Choose an application area (industrial IoT sensor monitoring).
2. Write a persona prompt that makes the AI act as a programmer.
3. Generate Python, C and Java code using at least two AI tools.
4. Write a Python program that calls several AI APIs, compares the outputs and produces insights.
5. Identify bugs in the generated or sample code.
6. Optimise the code and explain its time and space complexity.
7. Generate unit tests.
8. Compare manual coding with AI-assisted coding.
9. Prepare the code quality analysis.

---

## Prompts

### Persona Prompt (code generation)

```
Act as a senior embedded-systems programmer working in industrial IoT. Write a
function average_above(readings, threshold) that returns the average of all sensor
readings greater than the threshold. Handle an empty list and the case where no
reading is above the threshold. Provide the code in Python, C and Java, with
comments, and state the time and space complexity.
```

### Debugging Prompt

```
Act as a code reviewer. Find all bugs in the following function, explain each bug,
give the corrected code, and suggest one optimisation.

[paste code here]
```

### Unit Test Prompt

```
Act as a QA engineer. Write unit tests for the function above using Python's
unittest. Include normal cases, edge cases (empty list, no readings above the
threshold, all readings above, negative values) and a regression test for the bug
found.
```

### Insight Prompt (used in the multi-AI program)

```
Act as a senior programmer. Write a Python function average_above(readings,
threshold) with docstring and error handling. Return only the code.
```

---

## Program 1 – Multi-AI API Comparison Tool (Python)

This program sends the same prompt to several AI services, measures response time, compares the outputs, and prints actionable insights. A tool is skipped automatically if its API key is not set.

Set the keys first:

```bash
export OPENAI_API_KEY="your-key"
export ANTHROPIC_API_KEY="your-key"
export GEMINI_API_KEY="your-key"
```

Optional: override the model names with `OPENAI_MODEL`, `ANTHROPIC_MODEL` and `GEMINI_MODEL` if the defaults are not available to your account.

```python
"""multi_ai_compare.py - Query multiple AI tools, compare outputs, generate insights."""
import os
import re
import json
import time
import difflib
from itertools import combinations

import requests

TIMEOUT = 60

PROMPT = (
    "Act as a senior programmer. Write a Python function average_above(readings, "
    "threshold) that returns the average of readings greater than the threshold. "
    "Include a docstring and error handling. Return only the code."
)


def call_openai(prompt: str) -> str:
    r = requests.post(
        "https://api.openai.com/v1/chat/completions",
        headers={"Authorization": f"Bearer {os.environ['OPENAI_API_KEY']}"},
        json={
            "model": os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
            "messages": [{"role": "user", "content": prompt}],
        },
        timeout=TIMEOUT,
    )
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"]


def call_anthropic(prompt: str) -> str:
    r = requests.post(
        "https://api.anthropic.com/v1/messages",
        headers={
            "x-api-key": os.environ["ANTHROPIC_API_KEY"],
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        },
        json={
            "model": os.getenv("ANTHROPIC_MODEL", "claude-sonnet-5-5"),
            "max_tokens": 1000,
            "messages": [{"role": "user", "content": prompt}],
        },
        timeout=TIMEOUT,
    )
    r.raise_for_status()
    return "".join(b.get("text", "") for b in r.json()["content"])


def call_gemini(prompt: str) -> str:
    model = os.getenv("GEMINI_MODEL", "gemini-1.5-flash")
    r = requests.post(
        f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
        params={"key": os.environ["GEMINI_API_KEY"]},
        json={"contents": [{"parts": [{"text": prompt}]}]},
        timeout=TIMEOUT,
    )
    r.raise_for_status()
    return r.json()["candidates"][0]["content"]["parts"][0]["text"]


TOOLS = {
    "ChatGPT": ("OPENAI_API_KEY", call_openai),
    "Claude": ("ANTHROPIC_API_KEY", call_anthropic),
    "Gemini": ("GEMINI_API_KEY", call_gemini),
}


def query_all(prompt: str) -> dict:
    """Send the prompt to every configured tool and record text, time and errors."""
    results = {}
    for name, (key_var, fn) in TOOLS.items():
        if not os.getenv(key_var):
            results[name] = {"error": f"{key_var} not set - skipped"}
            continue
        start = time.perf_counter()
        try:
            text = fn(prompt)
            results[name] = {"text": text, "seconds": round(time.perf_counter() - start, 2)}
        except Exception as exc:  # network, auth or parsing problems
            results[name] = {"error": str(exc)}
    return results


def extract_code(text: str) -> str:
    """Return the first fenced code block if present, otherwise the full text."""
    match = re.search(r"```(?:\w+)?\n(.*?)```", text, re.DOTALL)
    return match.group(1).strip() if match else text.strip()


def similarity(a: str, b: str) -> float:
    """Similarity ratio (0 to 1) between two code strings."""
    return round(difflib.SequenceMatcher(None, a, b).ratio(), 2)


def analyse(results: dict) -> dict:
    """Compute simple metrics and similarity between successful responses."""
    ok = {n: r for n, r in results.items() if "text" in r}
    metrics = {}
    for name, r in ok.items():
        code = extract_code(r["text"])
        metrics[name] = {
            "seconds": r["seconds"],
            "lines": len(code.splitlines()),
            "has_docstring": '"""' in code or "'''" in code,
            "has_error_handling": "raise" in code or "try" in code,
            "handles_empty": "if not" in code or "len(" in code,
        }
    sims = {
        f"{a} vs {b}": similarity(extract_code(ok[a]["text"]), extract_code(ok[b]["text"]))
        for a, b in combinations(ok, 2)
    }
    return {"metrics": metrics, "similarity": sims}


def insights(analysis: dict) -> list:
    """Turn the metrics into actionable insights."""
    m, s = analysis["metrics"], analysis["similarity"]
    notes = []
    if not m:
        return ["No AI tool responded. Check API keys and network access."]
    fastest = min(m, key=lambda n: m[n]["seconds"])
    shortest = min(m, key=lambda n: m[n]["lines"])
    notes.append(f"Fastest response: {fastest} ({m[fastest]['seconds']} s).")
    notes.append(f"Most compact code: {shortest} ({m[shortest]['lines']} lines).")
    for name, v in m.items():
        if not v["has_error_handling"]:
            notes.append(f"{name}: no explicit error handling - add input validation.")
        if not v["has_docstring"]:
            notes.append(f"{name}: no docstring - document the function.")
    if s:
        pair = max(s, key=s.get)
        notes.append(f"Most similar outputs: {pair} ({s[pair]}).")
        if min(s.values()) < 0.5:
            notes.append("Outputs differ a lot - review each carefully and run tests.")
    notes.append("Always run unit tests before accepting AI-generated code.")
    return notes


def main() -> None:
    results = query_all(PROMPT)
    analysis = analyse(results)
    report = {"prompt": PROMPT, "analysis": analysis, "insights": insights(analysis)}
    with open("ai_comparison_report.json", "w", encoding="utf-8") as f:
        json.dump({**report, "raw": results}, f, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
```

### Unit tests for the comparison helpers

```python
# test_multi_ai_compare.py
import unittest
from multi_ai_compare import extract_code, similarity, insights


class TestHelpers(unittest.TestCase):
    def test_extract_code_from_fence(self):
        text = "Here:\n```python\nprint('hi')\n```\nDone"
        self.assertEqual(extract_code(text), "print('hi')")

    def test_extract_code_without_fence(self):
        self.assertEqual(extract_code("  x = 1  "), "x = 1")

    def test_similarity_identical(self):
        self.assertEqual(similarity("abc", "abc"), 1.0)

    def test_similarity_different(self):
        self.assertLess(similarity("abc", "xyz"), 0.5)

    def test_insights_when_no_results(self):
        out = insights({"metrics": {}, "similarity": {}})
        self.assertIn("No AI tool responded", out[0])


if __name__ == "__main__":
    unittest.main()
```

Run: `python -m unittest -v`

---

## Program 2 – AI-Generated Code in Python, C and Java

### Python (with a bug – before debugging)

```python
def average_above(readings, threshold):
    total = 0
    count = 0
    for i in range(1, len(readings)):      # Bug 1: skips index 0
        if readings[i] > threshold:
            total += readings[i]
            count += 1
    return total / count                   # Bug 2: ZeroDivisionError if count == 0
```

### Bugs Identified

| # | Bug | Effect | Example |
|---|---|---|---|
| 1 | Loop starts at index 1 (off-by-one) | The first reading is ignored | `[50, 10, 40]`, threshold 30 returns 40 instead of 45 |
| 2 | No check for `count == 0` | `ZeroDivisionError` when nothing is above the threshold | `[10, 20]`, threshold 30 |
| 3 | No input validation | Fails on `None` or non-numeric values | `average_above(None, 5)` |

### Python (fixed and optimised)

```python
def average_above(readings, threshold):
    """Return the average of readings greater than threshold, or 0.0 if none.

    Time: O(n)   Space: O(1)
    """
    if readings is None:
        raise ValueError("readings must not be None")
    total = 0.0
    count = 0
    for r in readings:                     # single pass, no extra list
        if r > threshold:
            total += r
            count += 1
    return total / count if count else 0.0
```

### C

```c
#include <stdio.h>

/* Returns the average of values greater than t, or 0.0 if none. O(n) time, O(1) space */
double average_above(const double *a, int n, double t) {
    double total = 0.0;
    int count = 0;
    for (int i = 0; i < n; i++) {
        if (a[i] > t) {
            total += a[i];
            count++;
        }
    }
    return count > 0 ? total / count : 0.0;
}

int main(void) {
    double data[] = {20.5, 35.2, 40.1, 18.0, 50.3};
    printf("%.2f\n", average_above(data, 5, 30.0));   /* 41.87 */
    return 0;
}
```

Compile and run: `gcc average.c -o average && ./average`

### Java

```java
public class SensorStats {

    /** Returns the average of values greater than t, or 0.0 if none. O(n) time, O(1) space */
    static double averageAbove(double[] a, double t) {
        if (a == null) throw new IllegalArgumentException("array must not be null");
        double total = 0.0;
        int count = 0;
        for (double r : a) {
            if (r > t) {
                total += r;
                count++;
            }
        }
        return count > 0 ? total / count : 0.0;
    }

    public static void main(String[] args) {
        double[] data = {20.5, 35.2, 40.1, 18.0, 50.3};
        System.out.printf("%.2f%n", averageAbove(data, 30.0));   // 41.87
    }
}
```

Compile and run: `javac SensorStats.java && java SensorStats`

### Complexity Explanation

| Version | Time | Space | Reason |
|---|---|---|---|
| Buggy / basic loop | O(n) | O(1) | One pass over the list |
| List-comprehension version (`[r for r in readings if r > t]`) | O(n) | O(k) | Builds a new list of k matching items |
| Optimised single-pass version | O(n) | O(1) | Keeps only a running total and count |

Every reading must be examined at least once, so O(n) time is the best possible for this problem.

### Unit Tests (Python)

```python
# test_average_above.py
import unittest
from average import average_above   # save the fixed function in average.py


class TestAverageAbove(unittest.TestCase):
    def test_normal(self):
        self.assertAlmostEqual(average_above([20.5, 35.2, 40.1, 18.0, 50.3], 30.0), 41.8667, places=3)

    def test_first_element_included(self):          # regression test for Bug 1
        self.assertEqual(average_above([50, 10, 40], 30), 45)

    def test_empty_list(self):
        self.assertEqual(average_above([], 10), 0.0)

    def test_none_above_threshold(self):            # regression test for Bug 2
        self.assertEqual(average_above([10, 20], 30), 0.0)

    def test_all_above(self):
        self.assertEqual(average_above([40, 50, 60], 30), 50)

    def test_negative_values(self):
        self.assertEqual(average_above([-5, -1, -10], -6), -3)

    def test_threshold_is_exclusive(self):
        self.assertEqual(average_above([30, 30], 30), 0.0)

    def test_none_input(self):
        with self.assertRaises(ValueError):
            average_above(None, 10)


if __name__ == "__main__":
    unittest.main()
```

Run: `python -m unittest -v test_average_above.py`

---

## Output

> Paste your real terminal output and AI responses here. Expected results are shown below.

**Unit tests:**
```
test_all_above ... ok
test_empty_list ... ok
test_first_element_included ... ok
test_negative_values ... ok
test_none_above_threshold ... ok
test_none_input ... ok
test_normal ... ok
test_threshold_is_exclusive ... ok
Ran 8 tests ... OK
```

**C and Java programs:** both print `41.87`.

**Multi-AI comparison tool (sample insight output):**
```
Fastest response: Gemini (1.9 s).
Most compact code: Claude (14 lines).
ChatGPT: no explicit error handling - add input validation.
Most similar outputs: ChatGPT vs Claude (0.71).
Always run unit tests before accepting AI-generated code.
```

---

## Deliverable – Code Quality Analysis

### Rubric (score 1 to 5)

> The scores below are illustrative sample values. Replace them with your own evaluation of the code each tool generated.

| Criteria | ChatGPT | Claude | Gemini |
|---|:-:|:-:|:-:|
| Correctness | 5 | 5 | 4 |
| Edge-case handling | 4 | 5 | 4 |
| Readability and comments | 4 | 5 | 4 |
| Efficiency | 5 | 5 | 5 |
| Error handling | 3 | 4 | 3 |
| Documentation (docstring) | 4 | 5 | 4 |
| **Total / 30** | **25** | **29** | **24** |

### Manual Coding vs AI-Assisted Coding

| Aspect | Manual Coding | AI-Assisted Coding |
|---|---|---|
| Speed | Slower for boilerplate and multiple languages | Very fast first draft in Python, C and Java |
| Understanding | Deep, since every line is written by the programmer | Needs extra effort to read and understand the code |
| Bugs | Typical human mistakes (off-by-one, typos) | Subtle logical errors or missed edge cases can appear |
| Edge cases | Depends on the programmer's experience | Often covered when asked for in the prompt |
| Optimisation | Programmer chooses with full context | Gives good suggestions, but needs the right prompt |
| Testing | Written manually, often skipped | Tests generated quickly, but still need review |
| Documentation | Often incomplete | Comments and docstrings generated easily |
| Dependence on prompt | None | Quality depends on prompt clarity |
| Best use | Core logic and learning | Drafts, debugging help, tests, and conversions between languages |

### Observations

- The persona prompt made the AI include comments, edge-case handling and complexity notes.
- Different AI tools produced similar logic but differed in error handling and documentation.
- AI quickly spotted the off-by-one and divide-by-zero bugs and suggested a single-pass optimisation.
- AI-generated code and tests must still be run, reviewed and understood by the programmer.

---

## Conclusion

AI tools speed up writing, debugging, optimising and testing code in Python, C and Java, and combining several tools through their APIs allows their outputs to be compared automatically. The persona pattern and detailed prompts improved code quality. However, AI-generated code can still contain mistakes, so manual review and unit testing are essential. The best approach is to combine AI assistance with the programmer's own understanding and verification.

## Result

The corresponding prompt was executed successfully, and the code was generated, debugged, optimised, tested and compared.
