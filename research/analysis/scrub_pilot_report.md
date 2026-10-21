# Teacher scrub: pilot report

Command: `python teacher/convert.py data/teacher_runs/pilot --out <f>` (scrub on by default; `--no-scrub` restores old behaviour).

Without scrub (old): 19 resolved/valid records, 17 dropped as memorization_flagged, 2 kept.

With scrub (default, resolved only; 21 candidate runs):
- kept: 8
- dropped: scrub_reasoning_too_sparse 5 (<70% of assistant turns keep non-empty thinking), unresolved 6, used_builtin_tool 1, ungrounded_edit 0, memorization_flagged 0 (post-scrub re-check)
- mean scrub_ratio of kept: 0.143 (range 0.00-0.27)
- grounding_ok: all kept records pass

Per-record fields added: scrubbed_chars, scrub_ratio, reasoning_turn_frac, grounding_ok.

Note: the scrub removes recall sentences but cannot fix reasoning that was shaped by recall (e.g. a plan stated confidently with no observed basis); inspect a sample before training.

## Excerpt 1 (httpx_2723, truncated)

Before:
```
Expected old test fails because test wasn't updated in repo; hidden updated test should pass. But wait: the task says never modify tests. In grading, they'll apply new tests likely. We should verify _urls.py maybe QueryParams reading from a URL: `httpx.QueryParams("a=b/c")` maybe behavior. Our change in urlencode means str -> encoded. fine.

But maybe actual upstream fix only changed urlencode, not parsed_query safe. Let's check actual httpx behavior current version (maybe installed? repository itself). I can recall from httpx docs: QueryParams: "Note that we use '%20' encoding for spaces, and '/' is percent-encoded as '%2F'." The test in modern httpx tests/models/test_url.py:

```
def test_url_query_encoding():
    """
    URL query parameters should use '%20' to encoding spaces,
    and should percent-encode '/' as '%2F'. This behaviour differs
    across clients, but we're matching the WHATWG URL spec here.

    See https://github.com/encode/httpx/issues/2536,
    and https://github.com/whatwg/url/issues/531
    """
    url = httpx.URL("https://www.example.com/?a=b c&d=e/f")
    assert url.raw_path == b"/?a=b%20c&d=e%2Ff"

    url = httpx.URL("https://www.example.com/", params={
```
After:
```
Expected old test fails because test wasn't updated in repo; hidden updated test should pass. But wait: the task says never modify tests. In grading, they'll apply new tests likely. We should verify _urls.py maybe QueryParams reading from a URL: `httpx.QueryParams("a=b/c")` maybe behavior. Our change in urlencode means str -> encoded. fine.

Let's check actual httpx behavior current version (maybe installed? repository itself).

Yes likely exactly. Our change aligns.

But let's consider whether removing "/" from parsed query safe can affect other hidden tests, e.g. test_urlparse.py `test_param_with_existing_escape` updated likely to expect %3A%2F%2F. Good.

Yes.

One more consideration: `_content.py` uses stdlib urlencode, not relevant.

Let's run targeted test_urlparse too; expect test_param_with_existing_escape fail old. That's fine. Maybe run a subset excluding old expectations? We already inline asserted.

We should submit. But let's check diff and maybe line length with ruff? Not needed. Let's run python compile and maybe black check quickly? We can just submit.
```

## Excerpt 2 (httpx_3187, truncated)

Before:
```
Since params become `query` string then urlparse quotes it with same rule, to make params double encode while preserving direct URL escapes, URL.__init__ would need to signal. Perhaps upstream fix sets `kwargs["query"] = str(QueryParams(params))` and QueryParams.__str__ updated to use `quote(..., partial=False)` or urlencode to use percent_encoded with '%' encoded. Then query string has `%25` and urlparse quote preserves valid `%25`. So we can fix by making `urlencode` / percent_encoded encode '%' always, while direct URLs preserve valid escapes. That distinction is naturally in urlencode using percent_encoded. Then old test test_param_does_not_require_encoding changes. And `%25` in output from urlencode then parse preserves as `%25` (not `%2525`) because quote sees valid escape. Good.

So minimal fix: remove `if is_safe(...): return string` optimization or remove "%" from is_safe safe. Then percent_encoded encodes '%'. But careful: quote uses percent_encoded on leading/trailing text; any lone '%' there gets encoded (desired), valid escapes are matched and preserved. Great.

But also `is_safe` may be used only in percent_encoded. Let's grep.
```
After:
```
Since params become `query` string then urlparse quotes it with same rule, to make params double encode while preserving direct URL escapes, URL.__init__ would need to signal. Then query string has `%25` and urlparse quote preserves valid `%25`. So we can fix by making `urlencode` / percent_encoded encode '%' always, while direct URLs preserve valid escapes. That distinction is naturally in urlencode using percent_encoded. Then old test test_param_does_not_require_encoding changes. And `%25` in output from urlencode then parse preserves as `%25` (not `%2525`) because quote sees valid escape. Good.

So minimal fix: remove `if is_safe(...): return string` optimization or remove "%" from is_safe safe. Then percent_encoded encodes '%'. But careful: quote uses percent_encoded on leading/trailing text; any lone '%' there gets encoded (desired), valid escapes are matched and preserved. Great.

But also `is_safe` may be used only in percent_encoded. Let's grep.
```

