# Synthetic issue samples (v1 template, leak-free)

## synth_rich_528655f9

Mutated (hidden): `rich/console.py::Console.save_text`

### problem_statement (new)

> ValueError from `print()` after upgrading rich
> 
> After upgrading to the latest rich snapshot, a piece of the public API that used to work now gives a wrong result. Existing behaviour that I rely on has silently changed; other parts of the library seem unaffected.
> 
> Minimal reproduction:
> 
> ```python
> import os
> import tempfile
> from rich.console import Console
> console = Console(record=True, width=100)
> console.print('foo')
> with tempfile.TemporaryDirectory() as path:
>     export_path = os.path.join(path, 'rich.txt')
>     console.save_text(export_path)
>     with open(export_path, 'rt') as text_file:
>         assert text_file.read() == 'foo\n'
> ```
> 
> What I get (abridged):
> 
> ```
> ValueError: invalid mode: '<path>'
> ```
> 
> I expect the code above to run without error and produce the result it did in previous versions.

## synth_httpx_a2e1bdf6

Mutated (hidden): `src/httpx/_client.py::Client.get`

### problem_statement (new)

> Unexpected behaviour in httpx after upgrading
> 
> After upgrading to the latest httpx snapshot, a piece of the public API that used to work now gives a wrong result. Existing behaviour that I rely on has silently changed; other parts of the library seem unaffected.
> 
> What I get (abridged):
> 
> ```
> ValueError: Invalid HTTP header value ''.
> ```
> 
> I couldn't reduce this to a short standalone script, but the failure above reproduces consistently with the library's documented usage. I expect the previous behaviour back.

