"""Tool declarations for the deployed SWE-gemma agent (derived from research/harness_source/swegemma/tools docstrings)."""
import inspect, textwrap

def _t(name, doc, props, required):
    return {'type': 'function', 'function': {'name': name, 'description': doc,
            'parameters': {'type': 'object', 'properties': props, 'required': required}}}

S = lambda d=None: {'type': 'string', **({'description': d} if d else {})}
I = lambda d=None: {'type': 'integer', **({'description': d} if d else {})}

def declarations(variant='summary'):
    """variant: 'summary' = first paragraph(s) before Args as description, param descriptions on properties;
    'full' = whole docstring as description, no property descriptions."""
    D = {
     'run_command': ('Execute a shell command inside the repository sandbox.\n\nYou can run any shell command (Python scripts, tests, git commands, etc.).\nThe command runs in the repository workspace. No network access.',
        {'command': S('Shell command to execute (e.g., "pytest tests/", "python3 script.py").')}, ['command']),
     'read_file': ('Read the contents of a file from the repository workspace.\n\nSupports reading specific line ranges using start_line and end_line (1-indexed).\nTo avoid overwhelming the context window, large files are automatically truncated\nto a maximum number of lines (default: 150 lines).',
        {'filepath': S('Relative path within the workspace directory (e.g., "fastapi/main.py", "pyproject.toml").'),
         'start_line': I('Optional starting line number (1-indexed, inclusive).'),
         'end_line': I('Optional ending line number (1-indexed, inclusive).')}, ['filepath']),
     'write_file': ('Create or overwrite a file in the workspace.',
        {'filepath': S('Relative path to the file to create or overwrite.'), 'content': S('Full content of the file.')}, ['filepath', 'content']),
     'edit_file': ('Replace a contiguous block of text in an existing file.\n\nMore token-efficient than write_file for targeted changes. Provide 2-4 lines of unique\nsurrounding context in old_string to ensure an unambiguous match.',
        {'filepath': S('Relative path to the target file.'), 'old_string': S('Text block to replace.'),
         'new_string': S('Replacement text block.'),
         'allow_multiple': {'type': 'boolean', 'description': 'Replace all occurrences of old_string if True.'}}, ['filepath', 'old_string', 'new_string']),
     'get_status': ('Check active budget details (time, tool calls) and active patch details.', {}, []),
     'submit_patch': ('Capture the current working tree modifications as the agent\'s submission.\n\nThis generates a unified git diff against the baseline commit. The agent\ncan submit multiple times; only the final submission is evaluated.', {}, []),
     'get_code_neighbors': ('Discover structural code graph neighbors (callers and callees) for a given code node.',
        {'node': S("Dotted symbol path or suffix of the function, method, or class node (e.g. 'pkg.module.Class.method', 'Class.method', or 'parse_request')."),
         'edge_type': S("Optional edge relation filter (e.g. 'calls', case-insensitive)."),
         'max_neighbors': I('Maximum number of neighbor nodes to return (default: 50).')}, ['node']),
     'search_similar_code': ('Find semantically similar code functions and classes using precomputed graph embeddings.',
        {'query': S("Dotted symbol path or suffix of a function/method/class in the repository (e.g. 'pkg.module.Class.method', 'Class.method', or 'func_name') to find similar code for. Falls back to lexical keyword matching if no symbol matches."),
         'k': I('Number of most similar code nodes to return (default: 10).')}, ['query']),
     'get_code_subgraph': ('Extract the relationship graph (nodes and connecting edges) for a focal set of code elements.',
        {'nodes': {'type': 'array', 'items': {'type': 'string'}, 'description': "List of dotted symbol paths or suffix names (e.g. ['pkg.mod.Class.method', 'helper_fn']) to include in the induced subgraph."}}, ['nodes']),
    }
    order = ['run_command', 'read_file', 'edit_file', 'write_file', 'get_status', 'submit_patch', 'get_code_neighbors', 'search_similar_code', 'get_code_subgraph']
    out = []
    for n in order:
        doc, props, req = D[n]
        out.append(_t(n, doc, props, req))
    return out


_RET = {'read_file': 'Dictionary containing file content, line range, and truncation status.',
        'edit_file': 'Dictionary containing file status, occurrences count, match strategy, and unified diff.',
        'get_code_neighbors': 'Dictionary with list of neighbor node names and count.',
        'search_similar_code': 'Dictionary containing matching node names, code snippets, and similarity scores.',
        'get_code_subgraph': 'Dictionary detailing the subgraph nodes and connecting directed edges.'}


def deployed_declarations():
    """Closest reconstruction of what the ADK/LiteLLM bridge sends: full docstring as description, bare property
    types. Calibrated against trace prompt_tokens: system+task+tools renders 4061 tokens vs 4114 logged (1.3% low;
    exact bridge schema is not in the harness source we hold)."""
    import copy
    tools = copy.deepcopy(declarations())
    for t in tools:
        f = t['function']
        props = f['parameters']['properties']
        doc = f['description']
        if props:
            doc += '\n\nArgs:\n' + '\n'.join(f"    {k}: {v.get('description', '')}" for k, v in props.items())
        if f['name'] in _RET:
            doc += '\n\nReturns:\n    ' + _RET[f['name']]
        f['description'] = doc
        for k, v in props.items():
            v.pop('description', None)
            if k in ('start_line', 'end_line', 'edge_type'):
                v['nullable'] = True
    return tools
