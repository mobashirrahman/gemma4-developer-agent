"""Rebuild the exact chat prompt the official harness sent E2B, from an ATIF trace.

Tool schemas come from the vendored swegemma tool factories via ADK's own
FunctionDeclaration -> OpenAI conversion; tool results are JSON strings exactly as
ADK lite_llm._safe_json_serialize produces; history arguments are dicts (vLLM
chat_utils json.loads them before templating).
"""
import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'outputs/opus_ws/pylib'))
ADK_CONVERT = 'from typing import Any\nTYPE_LABELS = {\n    "STRING": "string",\n    "NUMBER": "number",\n    "BOOLEAN": "boolean",\n    "OBJECT": "object",\n    "ARRAY": "array",\n    "INTEGER": "integer",\n}\n\n\ndef _schema_to_dict(schema: types.Schema | dict[str, Any]) -> dict:\n  """Recursively converts a schema object or dict to a pure-python dict.\n\n  Args:\n    schema: The schema to convert.\n\n  Returns:\n    The dictionary representation of the schema.\n  """\n  schema_dict = (\n      schema.model_dump(exclude_none=True)\n      if isinstance(schema, types.Schema)\n      else dict(schema)\n  )\n  enum_values = schema_dict.get("enum")\n  if isinstance(enum_values, (list, tuple)):\n    schema_dict["enum"] = [value for value in enum_values if value is not None]\n\n  if "type" in schema_dict and schema_dict["type"] is not None:\n    t = schema_dict["type"]\n    schema_dict["type"] = (\n        t.value if isinstance(t, types.Type) else str(t)\n    ).lower()\n\n  if "items" in schema_dict:\n    items = schema_dict["items"]\n    schema_dict["items"] = (\n        _schema_to_dict(items)\n        if isinstance(items, (types.Schema, dict))\n        else items\n    )\n\n  if "properties" in schema_dict:\n    new_props = {}\n    for key, value in schema_dict["properties"].items():\n      if isinstance(value, (types.Schema, dict)):\n        new_props[key] = _schema_to_dict(value)\n      else:\n        new_props[key] = value\n    schema_dict["properties"] = new_props\n\n  return schema_dict\n\n\ndef _function_declaration_to_tool_param(\n    function_declaration: types.FunctionDeclaration,\n) -> dict:\n  """Converts a types.FunctionDeclaration to an openapi spec dictionary.\n\n  Args:\n    function_declaration: The function declaration to convert.\n\n  Returns:\n    The openapi spec dictionary representation of the function declaration.\n  """\n\n  assert function_declaration.name\n\n  parameters = {\n      "type": "object",\n      "properties": {},\n  }\n  if (\n      function_declaration.parameters\n      and function_declaration.parameters.properties\n  ):\n    properties = {}\n    for key, value in function_declaration.parameters.properties.items():\n      properties[key] = _schema_to_dict(value)\n\n    parameters = {\n        "type": "object",\n        "properties": properties,\n    }\n  elif function_declaration.parameters_json_schema:\n    parameters = function_declaration.parameters_json_schema\n\n  tool_params = {\n      "type": "function",\n      "function": {\n          "name": function_declaration.name,\n          "description": function_declaration.description or "",\n          "parameters": parameters,\n      },\n  }\n\n  required_fields = (\n      getattr(function_declaration.parameters, "required", None)\n      if function_declaration.parameters\n      else None\n  )\n  if required_fields:\n    tool_params["function"]["parameters"]["required"] = required_fields\n\n  return tool_params\n\n\n'
TOOLS = ['run_command', 'read_file', 'edit_file', 'write_file', 'get_status', 'submit_patch',
         'get_code_neighbors', 'search_similar_code', 'get_code_subgraph']


def tool_schemas():
    cache = ROOT / 'outputs/opus_ws/tool_schemas.json'
    if cache.exists():
        return json.loads(cache.read_text())
    from google.adk.tools import FunctionTool
    from types import SimpleNamespace
    from google.genai import types
    ns = {'types': types, 'Any': object}
    exec(ADK_CONVERT, ns)  # verbatim copy of google-adk 1.36.1 lite_llm conversion
    lite_llm = SimpleNamespace(**ns)
    import types as _t  # bypass heavy package __init__ (UI deps); tool modules themselves are untouched
    for pkg in ('swegemma', 'swegemma.tools'):
        m = _t.ModuleType(pkg); m.__path__ = [str(ROOT / 'outputs/opus_ws/pylib' / pkg.replace('.', '/'))]
        sys.modules.setdefault(pkg, m)
    from swegemma.tools import execution, workspace, graph
    out = []
    for name in TOOLS:
        mod = next(m for m in (execution, workspace, graph) if hasattr(m, 'make_' + name))
        fn = getattr(mod, 'make_' + name)(None)
        fn.__name__ = name
        decl = FunctionTool(fn)._get_declaration()
        out.append(lite_llm._function_declaration_to_tool_param(decl))
    cache.write_text(json.dumps(out, indent=1))
    return out


def messages(trace, upto_step):
    """Messages before agent step `upto_step` (that step's call is what we probe)."""
    steps = trace['steps']
    msgs = [{'role': 'system', 'content': steps[0]['message']}, {'role': 'user', 'content': steps[1]['message']}]
    for s in steps[2:]:
        if s['step_id'] >= upto_step:
            break
        calls = s.get('tool_calls') or []
        msgs.append({'role': 'assistant', 'content': s.get('message') or '',
                     'tool_calls': [{'id': c['tool_call_id'], 'type': 'function',
                                     'function': {'name': c['function_name'], 'arguments': c['arguments']}} for c in calls]})
        obs = s.get('observation') or {}
        results = obs.get('results', [obs]) if obs else []
        for c, r in zip(calls, results):
            msgs.append({'role': 'tool', 'tool_call_id': c['tool_call_id'], 'content': r['content']})
    return msgs


if __name__ == '__main__':
    print(json.dumps(tool_schemas(), indent=1)[:1500])
