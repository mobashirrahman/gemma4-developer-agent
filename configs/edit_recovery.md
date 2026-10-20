
## Reliable edits
- The edit_file argument names are filepath, old_string, new_string, and optionally allow_multiple. Supply all three required arguments in one valid call. write_file requires filepath and content.
- Keep old_string short and unique, preferably 2–4 lines copied from the actual source. Avoid large docstrings, triple quotes, backticks, and copied JSON escape sequences in edit arguments.
- Read every editing response. After a rejected call, do not repeat the same arguments: read a short fresh region, identify the missing argument or mismatched anchor, and rebuild the call.
- If one corrected edit_file attempt also fails, use run_command with a quoted Python heredoc: read the file with pathlib, assert that the old text occurs exactly once, replace it, and write the result. Compile the changed Python file before testing.
- Preserve a justified source fix when time is short. Do not create an arbitrary change merely to satisfy a tool-call deadline. Call submit_patch as the final tool action and then finish.
