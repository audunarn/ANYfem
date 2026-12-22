"""Provider-neutral operations for driving ANYfem from a language model.

:mod:`.provider` describes the operations as plain data for an MCP host,
:mod:`.catalogue` lists the document commands that may be used, and
:mod:`.session` runs them on one headless document.  No LLM or MCP package is
imported here, and no operation runs supplied code.
"""
