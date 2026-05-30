"""Shared pytest configuration.

The project intentionally keeps tests close to production imports. Pytest reads
`pythonpath = ["."]` from `pyproject.toml`, so test modules can import
`app.research_agent` exactly as the CLI, UI, and Docker container do.
"""
