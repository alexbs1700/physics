from importlib.util import find_spec

# The ml dependency group is optional, and its tests need it.
collect_ignore = [] if find_spec("torch") else ["test_ml.py"]
