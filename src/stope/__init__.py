"""stope — an offline, incremental code retrieval engine.

The public surface is deliberately small:

    stope index <repo>        build or update the index
    stope find  <query>       retrieve, with ``--explain`` for ranking reasons
    stope stat                index statistics and parse coverage
    stope verify              integrity check
    stope eval                score the golden set
    stope bench               emit a benchmark JSON for a milestone gate
"""

__version__ = "0.1.0"
