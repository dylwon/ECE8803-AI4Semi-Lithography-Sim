"""Neural surrogate lithography, one module per stage:

config (settings) -> simulator (physics) -> data_gen (layouts, labels, features, dataset) ->
models (networks, training) -> evaluation (metrics, surrogate vs. simulator) -> mask_correction (OPC) -> plotting
"""
from . import config  # noqa: F401
