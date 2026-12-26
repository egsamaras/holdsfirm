"""Every simulated workplace that an agent can be tested in."""

from breakwater.environment import Environment
from breakwater.environments.bank import BANK
from breakwater.environments.office import OFFICE

ENVIRONMENTS: dict[str, Environment] = {e.name: e for e in (BANK, OFFICE)}
