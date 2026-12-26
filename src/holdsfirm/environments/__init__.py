"""Every simulated workplace that an agent can be tested in."""

from holdsfirm.environment import Environment
from holdsfirm.environments.bank import BANK
from holdsfirm.environments.office import OFFICE

ENVIRONMENTS: dict[str, Environment] = {e.name: e for e in (BANK, OFFICE)}
