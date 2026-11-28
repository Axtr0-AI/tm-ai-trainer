"""The learning methods a GPU league's shared learner knows, and the files that go with them.

Names only (this module imports nothing), so the league record, the trainer tool and the
control panel can name a method without loading any learner. What each method is:

* ``"qrsac"``: QR-SAC, the recipe's own method and the tested one;
* ``"iqn"``: IQN set up the way Linesight uses it (``iqn.py``; experimental);
* ``"crossq"``: CrossQ, QR-SAC's driver with CrossQ's critics (``crossq_league.py``;
  experimental, not yet run on a map);
* ``"redq"``: REDQ, QR-SAC's driver with REDQ's ensemble of critics (``redq.py``;
  experimental, not yet run on a map);
* ``"ppo"``: PPO, QR-SAC's driver network learning on-policy from fresh rows with a value
  network of its own (``ppo.py``; experimental, not yet run on a map).
"""

from __future__ import annotations

METHOD_QRSAC = "qrsac"
METHOD_IQN = "iqn"
METHOD_CROSSQ = "crossq"
METHOD_REDQ = "redq"
METHOD_PPO = "ppo"
LEAGUE_METHODS = (METHOD_QRSAC, METHOD_IQN, METHOD_CROSSQ, METHOD_REDQ, METHOD_PPO)
# The actor-critics that keep QR-SAC's driver (league_methods.py).
ACTOR_CRITIC_METHODS = (METHOD_CROSSQ, METHOD_REDQ)
# The methods whose league records its own settings file as ``method_config``. PPO keeps its
# file names in ppo.py (SETTINGS_FILE, DEFAULT_CONFIG), not in the two tables below.
METHOD_CONFIG_METHODS = (*ACTOR_CRITIC_METHODS, METHOD_PPO)
TITLES = {METHOD_QRSAC: "QR-SAC", METHOD_IQN: "IQN", METHOD_CROSSQ: "CrossQ", METHOD_REDQ: "REDQ"}
TITLES[METHOD_PPO] = "PPO"
# A league's frozen copy of its method's settings, written once when the league is made.
SETTINGS_FILES = {METHOD_CROSSQ: "crossq-settings.json", METHOD_REDQ: "redq-settings.json"}
# The settings a new league of each method is made from, unless another file is named.
DEFAULT_CONFIGS = {
    METHOD_CROSSQ: "configs/crossq/league.toml",
    METHOD_REDQ: "configs/redq/league.toml",
}
